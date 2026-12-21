package service

import (
	"context"
	"errors"
	"strconv"
	"sync"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/repository"
)

const maxActiveTasks = 50

var ErrTooManyTasks = errors.New("进行中的任务太多了，请等一部分完成后再提交")

type TaskService struct {
	submitMu sync.Mutex
	repo     *repository.Repository
	ai       *AIService
	config   *config.Config
}

func NewTaskService(repo *repository.Repository, ai *AIService, config *config.Config) *TaskService {
	return &TaskService{repo: repo, ai: ai, config: config}
}

func (s *TaskService) List(ctx context.Context, ownerID string, ids []int64, types []string) ([]repository.Task, []int64, error) {
	if err := s.CleanupExpired(ctx); err != nil {
		return nil, nil, err
	}
	items, err := s.repo.Tasks(ctx, ownerID, ids, types)
	if err != nil {
		return nil, nil, err
	}
	found := map[int64]bool{}
	for _, item := range items {
		found[item.ID] = true
	}
	missing := []int64{}
	for _, id := range ids {
		if !found[id] {
			missing = append(missing, id)
		}
	}
	return items, missing, nil
}

func (s *TaskService) SubmitImage(ctx context.Context, identity Identity, request ImageRequest, historyID *int64, turnID *int64, kind string) (repository.Task, error) {
	cfg := s.config.Snapshot()
	if request.Model == "" || request.Model == "auto" {
		request.Model = cfg.ImageModelName
	}
	// 已满时避免发起外部审核。审核可能很慢，完成后仍须在入队时复查。
	reviewEnabled := s.config.AIReviewSettings().Enabled
	if reviewEnabled {
		if err := s.checkCapacity(ctx, identity.ID); err != nil {
			return repository.Task{}, err
		}
	}
	if cfg.BaseURL != "" {
		request.BaseURL = cfg.BaseURL
	}
	// 审核过程写入同一条调用日志，后续生成沿用该日志，便于区分通过、拒绝与失败放行。
	var callLog *CallLog
	if reviewEnabled && s.ai != nil && s.config.MatchSensitiveWord(request.Prompt) == "" {
		callLog = s.newCallLog(identity, kind, request.Model, request.Prompt)
		if err := s.ai.ReviewImageRequest(ctx, request, callLog); err != nil {
			callLog.Save("调用失败", "failed", map[string]any{"error": err.Error()})
			return repository.Task{}, err
		}
		request.Reviewed = true
	}
	taskTitle := title(request.Prompt)
	if historyID != nil {
		if history, err := s.repo.Task(ctx, identity.ID, *historyID); err == nil {
			taskTitle = history.Title
		}
	}
	now := time.Now().UTC()
	item := repository.Task{OwnerID: identity.ID, HistoryID: historyID, TurnID: turnID, Title: taskTitle, Type: kind, Status: "queued", Prompt: request.Prompt, Model: request.Model, Size: request.Size, Quality: request.Quality, OutputCount: request.Count, BaseURL: request.BaseURL, CreatedAt: now, UpdatedAt: now}
	item, err := s.enqueue(ctx, item)
	if err != nil {
		callLog.Save("调用失败", "failed", map[string]any{"error": err.Error()})
		return item, err
	}
	go s.runImage(identity, item, request, callLog)
	return item, nil
}

func (s *TaskService) newCallLog(identity Identity, kind, model, prompt string) *CallLog {
	if s.ai == nil || s.ai.logs == nil {
		return nil
	}
	path := map[string]string{"image_generation": "/api/tasks/image-generation", "image_edit": "/api/tasks/image-edit"}[kind]
	return s.ai.logs.NewCallLog(identity, path, model, kind+" ", prompt, time.Now())
}

func (s *TaskService) checkCapacity(ctx context.Context, owner string) error {
	active, err := s.repo.CountActiveTasks(ctx, owner)
	if err != nil {
		return err
	}
	if active >= maxActiveTasks {
		return ErrTooManyTasks
	}
	return nil
}

// 一个服务实例内，容量检查和创建任务串行执行。审核及图片生成均在锁外。
func (s *TaskService) enqueue(ctx context.Context, item repository.Task) (repository.Task, error) {
	s.submitMu.Lock()
	defer s.submitMu.Unlock()
	if err := s.checkCapacity(ctx, item.OwnerID); err != nil {
		return repository.Task{}, err
	}
	item, err := s.repo.SaveTask(ctx, item)
	if err != nil {
		return item, err
	}
	if item.HistoryID == nil {
		item.HistoryID = &item.ID
	}
	if item.TurnID == nil {
		item.TurnID = &item.ID
	}
	return s.repo.SaveTask(ctx, item)
}

func (s *TaskService) runImage(identity Identity, task repository.Task, request ImageRequest, callLog *CallLog) {
	ctx := context.Background()
	now := time.Now().UTC()
	task.Status, task.Progress, task.StartedAt, task.UpdatedAt = "running", "", &now, now
	_, err := s.repo.SaveTask(ctx, task)
	started := time.Now()
	if callLog == nil {
		callLog = s.newCallLog(identity, task.Type, task.Model, task.Prompt)
	}
	var results []ImageResult
	if err == nil {
		results, err = s.ai.Images(ctx, request, callLog)
	} else {
		callLog.Save("调用失败", "failed", map[string]any{"error": err.Error()})
	}
	ended := time.Now().UTC()
	duration := int(time.Since(started).Milliseconds())
	task.EndedAt, task.UpdatedAt, task.DurationMS = &ended, ended, &duration
	if err != nil {
		var imageErr *ImageError
		if errors.As(err, &imageErr) {
			task.ConversationID = imageErr.ConversationID
			task.AccountEmail = imageErr.AccountEmail
		}
		task.Status, task.Error, task.Progress = "error", err.Error(), ""
		s.repo.SaveTask(ctx, task)
		return
	}
	output := make([]repository.TaskResult, 0, len(results))
	for index, result := range results {
		output = append(output, repository.TaskResult{TaskID: task.ID, Position: index, Type: "image", Name: "image-" + strconv.Itoa(index+1) + ".png", URL: result.URL, RevisedPrompt: result.RevisedPrompt, ContentType: "image/png"})
	}
	s.repo.ReplaceTaskResults(ctx, task.ID, output)
	task.InputTokens, task.OutputTokens, task.TotalTokens = imageTaskUsage(request, results)
	task.Status, task.Progress = "success", ""
	s.repo.SaveTask(ctx, task)
}

func (s *TaskService) CleanupExpired(ctx context.Context) error {
	return s.repo.DeleteFinishedTasksBefore(ctx, time.Now().AddDate(0, 0, -s.config.Snapshot().Image.RetentionDays))
}
func title(value string) string {
	runes := []rune(value)
	if len(runes) > 24 {
		return string(runes[:24])
	}
	return value
}
