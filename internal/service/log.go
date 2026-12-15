package service

import (
	"context"
	"errors"
	"log"
	"maps"
	"sync"
	"time"

	"github.com/basketikun/chatgpt2api/internal/repository"
	"github.com/google/uuid"
)

type LogService struct{ repo *repository.Repository }
type CallLog struct {
	service  *LogService
	identity Identity
	id       string
	summary  string
	started  time.Time
	detail   map[string]any
	events   []map[string]any
	finished bool
	mu       sync.Mutex
}

func NewLogService(repo *repository.Repository) *LogService { return &LogService{repo: repo} }
func (s *LogService) List(ctx context.Context, startDate string, endDate string, status string, page int, pageSize int) ([]repository.Log, int64, error) {
	return s.repo.Logs(ctx, startDate, endDate, status, page, pageSize)
}

func (s *LogService) Create(ctx context.Context, summary string, detail map[string]any) (repository.Log, error) {
	item := repository.Log{ID: uuid.NewString()[:32], Time: time.Now(), Summary: summary, Detail: detail}
	return item, s.repo.SaveLog(ctx, item)
}

func (s *LogService) NewCallLog(identity Identity, endpoint string, model string, summary string, requestText string, started time.Time) *CallLog {
	if started.IsZero() {
		started = time.Now()
	}
	stamp := started.UTC().Format(time.RFC3339)
	events := []map[string]any{{"time": stamp, "elapsed_ms": int64(0), "message": "调用已接收"}}
	detail := map[string]any{"key_id": identity.ID, "key_name": identity.Name, "role": identity.Role, "endpoint": endpoint, "model": model, "started_at": stamp, "updated_at": stamp, "duration_ms": int64(0), "status": "running", "stage": "调用已接收", "events": events}
	if requestText != "" {
		detail["request_text"] = requestPreview(requestText)
	}
	call := &CallLog{service: s, identity: identity, summary: summary, started: started, detail: detail, events: events}
	item := repository.Log{ID: uuid.NewString()[:32], Time: started, Summary: summary + "调用已接收", Detail: detail}
	if writeCallLog(item.ID, true, func(ctx context.Context) error { return s.repo.SaveLog(ctx, item) }) {
		call.id = item.ID
	}
	return call
}

// Log at most 1,000 runes without expanding an entire multimodal request.
func requestPreview(text string) string {
	n, last := 0, 0
	for i := range text {
		if n == 1000 {
			return text[:last] + "…"
		}
		n++
		last = i
	}
	return text
}

func (l *CallLog) Add(message string, detail map[string]any) {
	l.record(message, nil, detail)
}

func (l *CallLog) Save(suffix, status string, detail map[string]any) {
	l.record(suffix, &status, detail)
}

func (l *CallLog) record(message string, status *string, detail map[string]any) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.finished {
		return
	}
	now := time.Now()
	event := map[string]any{"time": now.UTC().Format(time.RFC3339), "elapsed_ms": now.Sub(l.started).Milliseconds(), "message": message}
	if status != nil {
		l.finished = true
		maps.Copy(l.detail, detail)
		l.detail["ended_at"], l.detail["status"] = event["time"], *status
	} else if len(detail) > 0 {
		event["detail"] = detail
	}
	l.events = append(l.events, event)
	l.detail["updated_at"], l.detail["duration_ms"], l.detail["stage"], l.detail["events"] = event["time"], event["elapsed_ms"], message, l.events
	if l.id != "" {
		writeCallLog(l.id, status != nil, func(ctx context.Context) error {
			return l.service.repo.UpdateLog(ctx, l.id, l.summary+message, l.detail)
		})
	}
}

// 请求断开时仍需写入终态。中间进度会随下一次快照补齐，无需逐条重试。
func writeCallLog(id string, retry bool, write func(context.Context) error) bool {
	for {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		err := write(ctx)
		cancel()
		if err == nil {
			return true
		}
		if errors.Is(err, repository.ErrNotFound) {
			return false // 日志可能已被用户删除
		}
		if !retry {
			log.Printf("写入调用日志失败 id=%s: %v", id, err)
			return false
		}
		retry = false
		time.Sleep(100 * time.Millisecond)
	}
}

func (l *CallLog) Update(detail map[string]any) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.finished {
		return
	}
	maps.Copy(l.detail, detail)
	l.detail["updated_at"], l.detail["duration_ms"] = time.Now().UTC().Format(time.RFC3339), time.Since(l.started).Milliseconds()
}

func (s *LogService) Delete(ctx context.Context, ids []string) (int64, error) {
	return s.repo.DeleteLogs(ctx, ids)
}

func (s *LogService) CleanupExpired(ctx context.Context, cutoff time.Time) error {
	return s.repo.DeleteLogsBefore(ctx, cutoff)
}
