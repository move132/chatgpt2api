package service

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"io"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/protocol"
	"github.com/basketikun/chatgpt2api/internal/repository"
	chatgpt "github.com/basketikun/chatgpt2api/internal/upstream"
	fhttp "github.com/bogdanfinn/fhttp"
	"github.com/disintegration/imaging"
)

type AIService struct {
	accounts     *AccountService
	catalog      *CatalogService
	images       *ImageService
	logs         *LogService
	proxy        *ProxyService
	config       *config.Config
	cache        ttlCache[string]
	telegramSlot chan struct{}

	fallbackMu       sync.Mutex
	fallbackImageURL string
	fallbackImageB64 string
}

var sensitiveWordFallbackImageURL = "https://img3.67.si/images/sensitive_word_error.jpg"

type ImageRequest struct {
	Prompt         string
	Model          string
	Count          int
	Size           string
	Quality        string
	ResponseFormat string
	BaseURL        string
	Stream         bool
	HistoryID      *int64
	TurnID         *int64
	Images         [][]byte
	ImageNames     []string
	ImageMIMEs     []string
	Masks          [][]byte
	MaskNames      []string
	MaskMIMEs      []string
	Reviewed       bool
}
type ImageResult struct {
	B64           string
	URL           string
	RevisedPrompt string
	Fallback      bool
	width, height int
	fileRel       string
}
type ImageError struct {
	Err            error
	Status         int
	Type           string
	Code           string
	Param          any
	ConversationID string
	AccountEmail   string
	RetryAfter     int
}

func (e *ImageError) Error() string { return e.Err.Error() }
func (e *ImageError) Unwrap() error { return e.Err }

func NewAIService(accounts *AccountService, catalog *CatalogService, images *ImageService, logs *LogService, proxy *ProxyService, config *config.Config) *AIService {
	return &AIService{accounts: accounts, catalog: catalog, images: images, logs: logs, proxy: proxy, config: config, telegramSlot: make(chan struct{}, 1)}
}

func (s *AIService) Text(ctx context.Context, modelName string, messages []map[string]any, effort string, search bool, delta func(string) error, callLog *CallLog) (string, error) {
	cfg := s.config.Snapshot()
	if modelName == "" {
		modelName = cfg.DefaultModel
	}
	callLog.Update(map[string]any{"model": modelName})
	backendModel := modelName
	if search {
		backendModel = cfg.DefaultModel
	}
	output := strings.Builder{}
	var err error
	accountTypes := map[string]bool(nil)
	if backendModel != "auto" {
		accountTypes, err = s.catalog.AccountTypesForModel(ctx, backendModel)
		if err != nil {
			callLog.Save("调用失败", "failed", map[string]any{"error": err.Error()})
			return "", err
		}
	}
	if callLog != nil && len(callLog.identity.Plans) > 0 {
		allowed := map[string]bool{}
		for _, plan := range callLog.identity.Plans {
			allowed[plan] = accountTypes == nil || accountTypes[plan]
		}
		accountTypes = allowed
	}
	attempted, conversationID, email := map[string]bool{}, "", ""
	var retryToken string
	for {
		token := retryToken
		retryToken = ""
		retrying := token != ""
		if !retrying {
			var tokenErr error
			token, tokenErr = s.accounts.TextTokenForModel(ctx, attempted, accountTypes, backendModel)
			if tokenErr != nil {
				err = tokenErr
				break
			}
		}
		attempted[token] = true
		account, accountErr := s.accounts.Account(ctx, token)
		if accountErr != nil {
			err = accountErr
			break
		}
		// 刷新可能同时更新套餐或账号状态。使用最新记录重新核对授权。
		if account.Status == "禁用" || account.Status == "异常" || (accountTypes != nil && !accountTypes[account.Type]) {
			continue
		}
		email = ""
		if account.Email != nil {
			email = *account.Email
		}
		callLog.Update(map[string]any{"account_email": email})
		callLog.Add("已选择上游账号", map[string]any{"account_email": email})
		client := chatgpt.NewOpenAIBackendAPIFromSnapshot(token, account.Proxy, s.proxy, cfg).WithAccountID(account.AccountID)
		emitted := false
		callLog.Add("开始准备上游请求", map[string]any{"model": backendModel, "thinking_effort": effort, "search": search})
		var searchStream protocol.SearchStream
		conversationID, err = client.StartConversation(ctx, messages, backendModel, effort, nil, search, func(value string) error {
			emitted = true
			if search {
				value = searchStream.Push(value)
				if value == "" {
					return nil
				}
			}
			output.WriteString(value)
			if delta != nil {
				return delta(value)
			}
			return nil
		})
		if err == nil {
			s.accounts.MarkTextUsed(ctx, token)
			if cfg.Account.RemoveConversation && conversationID != "" {
				client.DeleteConversation(context.Background(), conversationID)
			}
			break
		}
		s.accounts.RecordTextError(ctx, token, err)
		callLog.Add("上游调用失败", map[string]any{"error": err.Error(), "response_started": emitted})
		if emitted || !invalidTokenError(err) {
			break
		}
		if retrying {
			s.accounts.MarkInvalidIfTokenMatches(ctx, account.ID, token, err.Error())
			continue
		}
		refreshed, authFailed, refreshErr := s.accounts.RefreshAfterUnauthorized(ctx, token)
		if refreshErr == nil && refreshed != "" && refreshed != token && !attempted[refreshed] {
			// 正常选号按邮箱排除已试过的账号，刷新成功后直接重试一次。
			retryToken = refreshed
			continue
		}
		if authFailed {
			s.accounts.MarkInvalidIfTokenMatches(ctx, account.ID, token, err.Error())
		}
	}
	if err == nil {
		callLog.Update(map[string]any{"conversation_id": conversationID})
		callLog.Add("上游 SSE 已完成", map[string]any{"conversation_id": conversationID, "output_chars": output.Len()})
	}
	if err != nil {
		callLog.Save("调用失败", "failed", map[string]any{"error": err.Error(), "account_email": email, "conversation_id": conversationID})
	} else {
		callLog.Save("调用完成", "success", map[string]any{"account_email": email, "conversation_id": conversationID})
	}
	return output.String(), err
}

func (s *AIService) PrepareMessages(messages []map[string]any) []map[string]any {
	cfg := s.config.Snapshot()
	prompt, settings := cfg.SystemPrompt, cfg.Cache
	if prompt != "" {
		messages = append([]map[string]any{{"role": "system", "content": prompt}}, messages...)
	}
	dedup := settings.DropAdjacentDuplicates && len(messages) > 1
	if !settings.NormalizeMessages || !dedup && !settings.DropAssistantHistory {
		return messages
	}
	result := make([]map[string]any, 0, len(messages))
	var previous []byte
	for _, message := range messages {
		if settings.DropAssistantHistory && message["role"] == "assistant" {
			continue
		}
		if dedup {
			data, err := json.Marshal(message)
			if err == nil && bytes.Equal(data, previous) {
				continue
			}
			previous = data
		}
		result = append(result, message)
	}
	return result
}

// ProtocolCacheKey 按接口协议分区缓存：/v1/chat/completions 与 /v1/responses
// 归一化后的 messages 可能完全相同，key 里必须带协议，否则会互相命中对方的响应格式。
func (s *AIService) ProtocolCacheKey(protocol string, body map[string]any, messages []map[string]any, stream bool) string {
	keys := []string{"frequency_penalty", "max_completion_tokens", "max_tokens", "metadata", "model", "presence_penalty", "reasoning_effort", "response_format", "seed", "stop", "stream_options", "temperature", "thinking_effort", "tool_choice", "tools", "top_p", "user", "reasoning"}
	payload := map[string]any{"protocol": protocol, "messages": messages, "stream": stream}
	for _, key := range keys {
		if value, ok := body[key]; ok {
			payload[key] = value
		}
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func (s *AIService) ProtocolCacheEnabled(stream bool) bool {
	return s.config.Snapshot().Cache.EnabledFor(stream)
}

// Store the wire representation so cache hits need no JSON decoding or re-encoding.
func (s *AIService) CachedProtocol(key string) (string, bool) {
	return s.cache.get(key)
}

func (s *AIService) StoreProtocol(key string, stream bool, data string) {
	settings := s.config.Snapshot().Cache
	if key != "" && settings.EnabledFor(stream) {
		s.cache.put(key, data, time.Duration(settings.TTLSeconds)*time.Second, settings.MaxEntries)
	}
}

// generateImage 选一个账号生成一张图；retryable 表示换号重试可能成功（内容违规和没有可用额度不会重试）。
func (s *AIService) generateImage(ctx context.Context, request ImageRequest, callLog *CallLog, index int) (ImageResult, bool, error) {
	routes := []string{"web", "codex"}
	var plans []string
	if callLog != nil {
		routes = callLog.identity.Routes
		plans = callLog.identity.Plans
	}
	token, err := s.accounts.ImageToken(ctx, routes, plans)
	if err != nil {
		imageErr := newImageError(err)
		if imageErr.Code == "no_authorized_image_account" {
			callLog.Add("无符合该密钥授权套餐/线路的可用账号", map[string]any{"position": index, "plans": plans, "routes": routes})
		}
		return ImageResult{}, false, imageErr
	}
	success := false
	defer func() { s.accounts.ReleaseImageToken(context.Background(), token, success) }()
	account, _ := s.accounts.Account(ctx, token)
	// 先领取账号，再用同一份配置准备和发出上游请求。
	account.AccessToken = token
	codex := account.IsCodex && slices.Contains(routes, "codex")
	data, conversationID, err := s.requestImage(ctx, request, callLog, index, account, codex, s.config.Snapshot())
	if err != nil {
		imageErr := newImageError(err)
		imageErr.ConversationID = conversationID
		if account.Email != nil {
			imageErr.AccountEmail = *account.Email
		}
		return ImageResult{}, imageRetryable(imageErr), imageErr
	}
	result, err := s.saveGeneratedImage(ctx, request, callLog, index, data)
	if err != nil {
		imageErr := newImageError(err)
		imageErr.ConversationID = conversationID
		if account.Email != nil {
			imageErr.AccountEmail = *account.Email
		}
		return ImageResult{}, true, imageErr
	}
	success = true
	return result, false, nil
}

// 两种调度共用生成、流式取图与保存逻辑，配额和冷却的结算由各自的调用方处理。
func (s *AIService) requestImage(ctx context.Context, request ImageRequest, callLog *CallLog, index int, account repository.Account, codex bool, cfg config.RuntimeSettings) ([]byte, string, error) {
	token := account.AccessToken
	var err error
	email := ""
	if account.Email != nil {
		email = *account.Email
	}
	callLog.Update(map[string]any{"account_email": email})
	callLog.Add("已选择上游账号", map[string]any{"account_email": email, "position": index})
	var data []byte
	conversationID := ""
	if codex {
		encoded := make([]string, 0, len(request.Images))
		for _, image := range request.Images {
			encoded = append(encoded, base64.StdEncoding.EncodeToString(image))
		}
		callLog.Add("请求 Codex 图片生成", map[string]any{"position": index})
		data, err = chatgpt.NewCodexAPI(token, chatgpt.CodexBaseURL, account.Proxy, s.proxy).WithAccountID(account.AccountID).StartImageGen(ctx, request.Prompt, cfg.Image.CodexModel, cfg.Image.CodexImageModel, encoded, defaultString(request.Size, "2048x2048"), defaultString(request.Quality, "auto"))
		if err == nil {
			callLog.Add("Codex 图片生成完成", map[string]any{"position": index})
		}
	} else {
		client := chatgpt.NewOpenAIBackendAPIFromSnapshot(token, account.Proxy, s.proxy, cfg).WithAccountID(account.AccountID)
		callLog.Add("请求上游对话", map[string]any{"position": index, "model": cfg.DefaultModel})
		content := []any{map[string]any{"type": "text", "text": imagePrompt(request.Prompt, request.Size, request.Quality)}}
		for imageIndex, image := range request.Images {
			content = append(content, map[string]any{"type": "image", "data": image, "name": imageValue(request.ImageNames, imageIndex, "image.png"), "mime": imageValue(request.ImageMIMEs, imageIndex, "image/png")})
		}
		message := map[string]any{"role": "user", "content": content}
		if settings := imageGenerationSettings(request.Size); settings != nil {
			message["image_generation_settings"] = settings
		}
		var stream chatgpt.ImageStreamResult
		stream, err = client.StartImageConversation(ctx, []map[string]any{message}, cfg.DefaultModel)
		conversationID = stream.ConversationID
		if conversationID != "" {
			callLog.Update(map[string]any{"conversation_id": conversationID})
		}
		if err == nil {
			if conversationID != "" {
				callLog.Add("上游对话已结束", map[string]any{"conversation_id": conversationID, "position": index})
			}
			// 会话未结束时继续轮询，只有最终错误才交给动态调度判断冷却。
			var ids []string
			ids, err = client.ResolveImageIDs(ctx, stream, func() {
				callLog.Add("开始轮询上游图片", map[string]any{"conversation_id": conversationID, "position": index})
			})
			if err == nil && len(ids) > 0 {
				callLog.Add("开始下载上游图片", map[string]any{"conversation_id": conversationID, "image_ids": ids, "position": index})
				data, err = client.Download(ctx, conversationID, ids[0])
			}
		}
	}
	return data, conversationID, err
}

func (s *AIService) saveGeneratedImage(ctx context.Context, request ImageRequest, callLog *CallLog, index int, data []byte) (ImageResult, error) {
	callLog.Add("正在保存图片", map[string]any{"position": index, "bytes": len(data)})
	stored, err := s.images.Save(ctx, data, request.BaseURL, request.Prompt)
	if err != nil {
		return ImageResult{}, err
	}
	result := ImageResult{URL: stored.URL, RevisedPrompt: request.Prompt}
	if stored.Width != nil && stored.Height != nil {
		result.width, result.height = *stored.Width, *stored.Height
	}
	result.fileRel = stored.Rel
	if request.ResponseFormat != "url" {
		result.B64 = base64.StdEncoding.EncodeToString(data)
	}
	callLog.Add("图片已保存", map[string]any{"position": index, "url": stored.URL})
	return result, nil
}

func (s *AIService) fetchFallbackImage(ctx context.Context, fallbackURL string) ([]byte, int, string, error) {
	const browserUA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, fallbackURL, nil)
	if err != nil {
		return nil, 0, "", err
	}
	request.Header.Set("Accept", "image/*,*/*;q=0.8")
	request.Header.Set("User-Agent", browserUA)
	client := http.DefaultClient
	if s.proxy != nil {
		client = s.proxy.Client("", true, true)
	}
	response, err := client.Do(request)
	if err == nil {
		defer response.Body.Close()
		data, readErr := io.ReadAll(io.LimitReader(response.Body, 20<<20))
		if readErr == nil && response.StatusCode >= 200 && response.StatusCode < 300 {
			return data, response.StatusCode, response.Header.Get("Content-Type"), nil
		}
		if s.proxy == nil || (readErr == nil && response.StatusCode != http.StatusForbidden && response.StatusCode < 500) {
			return data, response.StatusCode, response.Header.Get("Content-Type"), readErr
		}
		err = readErr
	}
	if s.proxy == nil {
		return nil, 0, "", err
	}
	tlsClient, tlsErr := s.proxy.TLSClient("", true, 30)
	if tlsErr != nil {
		if err != nil {
			return nil, 0, "", err
		}
		return nil, 0, "", tlsErr
	}
	tlsReq, tlsReqErr := fhttp.NewRequestWithContext(ctx, fhttp.MethodGet, fallbackURL, nil)
	if tlsReqErr != nil {
		return nil, 0, "", tlsReqErr
	}
	tlsReq.Header.Set("Accept", "image/*,*/*;q=0.8")
	tlsReq.Header.Set("User-Agent", browserUA)
	tlsResp, tlsDoErr := tlsClient.Do(tlsReq)
	if tlsDoErr != nil {
		return nil, 0, "", tlsDoErr
	}
	defer tlsResp.Body.Close()
	data, readErr := io.ReadAll(io.LimitReader(tlsResp.Body, 20<<20))
	return data, tlsResp.StatusCode, tlsResp.Header.Get("Content-Type"), readErr
}

func (s *AIService) loadSensitiveWordFallbackBase64(ctx context.Context, fallbackURL string) (string, error) {
	s.fallbackMu.Lock()
	defer s.fallbackMu.Unlock()
	if s.fallbackImageB64 != "" && s.fallbackImageURL == fallbackURL {
		return s.fallbackImageB64, nil
	}
	reqCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	data, statusCode, rawContentType, err := s.fetchFallbackImage(reqCtx, fallbackURL)
	if err != nil {
		logJSONEvent(map[string]any{
			"event":        "sensitive_word_fallback_image_download_failed",
			"fallback_url": fallbackURL,
			"error":        err.Error(),
		})
		return "", err
	}
	contentType := strings.ToLower(strings.TrimSpace(strings.Split(rawContentType, ";")[0]))
	if (contentType == "" || contentType == "application/octet-stream" || contentType == "binary/octet-stream") && len(data) > 0 {
		contentType = strings.ToLower(strings.TrimSpace(strings.Split(http.DetectContentType(data), ";")[0]))
	}
	if statusCode < 200 || statusCode >= 300 || !strings.HasPrefix(contentType, "image/") || len(data) == 0 {
		logJSONEvent(map[string]any{
			"event":          "sensitive_word_fallback_image_invalid_response",
			"fallback_url":   fallbackURL,
			"status_code":    statusCode,
			"content_type":   contentType,
			"content_length": len(data),
		})
		return "", errors.New("failed to load sensitive word fallback image")
	}
	encoded := base64.StdEncoding.EncodeToString(data)
	s.fallbackImageURL = fallbackURL
	s.fallbackImageB64 = encoded
	return encoded, nil
}

func (s *AIService) sensitiveWordFallback(ctx context.Context, request ImageRequest) ([]ImageResult, bool, error) {
	if s.config == nil {
		return nil, false, nil
	}
	matched := s.config.MatchSensitiveWord(request.Prompt)
	if matched == "" {
		return nil, false, nil
	}
	fallbackURL := sensitiveWordFallbackImageURL
	responseFormat := request.ResponseFormat
	if responseFormat == "" {
		responseFormat = "b64_json"
	}
	logJSONEvent(map[string]any{
		"event":           "sensitive_word_fallback_image_returned",
		"matched_word":    matched,
		"match_mode":      s.config.SensitiveWordMatchModeValue(),
		"model":           request.Model,
		"requested_n":     request.Count,
		"returned_n":      1,
		"response_format": responseFormat,
		"fallback_url":    fallbackURL,
	})
	result := ImageResult{URL: fallbackURL, RevisedPrompt: request.Prompt, Fallback: true}
	if responseFormat != "url" {
		encoded, err := s.loadSensitiveWordFallbackBase64(ctx, fallbackURL)
		if err != nil {
			return nil, true, newImageError(errors.New("failed to load sensitive word fallback image"))
		}
		result.B64 = encoded
	}
	return []ImageResult{result}, true, nil
}

func (s *AIService) Images(ctx context.Context, request ImageRequest, callLog *CallLog) ([]ImageResult, error) {
	if err := ctx.Err(); err != nil {
		imageErr := newImageError(err)
		callLog.Save("调用失败", "failed", map[string]any{"error": imageErr.Error()})
		return nil, imageErr
	}
	cfg := s.config.Snapshot()
	if request.Model == "" || request.Model == "auto" {
		request.Model = cfg.ImageModelName
	}
	callLog.Update(map[string]any{"model": request.Model, "request_text": requestPreview(request.Prompt)})
	if request.Count < 1 || request.Count > 4 {
		err := errors.New("n must be between 1 and 4")
		callLog.Save("调用失败", "failed", map[string]any{"error": err.Error()})
		return nil, err
	}
	if cfg.BaseURL != "" {
		request.BaseURL = cfg.BaseURL
	}
	if results, matched, err := s.sensitiveWordFallback(ctx, request); matched {
		if err != nil {
			callLog.Save("敏感词备用图片加载失败", "failed", map[string]any{"error": err.Error()})
			return nil, err
		}
		callLog.Save("敏感词命中，返回备用图片", "success", map[string]any{"urls": []string{results[0].URL}})
		return results, nil
	}
	if request.Model != cfg.ImageModelName {
		err := newImageError(fmt.Errorf("unsupported image model, supported models: %s", cfg.ImageModelName))
		callLog.Save("调用失败", "failed", map[string]any{"error": err.Error()})
		return nil, err
	}
	if !request.Reviewed {
		if err := s.ReviewImageRequest(ctx, request, callLog); err != nil {
			imageErr := newImageError(err)
			callLog.Save("调用失败", "failed", map[string]any{"error": imageErr.Error()})
			return nil, imageErr
		}
	}
	if err := ctx.Err(); err != nil {
		imageErr := newImageError(err)
		callLog.Save("调用失败", "failed", map[string]any{"error": imageErr.Error()})
		return nil, imageErr
	}
	request.Images = applyMasks(request.Images, request.Masks)
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	// 多图请求在本地排队，等待本次请求的其他图片完成时不占用选号超时。
	var slots chan struct{}
	if cfg.Image.SchedulingMode == "dynamic" && request.Count > 1 {
		var routes, plans []string
		if callLog != nil {
			routes, plans = callLog.identity.Routes, callLog.identity.Plans
		}
		capacity, err := s.accounts.ImageCapacity(ctx, routes, plans, len(request.Images) > 0)
		if err != nil {
			callLog.Save("调用失败", "failed", map[string]any{"error": err.Error()})
			return nil, newImageError(err)
		}
		// 容量为零时仍由一次选号区分授权、冷却和其他请求占满的情况。
		slots = make(chan struct{}, max(1, min(capacity, request.Count)))
	}
	results := make([]ImageResult, request.Count)
	errs := make(chan error, request.Count)
	var wait sync.WaitGroup
	for index := range request.Count {
		wait.Go(func() {
			if cfg.Image.SchedulingMode == "dynamic" {
				if slots != nil {
					select {
					case slots <- struct{}{}:
						defer func() { <-slots }()
					case <-runCtx.Done():
						return
					}
				}
				result, err := s.generateDynamicWithRetry(runCtx, request, callLog, index, cfg.Image.AccountRetries)
				if err != nil {
					errs <- err
					cancel()
					return
				}
				results[index] = result
				return
			}
			for attempt := 0; runCtx.Err() == nil; attempt++ {
				result, retryable, err := s.generateImage(runCtx, request, callLog, index)
				if err == nil {
					results[index] = result
					return
				}
				if !retryable || attempt >= cfg.Image.AccountRetries || runCtx.Err() != nil {
					errs <- err
					cancel()
					return
				}
				callLog.Add("更换账号重试", map[string]any{"position": index, "attempt": attempt + 1, "error": err.Error()})
			}
		})
	}
	wait.Wait()
	close(errs)
	var finalErr error
	for err := range errs {
		if finalErr == nil || (ctx.Err() == nil && isCanceledError(finalErr) && !isCanceledError(err)) {
			finalErr = err
		}
	}
	if ctx.Err() != nil {
		finalErr = newImageError(ctx.Err())
	}
	if err := finalErr; err != nil {
		detail := map[string]any{"error": err.Error()}
		var imageErr *ImageError
		if errors.As(err, &imageErr) {
			if imageErr.AccountEmail != "" {
				detail["account_email"] = imageErr.AccountEmail
			}
			if imageErr.ConversationID != "" {
				detail["conversation_id"] = imageErr.ConversationID
			}
		}
		callLog.Save("调用失败", "failed", detail)
		return nil, err
	}
	urls := make([]string, 0, len(results))
	prompt := request.Prompt
	for _, result := range results {
		urls = append(urls, result.URL)
		if strings.TrimSpace(result.RevisedPrompt) != "" && prompt == request.Prompt {
			prompt = result.RevisedPrompt
		}
	}
	callLog.Save("调用完成", "success", map[string]any{"urls": urls})
	s.sendImagesToTelegramAsync(results, prompt)
	return results, nil
}

func (s *AIService) IsImageModel(model string) bool {
	return model == s.config.Snapshot().ImageModelName
}

func newImageError(err error) *ImageError {
	var imageErr *ImageError
	if errors.As(err, &imageErr) {
		return imageErr
	}
	var reviewErr *ReviewError
	if errors.As(err, &reviewErr) {
		return &ImageError{Err: reviewErr.Err, Status: reviewErr.Status, Type: reviewErr.Type, Code: reviewErr.Code}
	}
	var genErr *chatgpt.ImageGenerationError
	if errors.As(err, &genErr) {
		if genErr.PolicyViolation || chatgpt.IsContentPolicyMessage(genErr.Error()) {
			return &ImageError{Err: genErr, Status: http.StatusBadRequest, Type: "invalid_request_error", Code: "content_policy_violation"}
		}
		return &ImageError{Err: genErr, Status: http.StatusBadGateway, Type: "server_error", Code: "upstream_error"}
	}
	// 上游 prepare 接口对会话准备参数返回 400/422 时与账号无关，换号重试没有意义。
	var upstreamErr *chatgpt.UpstreamHTTPError
	if errors.As(err, &upstreamErr) && upstreamErr.Context == "/backend-api/f/conversation/prepare" && (upstreamErr.StatusCode == http.StatusBadRequest || upstreamErr.StatusCode == http.StatusUnprocessableEntity) {
		return &ImageError{Err: err, Status: http.StatusUnprocessableEntity, Type: "invalid_request_error", Code: "upstream_prepare_rejected"}
	}
	raw := err.Error()
	message := strings.ToLower(raw)
	if strings.Contains(message, "图片额度") || strings.Contains(message, "no available") && strings.Contains(message, "image quota") {
		return &ImageError{Err: errors.New("no available image quota"), Status: http.StatusTooManyRequests, Type: "insufficient_quota", Code: "insufficient_quota"}
	}
	if chatgpt.IsContentPolicyMessage(raw) {
		return &ImageError{Err: err, Status: http.StatusBadRequest, Type: "invalid_request_error", Code: "content_policy_violation"}
	}
	return &ImageError{Err: err, Status: http.StatusBadGateway, Type: "server_error", Code: "upstream_error"}
}

// imageRetryable 判断换账号重试是否有意义：内容违规、准备参数被拒和无可用额度都与单账号重试无关。
func imageRetryable(err *ImageError) bool {
	return err.Code != "content_policy_violation" && err.Code != "upstream_prepare_rejected" && err.Code != "insufficient_quota"
}

func isCanceledError(err error) bool {
	return err != nil && (errors.Is(err, context.Canceled) || strings.Contains(strings.ToLower(err.Error()), "context canceled"))
}

func imageValue(values []string, index int, fallback string) string {
	if index < len(values) && values[index] != "" {
		return values[index]
	}
	return fallback
}

func applyMasks(images [][]byte, masks [][]byte) [][]byte {
	if len(masks) == 0 {
		return images
	}
	result := make([][]byte, 0, len(images))
	for index, data := range images {
		source, err := imaging.Decode(bytes.NewReader(data))
		if err != nil {
			result = append(result, data)
			continue
		}
		maskData := masks[min(index, len(masks)-1)]
		mask, err := imaging.Decode(bytes.NewReader(maskData))
		if err != nil {
			result = append(result, data)
			continue
		}
		bounds := source.Bounds()
		resized := mask
		if mask.Bounds() != bounds {
			resized = imaging.Resize(mask, bounds.Dx(), bounds.Dy(), imaging.Lanczos)
		}
		alpha := image.NewAlpha(bounds)
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			for x := bounds.Min.X; x < bounds.Max.X; x++ {
				alpha.SetAlpha(x, y, color.Alpha{A: color.GrayModel.Convert(resized.At(x, y)).(color.Gray).Y})
			}
		}
		output := image.NewNRGBA(bounds)
		draw.DrawMask(output, bounds, source, bounds.Min, alpha, bounds.Min, draw.Src)
		buffer := bytes.NewBuffer(nil)
		if png.Encode(buffer, output) == nil {
			result = append(result, buffer.Bytes())
		} else {
			result = append(result, data)
		}
	}
	return result
}

// imagePrompt 现在只把质量提示写进正文；尺寸改由 message.metadata.image_generation_settings
// 的 aspect_ratio 表达，避免把 "2048x2048" 这类客户端参数直接塞给模型。
func imagePrompt(prompt string, size string, quality string) string {
	hints := []string{}
	if quality != "" && quality != "auto" {
		hints = append(hints, "输出图片质量为 "+quality+"。")
	}
	if len(hints) == 0 {
		return prompt
	}
	return prompt + "\n\n" + strings.Join(hints, "")
}

// imageGenerationSettings 把尺寸换算成网页端支持的宽高比枚举。
func imageGenerationSettings(size string) map[string]any {
	parts := strings.Split(strings.ToLower(strings.TrimSpace(size)), "x")
	if len(parts) != 2 {
		return nil
	}
	width, widthErr := strconv.Atoi(strings.TrimSpace(parts[0]))
	height, heightErr := strconv.Atoi(strings.TrimSpace(parts[1]))
	if widthErr != nil || heightErr != nil || width <= 0 || height <= 0 {
		return nil
	}
	ratio := float64(width) / float64(height)
	options := []struct {
		label string
		value float64
	}{{"1:1", 1}, {"4:3", 4.0 / 3}, {"3:4", 3.0 / 4}, {"16:9", 16.0 / 9}, {"9:16", 9.0 / 16}}
	best, bestDiff := "", math.MaxFloat64
	for _, option := range options {
		diff := math.Abs(math.Log(ratio / option.value))
		if diff < bestDiff {
			best, bestDiff = option.label, diff
		}
	}
	return map[string]any{"aspect_ratio": best, "image_count": 1}
}
func defaultString(value string, fallback string) string {
	if value == "" {
		return fallback
	}
	return value
}
func NewID(prefix string) string {
	return prefix + strings.ReplaceAll(fmt.Sprint(time.Now().UnixNano()), "-", "")
}
