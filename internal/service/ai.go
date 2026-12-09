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
	chatgpt "github.com/basketikun/chatgpt2api/internal/upstream"
	fhttp "github.com/bogdanfinn/fhttp"
	"github.com/disintegration/imaging"
)

type AIService struct {
	accounts *AccountService
	catalog  *CatalogService
	images   *ImageService
	logs     *LogService
	proxy    *ProxyService
	config   *config.Config
	cacheMu  sync.Mutex
	cache    map[string]cachedProtocol

	fallbackMu        sync.Mutex
	fallbackImageURL  string
	fallbackImageB64  string
}

var sensitiveWordFallbackImageURL = "https://img3.67.si/images/sensitive_word_error.jpg"
type cachedProtocol struct {
	Value     json.RawMessage
	ExpiresAt time.Time
}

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
}
type ImageError struct {
	Err            error
	Status         int
	Type           string
	Code           string
	Param          any
	ConversationID string
	AccountEmail   string
}

func (e *ImageError) Error() string { return e.Err.Error() }
func (e *ImageError) Unwrap() error { return e.Err }

func NewAIService(accounts *AccountService, catalog *CatalogService, images *ImageService, logs *LogService, proxy *ProxyService, config *config.Config) *AIService {
	return &AIService{accounts: accounts, catalog: catalog, images: images, logs: logs, proxy: proxy, config: config, cache: map[string]cachedProtocol{}}
}

func (s *AIService) Text(ctx context.Context, modelName string, messages []map[string]any, effort string, search bool, delta func(string) error, callLog *CallLog) (string, error) {
	if modelName == "" {
		modelName = s.config.DefaultModel
	}
	callLog.Update(map[string]any{"model": modelName})
	backendModel := modelName
	if search {
		backendModel = s.config.DefaultModel
	}
	output := strings.Builder{}
	var err error
	accountTypes := map[string]bool(nil)
	if backendModel != "auto" {
		accountTypes, err = s.catalog.AccountTypesForModel(ctx, backendModel)
		if err != nil {
			return "", err
		}
	}
	if plans := callLog.identity.Plans; len(plans) > 0 {
		allowed := map[string]bool{}
		for _, plan := range plans {
			allowed[plan] = accountTypes == nil || accountTypes[plan]
		}
		accountTypes = allowed
	}
	attempted, conversationID, email := map[string]bool{}, "", ""
	for {
		token, tokenErr := s.accounts.TextTokenForModel(ctx, attempted, accountTypes, backendModel)
		if tokenErr != nil {
			err = tokenErr
			break
		}
		attempted[token] = true
		account, accountErr := s.accounts.Account(ctx, token)
		if accountErr != nil {
			err = accountErr
			break
		}
		email = ""
		if account.Email != nil {
			email = *account.Email
		}
		callLog.Update(map[string]any{"account_email": email})
		callLog.Add("已选择上游账号", map[string]any{"account_email": email})
		client := chatgpt.NewOpenAIBackendAPI(token, account.Proxy, s.proxy, s.config).WithAccountID(account.AccountID)
		emitted := false
		callLog.Add("开始准备上游请求", map[string]any{"model": backendModel, "thinking_effort": effort, "search": search})
		raw, clean := "", ""
		conversationID, err = client.StartConversation(ctx, messages, backendModel, effort, nil, search, func(value string) error {
			emitted = true
			if search {
				raw += value
				next := protocol.CleanSearchText(raw)
				if !strings.HasPrefix(next, clean) {
					return nil
				}
				value = strings.TrimPrefix(next, clean)
				clean = next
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
			if s.config.Account.RemoveConversation && conversationID != "" {
				client.DeleteConversation(context.Background(), conversationID)
			}
			break
		}
		s.accounts.RecordTextError(ctx, token, err)
		callLog.Add("上游调用失败", map[string]any{"error": err.Error(), "response_started": emitted})
		if emitted || !invalidTokenError(err) {
			break
		}
		refreshed, refreshErr := s.accounts.RefreshToken(ctx, token, true)
		if refreshErr == nil && refreshed != "" && refreshed != token && !attempted[refreshed] {
			continue
		}
		s.accounts.RemoveInvalid(ctx, token)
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
	if s.config.SystemPrompt != "" {
		messages = append([]map[string]any{{"role": "system", "content": s.config.SystemPrompt}}, messages...)
	}
	if !s.config.Cache.NormalizeMessages {
		return messages
	}
	result := make([]map[string]any, 0, len(messages))
	previous := ""
	for _, message := range messages {
		if s.config.Cache.DropAssistantHistory && message["role"] == "assistant" {
			continue
		}
		data, _ := json.Marshal(message)
		signature := string(data)
		if s.config.Cache.DropAdjacentDuplicates && signature == previous {
			continue
		}
		result = append(result, message)
		previous = signature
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
	data, _ := json.Marshal(payload)
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func (s *AIService) CachedProtocol(key string, stream bool, target any) bool {
	if !s.config.Cache.Enabled || s.config.Cache.TTLSeconds <= 0 || stream && !s.config.Cache.StreamCache {
		return false
	}
	s.cacheMu.Lock()
	defer s.cacheMu.Unlock()
	item, ok := s.cache[key]
	if !ok || time.Now().After(item.ExpiresAt) {
		delete(s.cache, key)
		return false
	}
	return json.Unmarshal(item.Value, target) == nil
}

func (s *AIService) StoreProtocol(key string, stream bool, value any) {
	if !s.config.Cache.Enabled || s.config.Cache.TTLSeconds <= 0 || stream && !s.config.Cache.StreamCache {
		return
	}
	data, err := json.Marshal(value)
	if err != nil {
		return
	}
	s.cacheMu.Lock()
	defer s.cacheMu.Unlock()
	now := time.Now()
	for current, item := range s.cache {
		if now.After(item.ExpiresAt) {
			delete(s.cache, current)
		}
	}
	for len(s.cache) >= max(1, s.config.Cache.MaxEntries) {
		oldest := ""
		for current, item := range s.cache {
			if oldest == "" || item.ExpiresAt.Before(s.cache[oldest].ExpiresAt) {
				oldest = current
			}
		}
		delete(s.cache, oldest)
	}
	s.cache[key] = cachedProtocol{Value: data, ExpiresAt: now.Add(time.Duration(s.config.Cache.TTLSeconds) * time.Second)}
}

// generateImage 选一个账号生成一张图；retryable 表示换号重试可能成功（内容违规和没有可用额度不会重试）。
func (s *AIService) generateImage(ctx context.Context, request ImageRequest, callLog *CallLog, index int) (ImageResult, bool, error) {
	token, err := s.accounts.ImageToken(ctx, callLog.identity.Routes, callLog.identity.Plans)
	if err != nil {
		return ImageResult{}, false, newImageError(err)
	}
	success := false
	defer func() { s.accounts.ReleaseImageToken(context.Background(), token, success) }()
	account, _ := s.accounts.Account(ctx, token)
	codex := account.IsCodex && slices.Contains(callLog.identity.Routes, "codex")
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
		data, err = chatgpt.NewCodexAPI(token, chatgpt.CodexBaseURL, account.Proxy, s.proxy).WithAccountID(account.AccountID).StartImageGen(ctx, request.Prompt, s.config.Image.CodexModel, s.config.Image.CodexImageModel, encoded, defaultString(request.Size, "2048x2048"), defaultString(request.Quality, "auto"))
		if err == nil {
			callLog.Add("Codex 图片生成完成", map[string]any{"position": index})
		}
	} else {
		client := chatgpt.NewOpenAIBackendAPI(token, account.Proxy, s.proxy, s.config).WithAccountID(account.AccountID)
		callLog.Add("请求上游对话", map[string]any{"position": index, "model": s.config.DefaultModel})
		content := []any{map[string]any{"type": "text", "text": imagePrompt(request.Prompt, request.Size, request.Quality)}}
		for imageIndex, image := range request.Images {
			content = append(content, map[string]any{"type": "image", "data": image, "name": imageValue(request.ImageNames, imageIndex, "image.png"), "mime": imageValue(request.ImageMIMEs, imageIndex, "image/png")})
		}
		message := map[string]any{"role": "user", "content": content}
		if settings := imageGenerationSettings(request.Size); settings != nil {
			message["image_generation_settings"] = settings
		}
		policyText := strings.Builder{}
		conversationID, err = client.StartConversation(ctx, []map[string]any{message}, s.config.DefaultModel, "", []string{"picture_v2"}, false, func(value string) error {
			policyText.WriteString(value)
			return nil
		})
		if conversationID != "" {
			callLog.Update(map[string]any{"conversation_id": conversationID})
		}
		if err == nil {
			streamText := strings.TrimSpace(policyText.String())
			if strings.TrimSpace(conversationID) == "" {
				err = &chatgpt.ImageGenerationError{Message: defaultString(streamText, "ChatGPT 未返回有效会话 ID"), PolicyViolation: chatgpt.IsContentPolicyMessage(streamText)}
			} else {
				callLog.Add("上游对话已结束", map[string]any{"conversation_id": conversationID, "position": index})
				var ids []string
				var pending bool
				ids, pending, err = client.InspectImageConversation(ctx, conversationID)
				if err == nil && len(ids) == 0 {
					if chatgpt.IsContentPolicyMessage(streamText) {
						err = &chatgpt.ImageGenerationError{Message: streamText, PolicyViolation: true}
					} else if !pending {
						err = &chatgpt.ImageGenerationError{Message: defaultString(streamText, "ChatGPT 未生成图片"), PolicyViolation: chatgpt.IsContentPolicyMessage(streamText)}
					} else {
						callLog.Add("开始轮询上游图片", map[string]any{"conversation_id": conversationID, "position": index})
						ids, err = client.PollImages(ctx, conversationID)
					}
				}
				if err == nil && len(ids) > 0 {
					callLog.Add("获取到上游图片", map[string]any{"conversation_id": conversationID, "image_ids": ids, "position": index})
					data, err = client.Download(ctx, conversationID, ids[0])
				}
			}
		}
	}
	if err != nil {
		imageErr := newImageError(err)
		imageErr.ConversationID, imageErr.AccountEmail = conversationID, email
		return ImageResult{}, imageRetryable(imageErr), imageErr
	}
	stored, err := s.images.Save(ctx, data, request.BaseURL)
	if err != nil {
		imageErr := newImageError(err)
		imageErr.ConversationID, imageErr.AccountEmail = conversationID, email
		return ImageResult{}, true, imageErr
	}
	result := ImageResult{B64: base64.StdEncoding.EncodeToString(data), URL: stored.URL, RevisedPrompt: request.Prompt}
	callLog.Add("图片已保存", map[string]any{"position": index, "url": stored.URL})
	success = true
	return result, false, nil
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
	if request.Model == "" || request.Model == "auto" {
		request.Model = s.config.ImageModelName
	}
	if request.Count < 1 || request.Count > 4 {
		err := errors.New("n must be between 1 and 4")
		if callLog != nil {
			callLog.Save("调用失败", "failed", map[string]any{"error": err.Error()})
		}
		return nil, err
	}
	if s.config.BaseURL != "" {
		request.BaseURL = s.config.BaseURL
	}
	if results, matched, err := s.sensitiveWordFallback(ctx, request); matched {
		if err != nil {
			if callLog != nil {
				callLog.Save("敏感词备用图片加载失败", "failed", map[string]any{"error": err.Error()})
			}
			return nil, err
		}
		if callLog != nil {
			callLog.Save("敏感词命中，返回备用图片", "success", map[string]any{"urls": []string{results[0].URL}})
		}
		return results, nil
	}
	if !s.IsImageModel(request.Model) {
		err := newImageError(fmt.Errorf("unsupported image model, supported models: %s", s.config.ImageModelName))
		if callLog != nil {
			callLog.Save("调用失败", "failed", map[string]any{"error": err.Error()})
		}
		return nil, err
	}
	if !request.Reviewed {
		if err := s.ReviewImageRequest(ctx, request, callLog); err != nil {
			imageErr := newImageError(err)
			if callLog != nil {
				callLog.Save("调用失败", "failed", map[string]any{"error": imageErr.Error()})
			}
			return nil, imageErr
		}
	}
	request.Images = applyMasks(request.Images, request.Masks)
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	results := make([]ImageResult, request.Count)
	errs := make(chan error, request.Count)
	var wait sync.WaitGroup
	for index := range request.Count {
		wait.Add(1)
		go func(index int) {
			defer wait.Done()
			for attempt := 0; ; attempt++ {
				result, retryable, err := s.generateImage(runCtx, request, callLog, index)
				if err == nil {
					results[index] = result
					return
				}
				if !retryable || attempt >= s.config.Image.AccountRetries || runCtx.Err() != nil {
					errs <- err
					cancel()
					return
				}
				if callLog != nil {
					callLog.Add("更换账号重试", map[string]any{"position": index, "attempt": attempt + 1, "error": err.Error()})
				}
			}
		}(index)
	}
	wait.Wait()
	close(errs)
	var finalErr error
	for err := range errs {
		if finalErr == nil {
			finalErr = err
			continue
		}
		if ctx.Err() == nil && isCanceledError(finalErr) && !isCanceledError(err) {
			finalErr = err
		}
	}
	if err := finalErr; err != nil {
		detail := map[string]any{"error": err.Error()}
		var imageErr *ImageError
		if errors.As(err, &imageErr) {
			detail["account_email"], detail["conversation_id"] = imageErr.AccountEmail, imageErr.ConversationID
		}
		if callLog != nil {
			callLog.Save("调用失败", "failed", detail)
		}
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
	if callLog != nil {
		callLog.Save("调用完成", "success", map[string]any{"urls": urls})
	}
	s.sendImagesToTelegramAsync(results, prompt)
	return results, nil
}

func (s *AIService) IsImageModel(model string) bool { return model == s.config.ImageModelName }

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
		resized := imaging.Resize(mask, bounds.Dx(), bounds.Dy(), imaging.Lanczos)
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
