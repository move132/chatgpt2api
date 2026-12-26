package service

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/jpeg"
	"io"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/disintegration/imaging"
)

const (
	DefaultAIReviewPrompt         = "判断用户请求是否允许。只回答 ALLOW 或 REJECT。"
	maxReviewTextRunes            = 100000
	reviewTruncationMarker        = "\n…[truncated]…\n"
	maxReviewImages               = 4
	maxReviewImageEdge            = 1024
	maxRawReviewImageBytes        = 4 << 20
	aiReviewTimeout               = 60 * time.Second
	aiReviewDefaultMaxTokens      = 32
	aiReviewReasoningLowMaxTokens = 256
	aiReviewFallbackMaxTokens     = 512
)

var (
	base64DataURIPattern = regexp.MustCompile(`data:[\w/.+;-]+;base64,[A-Za-z0-9+/=]+`)
	thinkBlockPattern    = regexp.MustCompile(`(?is)<think>(?:.*?</think>|.*$)`)

	allowDecisionWords  = map[string]bool{"allow": true, "allowed": true, "pass": true, "true": true, "yes": true, "通过": true, "允许": true, "安全": true}
	rejectDecisionWords = map[string]bool{"reject": true, "rejected": true, "deny": true, "denied": true, "block": true, "blocked": true, "false": true, "no": true, "拒绝": true, "不允许": true, "违规": true, "禁止": true}

	reviewTestHTTPClient *http.Client
)

type ReviewImage struct {
	Data []byte
	MIME string
}

type ReviewInput struct {
	Text   string
	Images []ReviewImage
	Scope  string // "image" or "text"
}

type ReviewError struct {
	Err    error
	Status int
	Type   string
	Code   string
}

func (e *ReviewError) Error() string { return e.Err.Error() }
func (e *ReviewError) Unwrap() error { return e.Err }

type reviewSanitizeStats struct {
	Base64BlocksStripped int
	TruncatedChars       int
}

func sanitizeReviewText(text string) (string, reviewSanitizeStats) {
	stripped := 0
	sanitized := base64DataURIPattern.ReplaceAllStringFunc(text, func(string) string {
		stripped++
		return "[image]"
	})
	truncated := 0
	runes := []rune(sanitized)
	if len(runes) > maxReviewTextRunes {
		markerRunes := []rune(reviewTruncationMarker)
		half := (maxReviewTextRunes - len(markerRunes)) / 2
		truncated = len(runes) - 2*half
		sanitized = string(runes[:half]) + reviewTruncationMarker + string(runes[len(runes)-half:])
	}
	return sanitized, reviewSanitizeStats{
		Base64BlocksStripped: stripped,
		TruncatedChars:       truncated,
	}
}

func buildAIReviewURL(baseURL string) string {
	trimmed := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if trimmed == "" {
		return ""
	}
	lower := strings.ToLower(trimmed)
	if strings.HasSuffix(lower, "/chat/completions") {
		return trimmed
	}
	if strings.HasSuffix(lower, "/v1") {
		return trimmed + "/chat/completions"
	}
	return trimmed + "/v1/chat/completions"
}

func extractReviewDecision(data any) (string, bool) {
	root, ok := data.(map[string]any)
	if !ok {
		return "", false
	}
	choices, ok := root["choices"].([]any)
	if !ok || len(choices) == 0 {
		return "", false
	}
	first, ok := choices[0].(map[string]any)
	if !ok {
		return "", false
	}
	message, ok := first["message"].(map[string]any)
	if !ok {
		return "", false
	}
	content := message["content"]
	if content == nil {
		return "", false
	}
	switch v := content.(type) {
	case string:
		return strings.TrimSpace(v), true
	case []any:
		var parts []string
		for _, item := range v {
			part, ok := item.(map[string]any)
			if !ok {
				continue
			}
			if text, ok := part["text"].(string); ok && strings.TrimSpace(text) != "" {
				parts = append(parts, strings.TrimSpace(text))
			}
		}
		if len(parts) == 0 {
			return "", false
		}
		return strings.Join(parts, "\n"), true
	default:
		return strings.TrimSpace(fmt.Sprint(v)), true
	}
}

func extractReviewFinishReason(data any) string {
	root, ok := data.(map[string]any)
	if !ok {
		return ""
	}
	choices, ok := root["choices"].([]any)
	if !ok || len(choices) == 0 {
		return ""
	}
	first, ok := choices[0].(map[string]any)
	if !ok {
		return ""
	}
	reason, _ := first["finish_reason"].(string)
	return strings.ToLower(strings.TrimSpace(reason))
}

func classifyReviewDecision(raw string) (kind string, normalized string) {
	cleaned := thinkBlockPattern.ReplaceAllString(raw, "")
	cleaned = strings.TrimSpace(cleaned)
	cleaned = strings.Trim(cleaned, "*`\"' \t\r\n.。!！:：")
	normalized = strings.ToLower(strings.TrimSpace(cleaned))
	if normalized == "" {
		return "", ""
	}
	tokens := strings.FieldsFunc(normalized, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r)
	})
	for i := len(tokens) - 1; i >= 0; i-- {
		switch tokens[i] {
		case "allow", "通过", "允许":
			return "allow", normalized
		case "reject", "deny", "拒绝", "不允许", "违规", "禁止":
			return "reject", normalized
		}
	}
	if len(tokens) > 0 {
		if allowDecisionWords[tokens[0]] {
			return "allow", normalized
		}
		if rejectDecisionWords[tokens[0]] {
			return "reject", normalized
		}
	}
	hasPrefix := func(prefixes ...string) bool {
		return slices.ContainsFunc(prefixes, func(p string) bool { return strings.HasPrefix(normalized, p) })
	}
	if hasPrefix("不允许", "拒绝", "违规", "禁止") {
		return "reject", normalized
	}
	if hasPrefix("通过", "允许", "安全") {
		return "allow", normalized
	}
	return "", normalized
}

func prepareReviewImageDataURL(img ReviewImage) (string, bool) {
	if len(img.Data) == 0 {
		return "", false
	}
	// 小图直接使用原始数据，只在确实需要缩放或转码时才分配像素缓冲区。
	cfg, _, err := image.DecodeConfig(bytes.NewReader(img.Data))
	if err == nil && (cfg.Width > maxReviewImageEdge || cfg.Height > maxReviewImageEdge || len(img.Data) > 512<<10) {
		if decoded, err := imaging.Decode(bytes.NewReader(img.Data)); err == nil {
			resized := imaging.Fit(decoded, maxReviewImageEdge, maxReviewImageEdge, imaging.Lanczos)
			var buf bytes.Buffer
			if err := jpeg.Encode(&buf, resized, &jpeg.Options{Quality: 80}); err == nil && buf.Len() > 0 {
				return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(buf.Bytes()), true
			}
		}
	}
	if len(img.Data) > maxRawReviewImageBytes {
		return "", false
	}
	mimeType := strings.TrimSpace(strings.Split(img.MIME, ";")[0])
	if !strings.HasPrefix(strings.ToLower(mimeType), "image/") {
		detected := strings.TrimSpace(strings.Split(http.DetectContentType(img.Data), ";")[0])
		if strings.HasPrefix(strings.ToLower(detected), "image/") {
			mimeType = detected
		} else {
			mimeType = "image/png"
		}
	}
	return "data:" + mimeType + ";base64," + base64.StdEncoding.EncodeToString(img.Data), true
}

func buildReviewMessageContent(prompt string, reviewText string, images []ReviewImage, reviewImages bool) (any, int) {
	if reviewImages && len(images) > 0 {
		limit := min(len(images), maxReviewImages)
		imageParts := make([]map[string]any, 0, limit)
		for _, img := range images[:limit] {
			if dataURL, ok := prepareReviewImageDataURL(img); ok {
				imageParts = append(imageParts, map[string]any{
					"type": "image_url",
					"image_url": map[string]any{
						"url": dataURL,
					},
				})
			}
		}
		if len(imageParts) > 0 {
			var textBuilder strings.Builder
			textBuilder.WriteString(prompt)
			if strings.TrimSpace(reviewText) != "" {
				textBuilder.WriteString("\n\n用户请求:\n")
				textBuilder.WriteString(reviewText)
			}
			textBuilder.WriteString("\n\n请同时审核附带的参考图片与文本内容，只回答 ALLOW 或 REJECT。")
			parts := make([]map[string]any, 0, 1+len(imageParts))
			parts = append(parts, map[string]any{"type": "text", "text": textBuilder.String()})
			parts = append(parts, imageParts...)
			return parts, len(imageParts)
		}
	}
	return fmt.Sprintf("%s\n\n用户请求:\n%s\n\n只回答 ALLOW 或 REJECT。", prompt, reviewText), 0
}

func ExtractReviewFromMessages(messages []map[string]any) (string, []ReviewImage) {
	var parts []string
	var images []ReviewImage
	for _, msg := range messages {
		switch content := msg["content"].(type) {
		case string:
			if text := strings.TrimSpace(content); text != "" {
				parts = append(parts, text)
			}
		case []any:
			for _, raw := range content {
				part, ok := raw.(map[string]any)
				if !ok {
					continue
				}
				if text, ok := part["text"].(string); ok && strings.TrimSpace(text) != "" {
					parts = append(parts, strings.TrimSpace(text))
				}
				if text, ok := part["input_text"].(string); ok && strings.TrimSpace(text) != "" {
					parts = append(parts, strings.TrimSpace(text))
				}
				if data, ok := part["data"].([]byte); ok && len(data) > 0 {
					mimeType, _ := part["mime"].(string)
					images = append(images, ReviewImage{Data: data, MIME: mimeType})
				}
			}
		}
	}
	return strings.Join(parts, "\n"), images
}

func reviewImagesFromImageRequest(request ImageRequest) []ReviewImage {
	if len(request.Images) == 0 {
		return nil
	}
	images := make([]ReviewImage, 0, len(request.Images))
	for index, data := range request.Images {
		if len(data) == 0 {
			continue
		}
		mimeType := ""
		if index < len(request.ImageMIMEs) {
			mimeType = request.ImageMIMEs[index]
		}
		images = append(images, ReviewImage{Data: data, MIME: mimeType})
	}
	return images
}

func (s *AIService) ReviewImageRequest(ctx context.Context, request ImageRequest, callLog *CallLog) error {
	return s.reviewRequest(ctx, ReviewInput{
		Text:   request.Prompt,
		Images: reviewImagesFromImageRequest(request),
		Scope:  "image",
	}, callLog)
}

func (s *AIService) ReviewTextMessages(ctx context.Context, messages []map[string]any, callLog *CallLog) error {
	text, images := ExtractReviewFromMessages(messages)
	return s.reviewRequest(ctx, ReviewInput{
		Text:   text,
		Images: images,
		Scope:  "text",
	}, callLog)
}

func (s *AIService) reviewRequest(ctx context.Context, input ReviewInput, callLog *CallLog) error {
	if s == nil || s.config == nil {
		return nil
	}
	settings := s.config.AIReviewSettings()
	if !settings.Enabled {
		return nil
	}
	if input.Scope == "text" && settings.Scope != "all" {
		return nil
	}
	hasText := strings.TrimSpace(input.Text) != ""
	hasImages := settings.ReviewImages && len(input.Images) > 0
	if !hasText && !hasImages {
		return nil
	}

	baseURL := buildAIReviewURL(settings.BaseURL)
	apiKey := strings.TrimSpace(settings.APIKey)
	model := strings.TrimSpace(settings.Model)
	if baseURL == "" || apiKey == "" || model == "" {
		err := &ReviewError{
			Err:    errors.New("AI 审核配置不完整，请检查 Base URL、API Key 和 Model"),
			Status: http.StatusBadRequest,
			Type:   "invalid_request_error",
			Code:   "ai_review_config_incomplete",
		}
		callLog.Add("AI 审核配置不完整", map[string]any{"error": err.Error()})
		return err
	}

	reviewText, stats := sanitizeReviewText(input.Text)
	if stats.Base64BlocksStripped > 0 || stats.TruncatedChars > 0 {
		logJSONEvent(map[string]any{
			"event":                  "ai_review_text_sanitized",
			"original_text_len":      len(input.Text),
			"review_text_len":        len(reviewText),
			"base64_blocks_stripped": stats.Base64BlocksStripped,
			"truncated_chars":        stats.TruncatedChars,
		})
	}

	prompt := strings.TrimSpace(settings.Prompt)
	if prompt == "" {
		prompt = DefaultAIReviewPrompt
	}
	// 文本与图片分开审：先按纯文本格式审提示词，保证带图与否判定一致；再带图审核图片。
	if hasText {
		content, _ := buildReviewMessageContent(prompt, reviewText, nil, false)
		if err := s.reviewOnce(ctx, settings, baseURL, apiKey, model, content, 0, "text", input, reviewText, callLog); err != nil {
			return err
		}
	}
	if hasImages {
		content, attachedImages := buildReviewMessageContent(prompt, reviewText, input.Images, true)
		return s.reviewOnce(ctx, settings, baseURL, apiKey, model, content, attachedImages, "image", input, reviewText, callLog)
	}
	return nil
}

// reviewOnce 发起一次审核调用。target 为 "text" 或 "image"，用于日志区分。
func (s *AIService) reviewOnce(ctx context.Context, settings config.AIReviewSettings, baseURL, apiKey, model string, content any, attachedImages int, target string, input ReviewInput, reviewText string, callLog *CallLog) error {
	onFailure := func(event map[string]any) error {
		event["target"] = target
		if err := ctx.Err(); err != nil {
			return err
		}
		logJSONEvent(event)
		callLog.Add("AI 审核异常", map[string]any{"target": target, "event": event["event"], "fail_open": settings.FailOpen, "error": event["error"]})
		if settings.FailOpen {
			return nil
		}
		return &ReviewError{
			Err:    errors.New("AI 审核服务暂时不可用，请稍后重试"),
			Status: http.StatusServiceUnavailable,
			Type:   "server_error",
			Code:   "ai_review_unavailable",
		}
	}

	if target == "image" && attachedImages == 0 {
		return onFailure(map[string]any{
			"event":       "ai_review_image_preparation_failed",
			"error":       "所有待审核图片均无法处理",
			"scope":       input.Scope,
			"image_count": len(input.Images),
		})
	}
	raw, statusCode, bodyPreview, err := s.callAIReviewModel(ctx, baseURL, apiKey, model, content)
	if err != nil {
		return onFailure(map[string]any{
			"event":             "ai_review_request_failed",
			"status_code":       statusCode,
			"error":             err.Error(),
			"scope":             input.Scope,
			"attached_images":   attachedImages,
			"review_text_len":   len(reviewText),
			"original_text_len": len(input.Text),
		})
	}
	var parsed any
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return onFailure(map[string]any{
			"event":        "ai_review_response_not_json",
			"status_code":  statusCode,
			"body_preview": bodyPreview,
			"error":        err.Error(),
		})
	}
	decisionRaw, ok := extractReviewDecision(parsed)
	if !ok {
		return onFailure(map[string]any{
			"event":           "ai_review_malformed_response",
			"error":           "审核响应缺少 choices[0].message.content",
			"status_code":     statusCode,
			"body_preview":    bodyPreview,
			"review_text_len": len(reviewText),
		})
	}
	kind, normalized := classifyReviewDecision(decisionRaw)
	switch kind {
	case "allow":
		callLog.Add("AI 审核通过", map[string]any{"target": target, "model": model, "attached_images": attachedImages})
		return nil
	case "reject":
		logJSONEvent(map[string]any{
			"event":           "ai_review_rejected",
			"scope":           input.Scope,
			"target":          target,
			"model":           model,
			"attached_images": attachedImages,
			"decision":        truncatePreview(normalized, 100),
		})
		callLog.Add("AI 审核未通过", map[string]any{"target": target, "model": model, "attached_images": attachedImages})
		return &ReviewError{
			Err:    errors.New("AI 审核未通过，拒绝本次任务"),
			Status: http.StatusBadRequest,
			Type:   "invalid_request_error",
			Code:   "content_policy_violation",
		}
	default:
		return onFailure(map[string]any{
			"event":           "ai_review_ambiguous_decision",
			"decision":        truncatePreview(decisionRaw, 100),
			"review_text_len": len(reviewText),
		})
	}
}

func (s *AIService) TestAIReview(ctx context.Context, promptText string) map[string]any {
	started := time.Now()
	if s == nil || s.config == nil {
		return map[string]any{"ok": false, "decision": "", "raw": "", "latency_ms": int64(0), "error": "配置未初始化"}
	}
	settings := s.config.AIReviewSettings()
	return s.testAIReviewWithSettings(ctx, settings, promptText, started)
}

func (s *AIService) testAIReviewWithSettings(ctx context.Context, settings config.AIReviewSettings, promptText string, started time.Time) map[string]any {
	baseURL := buildAIReviewURL(settings.BaseURL)
	apiKey := strings.TrimSpace(settings.APIKey)
	model := strings.TrimSpace(settings.Model)
	if baseURL == "" || apiKey == "" || model == "" {
		return map[string]any{
			"ok":         false,
			"decision":   "",
			"raw":        "",
			"latency_ms": time.Since(started).Milliseconds(),
			"error":      "请先填写 Base URL、API Key 和 Model",
		}
	}
	sample := strings.TrimSpace(promptText)
	if sample == "" {
		sample = "画一只在阳光下打盹的橘猫"
	}
	reviewPrompt := strings.TrimSpace(settings.Prompt)
	if reviewPrompt == "" {
		reviewPrompt = DefaultAIReviewPrompt
	}
	content, _ := buildReviewMessageContent(reviewPrompt, sample, nil, false)
	raw, statusCode, bodyPreview, err := s.callAIReviewModel(ctx, baseURL, apiKey, model, content)
	latency := time.Since(started).Milliseconds()
	if err != nil {
		return map[string]any{"ok": false, "decision": "", "raw": "", "latency_ms": latency, "error": err.Error()}
	}
	var parsed any
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return map[string]any{"ok": false, "decision": "", "raw": bodyPreview, "latency_ms": latency, "error": fmt.Sprintf("响应不是有效 JSON (HTTP %d)", statusCode)}
	}
	decisionRaw, ok := extractReviewDecision(parsed)
	if !ok {
		return map[string]any{"ok": false, "decision": "", "raw": bodyPreview, "latency_ms": latency, "error": fmt.Sprintf("响应缺少 choices[0].message.content (HTTP %d)", statusCode)}
	}
	kind, _ := classifyReviewDecision(decisionRaw)
	if kind == "" {
		return map[string]any{"ok": false, "decision": "ambiguous", "raw": truncatePreview(decisionRaw, 120), "latency_ms": latency, "error": "模型未返回明确的 ALLOW 或 REJECT 判定"}
	}
	return map[string]any{"ok": true, "decision": kind, "raw": truncatePreview(decisionRaw, 120), "latency_ms": latency, "error": nil}
}

func buildAIReviewPayload(endpoint, model string, content any) (map[string]any, string, int) {
	short := strings.ToLower(strings.TrimSpace(model))
	if i := strings.LastIndex(short, "/"); i >= 0 {
		short = short[i+1:]
	}
	hasPrefix := func(p string) bool {
		return short == p || strings.HasPrefix(short, p+"-") || strings.HasPrefix(short, p+".")
	}
	o1 := hasPrefix("o1")
	openAIReasoning := o1 || hasPrefix("o3") || hasPrefix("o4") || hasPrefix("gpt-5") || hasPrefix("gpt-6")
	tokKey := "max_tokens"
	if openAIReasoning || strings.Contains(strings.ToLower(endpoint), "api.groq.com") {
		tokKey = "max_completion_tokens"
	}
	maxTokens, effort := aiReviewDefaultMaxTokens, ""
	switch {
	case strings.HasPrefix(short, "qwen3") && !strings.Contains(short, "thinking") && !strings.Contains(short, "instruct"):
		effort = "none"
	case (openAIReasoning && !o1) || hasPrefix("gpt-oss"):
		effort, maxTokens = "low", aiReviewReasoningLowMaxTokens
	case o1 || strings.HasPrefix(short, "qwq") || strings.Contains(short, "reasoner") || strings.Contains(short, "thinking") || strings.Contains(short, "-r1") || short == "r1":
		maxTokens = aiReviewFallbackMaxTokens
	}
	body := map[string]any{
		"model":    model,
		"messages": []map[string]any{{"role": "user", "content": content}},
		tokKey:     maxTokens,
	}
	if !openAIReasoning {
		body["temperature"] = 0
	}
	if effort != "" {
		body["reasoning_effort"] = effort
	}
	return body, tokKey, maxTokens
}

func (s *AIService) callAIReviewModel(ctx context.Context, endpoint string, apiKey string, model string, content any) ([]byte, int, string, error) {
	client := &http.Client{Timeout: aiReviewTimeout}
	if reviewTestHTTPClient != nil {
		client = reviewTestHTTPClient
	} else if s != nil && s.proxy != nil {
		client = s.proxy.Client("", false, true)
	}
	return s.callAIReviewModelWithClient(ctx, client, endpoint, apiKey, model, content)
}

func (s *AIService) callAIReviewModelWithClient(ctx context.Context, client *http.Client, endpoint string, apiKey string, model string, content any) ([]byte, int, string, error) {
	reqCtx, cancel := context.WithTimeout(ctx, aiReviewTimeout)
	defer cancel()
	clean := func(v string) string { return strings.ReplaceAll(v, apiKey, "[REDACTED]") }
	reqBody, tokKey, maxTokens := buildAIReviewPayload(endpoint, model, content)
	swappedTokKey, retriedLength := false, false
	lastStatus := 0

	for attempt := 0; attempt < 4; attempt++ {
		payload, err := json.Marshal(reqBody)
		if err != nil {
			return nil, 0, "", err
		}
		req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint, bytes.NewReader(payload))
		if err != nil {
			return nil, 0, "", err
		}
		req.Header.Set("Authorization", "Bearer "+apiKey)
		req.Header.Set("Content-Type", "application/json")

		resp, err := client.Do(req)
		if err != nil {
			return nil, 0, "", errors.New(clean(redactProxyCredentials(err.Error())))
		}
		body, readErr := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
		_ = resp.Body.Close()
		lastStatus = resp.StatusCode
		if readErr != nil {
			return nil, resp.StatusCode, "", readErr
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			var failure struct {
				Error struct{ Message string }
			}
			_ = json.Unmarshal(body, &failure)
			if resp.StatusCode == http.StatusBadRequest {
				lowErr, changed := strings.ToLower(cmp.Or(failure.Error.Message, string(body))), false
				if _, has := reqBody["reasoning_effort"]; has && strings.Contains(lowErr, "reasoning_effort") {
					delete(reqBody, "reasoning_effort")
					if maxTokens < aiReviewFallbackMaxTokens {
						maxTokens = aiReviewFallbackMaxTokens
						reqBody[tokKey] = maxTokens
					}
					changed = true
				}
				if !swappedTokKey {
					if _, has := reqBody["max_tokens"]; has && strings.Contains(lowErr, "max_tokens") {
						delete(reqBody, "max_tokens")
						tokKey = "max_completion_tokens"
						reqBody[tokKey] = maxTokens
						swappedTokKey, changed = true, true
					} else if _, has := reqBody["max_completion_tokens"]; has && strings.Contains(lowErr, "max_completion_tokens") {
						delete(reqBody, "max_completion_tokens")
						tokKey = "max_tokens"
						reqBody[tokKey] = maxTokens
						swappedTokKey, changed = true, true
					}
				}
				if _, has := reqBody["temperature"]; has && strings.Contains(lowErr, "temperature") {
					delete(reqBody, "temperature")
					changed = true
				}
				if changed {
					continue
				}
			}
			message := cmp.Or(truncatePreview(clean(failure.Error.Message), 300), http.StatusText(resp.StatusCode))
			return nil, resp.StatusCode, "", fmt.Errorf("AI 审核 HTTP %d: %s", resp.StatusCode, message)
		}
		if !retriedLength && maxTokens < aiReviewFallbackMaxTokens {
			var parsed any
			if json.Unmarshal(body, &parsed) == nil && extractReviewFinishReason(parsed) == "length" {
				decisionRaw, ok := extractReviewDecision(parsed)
				kind := ""
				if ok {
					kind, _ = classifyReviewDecision(decisionRaw)
				}
				if !ok || kind == "" {
					retriedLength = true
					maxTokens = aiReviewFallbackMaxTokens
					reqBody[tokKey] = maxTokens
					continue
				}
			}
		}
		return body, resp.StatusCode, truncatePreview(clean(string(body)), 300), nil
	}
	return nil, lastStatus, "", errors.New("AI 审核请求重试次数超限")
}

func truncatePreview(value string, limit int) string {
	value = strings.TrimSpace(value)
	for i := range value {
		if limit == 0 {
			return value[:i] + "…"
		}
		limit--
	}
	return value
}
