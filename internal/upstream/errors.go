package upstream

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"strings"

	http "github.com/bogdanfinn/fhttp"
)

// ErrTokenInvalidated 表示上游返回 401，访问令牌已失效。
var ErrTokenInvalidated = errors.New("token invalidated")

// ImageGenerationError 表示上游明确返回的生图失败或内容防护限制错误。
type ImageGenerationError struct {
	Message         string
	PolicyViolation bool
	cause           error
}

func (e *ImageGenerationError) Unwrap() error { return e.cause }

func (e *ImageGenerationError) Error() string {
	if strings.TrimSpace(e.Message) != "" {
		return e.Message
	}
	if e.PolicyViolation {
		return "Image generation was rejected by upstream content policy"
	}
	return "Image generation failed upstream"
}

func newUpstreamImageError(message string, policy bool) *ImageGenerationError {
	message = strings.TrimSpace(message)
	if !policy && IsContentPolicyMessage(message) {
		policy = true
	}
	return &ImageGenerationError{Message: message, PolicyViolation: policy}
}

var contentPolicyKeywords = []string{
	"防护限制",
	"内容政策",
	"内容策略",
	"安全策略",
	"安全限制",
	"使用政策",
	"政策限制",
	"审核限制",
	"安全准则",
	"社区准则",
	"安全护栏",
	"安全系统",
	"违规内容",
	"违反了我们的",
	"违反我们的",
	"违反了有关",
	"违反有关",
	"违反了关于",
	"可能违反了关于",
	"不符合我们的政策",
	"不符合我们的安全",
	"不符合我们的使用",
	"抱歉，我不能",
	"抱歉，我无法协助",
	"非常抱歉，我不能",
	"很抱歉，我不能",
	"无法协助",
	"不能协助",
	"content policy",
	"content_policy",
	"safety policy",
	"safety_policy",
	"usage policy",
	"usage policies",
	"policy violation",
	"content_filter",
	"content filter",
	"moderation_blocked",
	"moderation blocked",
	"guardrail",
	"safety system",
	"violates our",
	"violate our",
	"against our policies",
	"did not follow our",
	"i can't assist",
	"i cannot assist",
	"i can't help with that",
	"i cannot help with that",
	"not able to help with that",
	"i'm sorry, but i can't",
	"sorry, i can't",
	"sorry, i cannot",
}

var imageFailureKeywords = []string{
	"生成失败",
	"生成出错",
	"生成图片失败",
	"生成图片时出",
	"出了点问题",
	"出现错误",
	"发生错误",
	"暂时无法生成",
	"无法生成图片",
	"error:",
	"error generating",
	"error creating",
	"failed to generate",
	"failed to create",
	"generation failed",
	"image generation error",
	"something went wrong",
	"unable to generate",
	"unable to create",
	"internal error",
	"backend unavailable",
	"timed out",
}

// IsContentPolicyMessage 判断上游返回的错误或助手/工具文本是否属于内容防护限制。
// 仅用于上游输出文本与错误描述，切勿传入用户的原始请求 Prompt。
func IsContentPolicyMessage(text string) bool {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" || IsToolCallParamsJSON(trimmed) {
		return false
	}
	lower := strings.ToLower(trimmed)
	for _, keyword := range contentPolicyKeywords {
		if strings.Contains(lower, keyword) {
			return true
		}
	}
	return false
}

// isImageFailureMessage 判断会话中已落盘的助手/工具文本是否属于明确的非策略类生图失败提示。
func isImageFailureMessage(text string) bool {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" || IsToolCallParamsJSON(trimmed) {
		return false
	}
	lower := strings.ToLower(trimmed)
	for _, keyword := range imageFailureKeywords {
		if strings.Contains(lower, keyword) {
			return true
		}
	}
	return false
}

// IsToolCallParamsJSON 识别上游在异步生图中间态偶发输出的生图工具调用参数 JSON
// （例如 {"size":"1792x1024","n":1} 或含 referenced_image_ids 的对象），避免误判为错误。
func IsToolCallParamsJSON(text string) bool {
	trimmed := strings.TrimSpace(text)
	if strings.Contains(trimmed, `"referenced_image_ids"`) {
		return true
	}
	if !strings.HasPrefix(trimmed, "{") || !strings.HasSuffix(trimmed, "}") {
		return false
	}
	var payload map[string]any
	if json.Unmarshal([]byte(trimmed), &payload) != nil || len(payload) == 0 {
		return false
	}
	if payload["error"] != nil || payload["error_code"] != nil || payload["detail"] != nil {
		return false
	}
	if _, ok := payload["aspect_ratio"]; ok {
		return true
	}
	if _, ok := payload["size"]; ok {
		if _, hasN := payload["n"]; hasN {
			return true
		}
		if _, hasPrompt := payload["prompt"]; hasPrompt {
			return true
		}
	}
	if _, hasPrompt := payload["prompt"]; hasPrompt && payload["message"] == nil {
		return true
	}
	return false
}

type UpstreamHTTPError struct {
	Context    string
	StatusCode int
	Body       string
	RetryAfter string
}

func (e *UpstreamHTTPError) Error() string {
	return fmt.Sprintf("%s failed: HTTP %d: %s", e.Context, e.StatusCode, e.Body)
}

// CodexStreamError 保留流式错误中的限流代码和重置时间，供调度层判断冷却时间。
type CodexStreamError struct {
	Code            string
	Message         string
	ResetsAt        int64
	ResetsInSeconds int
}

func (e *CodexStreamError) Error() string {
	if reason := firstNonEmpty(e.Message, e.Code); reason != "" {
		return "Codex 图片生成失败: " + reason
	}
	return "Codex 图片生成失败"
}

func responseError(context string, response *http.Response) error {
	body, _ := io.ReadAll(response.Body)
	response.Body.Close()
	return &UpstreamHTTPError{
		Context:    context,
		StatusCode: response.StatusCode,
		Body:       string(body),
		RetryAfter: strings.TrimSpace(response.Header.Get("Retry-After")),
	}
}

func isPostGenerationRetrievalContext(ctx string) bool {
	return strings.HasPrefix(ctx, "/backend-api/conversations/") ||
		strings.HasPrefix(ctx, "/backend-api/conversation/") ||
		strings.HasPrefix(ctx, "/backend-api/files/download/") ||
		ctx == "image download"
}

// transientFragments match connection-level failures that are worth retrying.
// The upstream link (especially through a proxy egress) intermittently returns
// EOF / reset; a single retry nearly always succeeds, so these must not fail a
// task outright.
var transientFragments = []string{
	"eof",
	"connection reset",
	"connection refused",
	"connection aborted",
	"broken pipe",
	"i/o timeout",
	"tls handshake",
	"stream error",
	"unexpected eof",
	"no such host",
	"network is unreachable",
	"server closed idle connection",
	"http2: ",
}

// isTransientUpstreamError reports whether retrying the same request is
// likely to succeed.
func isTransientUpstreamError(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) {
		return false
	}
	var imageErr *ImageGenerationError
	if errors.As(err, &imageErr) {
		return false
	}
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var netErr net.Error
	if errors.As(err, &netErr) {
		return true
	}
	var httpErr *UpstreamHTTPError
	if errors.As(err, &httpErr) {
		return httpErr.StatusCode == http.StatusTooManyRequests || httpErr.StatusCode >= 500
	}
	message := strings.ToLower(err.Error())
	for _, fragment := range transientFragments {
		if strings.Contains(message, fragment) {
			return true
		}
	}
	return false
}
