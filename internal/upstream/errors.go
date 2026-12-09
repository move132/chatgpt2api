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
}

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
	"违反了",
	"可能违反",
	"不符合我们的",
	"无法生成该",
	"无法生成这",
	"无法生成此",
	"不能生成该",
	"不能生成这",
	"不能生成此",
	"无法为您生成",
	"不能为您生成",
	"我无法生成",
	"我不能生成",
	"抱歉，我不能",
	"抱歉，我无法",
	"非常抱歉，我无法",
	"非常抱歉，我不能",
	"很抱歉，我无法",
	"很抱歉，我不能",
	"无法协助",
	"不能协助",
	"无法提供该",
	"不能提供该",
	"无法完成该",
	"不能完成该",
	"无法处理该",
	"不能处理该",
	"敏感内容",
	"不当内容",
	"违规内容",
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
	"i can't generate",
	"i cannot generate",
	"can't create images",
	"cannot create images",
	"unable to generate",
	"i'm unable to create",
	"i can't assist",
	"i cannot assist",
	"i can't help with that",
	"i cannot help with that",
	"unable to assist",
	"not able to generate",
	"not able to create",
	"not able to help with that",
	"i'm sorry, but i can't",
	"sorry, i can't",
	"sorry, i cannot",
}

// IsContentPolicyMessage 判断上游返回的错误或助手/工具文本是否属于内容防护限制。
// 仅用于上游输出文本与错误描述，切勿传入用户的原始请求 Prompt。
func IsContentPolicyMessage(text string) bool {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" || isToolCallParamsJSON(trimmed) {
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

// isToolCallParamsJSON 识别上游在异步生图中间态偶发输出的生图工具调用参数 JSON
// （例如 {"size":"1792x1024","n":1} 或含 referenced_image_ids 的对象），避免误判为错误。
func isToolCallParamsJSON(text string) bool {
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
}

func (e *UpstreamHTTPError) Error() string {
	return fmt.Sprintf("%s failed: HTTP %d: %s", e.Context, e.StatusCode, e.Body)
}

func responseError(context string, response *http.Response) error {
	body, _ := io.ReadAll(response.Body)
	response.Body.Close()
	return &UpstreamHTTPError{Context: context, StatusCode: response.StatusCode, Body: string(body)}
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
