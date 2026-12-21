package upstream

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"strings"

	http "github.com/bogdanfinn/fhttp"
	"github.com/google/uuid"
)

const CodexBaseURL = "https://chatgpt.com/backend-api/codex/responses"

// Codex CLI 的当前客户端版本，/backend-api/codex/models 用它做能力协商。
const CodexClientVersion = "0.171.0"
const codexUserAgent = "codex_cli_rs/" + CodexClientVersion + " (Windows 11; x86_64)"

type CodexAPI struct {
	token        string
	accountID    string
	baseurl      string
	accountProxy string
	proxy        ClientProvider
}

func NewCodexAPI(token string, baseurl string, accountProxy string, proxy ClientProvider) *CodexAPI {
	if baseurl == "" {
		baseurl = CodexBaseURL
	}
	return &CodexAPI{token: token, baseurl: baseurl, accountProxy: accountProxy, proxy: proxy}
}

// WithAccountID 设置 ChatGPT-Account-ID，Codex 接口在多账号场景下需要它。
func (c *CodexAPI) WithAccountID(accountID string) *CodexAPI {
	c.accountID = accountID
	return c
}

func (c *CodexAPI) Headers() map[string]string {
	headers := map[string]string{"Authorization": "Bearer " + c.token, "Content-Type": "application/json", "OpenAI-Beta": "responses=experimental", "originator": "codex_cli_rs", "session_id": uuid.NewString(), "User-Agent": codexUserAgent, "Accept": "text/event-stream"}
	if c.accountID != "" {
		headers["ChatGPT-Account-ID"] = c.accountID
	}
	return headers
}

func (c *CodexAPI) ImageInput(prompt string, images []string) []map[string]any {
	content := []map[string]any{{"type": "input_text", "text": prompt}}
	for _, image := range images {
		if !strings.HasPrefix(image, "data:image/") {
			image = "data:image/png;base64," + image
		}
		content = append(content, map[string]any{"type": "input_image", "image_url": image})
	}
	return []map[string]any{{"role": "user", "content": content}}
}

func (c *CodexAPI) StartImageGen(ctx context.Context, prompt string, model string, imageModel string, images []string, size string, quality string) ([]byte, error) {
	payload := map[string]any{"model": model, "instructions": "Use the image_generation tool to create exactly one image for the user's request. Return the generated image result.", "store": false, "input": c.ImageInput(prompt, images), "tools": []map[string]any{{"type": "image_generation", "model": imageModel, "action": map[bool]string{true: "edit", false: "generate"}[len(images) > 0], "size": size, "quality": quality, "output_format": "png"}}, "tool_choice": map[string]string{"type": "image_generation"}, "parallel_tool_calls": false, "stream": true}
	data, _ := json.Marshal(payload)
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseurl, bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	for key, value := range c.Headers() {
		request.Header.Set(key, value)
	}
	client, err := c.proxy.TLSClient(c.accountProxy, false, 1200)
	if err != nil {
		return nil, err
	}
	response, err := client.Do(request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		return nil, responseError("/backend-api/codex/responses", response)
	}
	return c.ReadImage(response.Body)
}

// ReadImage 读取 Codex Responses 流里的图片结果。
// 新版本把结果放在 response.output_item.done 的 image_generation_call 里，
// 也可能在 response.completed 的 output 数组里返回。
func (c *CodexAPI) ReadImage(reader io.Reader) ([]byte, error) {
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, 64*1024), 64*1024*1024)
	var textOutput strings.Builder
	for scanner.Scan() {
		// 图片事件可能包含数 MB 的 Base64，直接解析扫描缓冲区。
		raw, ok := bytes.CutPrefix(bytes.TrimSpace(scanner.Bytes()), []byte("data:"))
		raw = bytes.TrimSpace(raw)
		if !ok || len(raw) == 0 {
			continue
		}
		if bytes.Equal(raw, []byte("[DONE]")) {
			break
		}
		var event map[string]any
		if json.Unmarshal(raw, &event) != nil {
			continue
		}
		if errText, policy := extractErrorValue(event["error"]); errText != "" {
			return nil, newCodexImageError(errText, policy, event)
		}
		eventType, _ := event["type"].(string)
		if strings.Contains(eventType, "error") {
			reason, policy := codexReadableError(event)
			return nil, newCodexImageError(firstNonEmpty(reason, eventType), policy || isPolicyCode(eventType), event)
		}
		switch eventType {
		case "response.output_text.delta":
			if delta, ok := event["delta"].(string); ok {
				textOutput.WriteString(delta)
			}
		case "response.image_generation_call.failed":
			item, _ := event["item"].(map[string]any)
			if err := codexItemError(item, event); err != nil {
				return nil, err
			}
			reason, policy := codexReadableError(event)
			return nil, newCodexImageError(firstNonEmpty(reason, "image generation call failed"), policy, event)
		case "response.output_item.done":
			item, _ := event["item"].(map[string]any)
			if data, ok := decodeCodexImageItem(item); ok {
				return data, nil
			}
			if err := codexItemError(item, nil); err != nil {
				return nil, err
			}
			if text := codexMessageItemText(item); text != "" && textOutput.Len() == 0 {
				textOutput.WriteString(text)
			}
		case "response.failed", "response.cancelled", "response.incomplete":
			response, _ := event["response"].(map[string]any)
			if response == nil {
				response = event
			}
			if eventType == "response.incomplete" {
				output, _ := response["output"].([]any)
				for _, rawItem := range output {
					item, _ := rawItem.(map[string]any)
					if data, ok := decodeCodexImageItem(item); ok {
						return data, nil
					}
				}
			}
			return nil, codexResponseFailure(response, textOutput.String(), eventType)
		case "response.completed":
			response, _ := event["response"].(map[string]any)
			output, _ := response["output"].([]any)
			var refusalText string
			for _, rawItem := range output {
				item, _ := rawItem.(map[string]any)
				if data, ok := decodeCodexImageItem(item); ok {
					return data, nil
				}
				if err := codexItemError(item, nil); err != nil {
					return nil, err
				}
				if text := codexMessageItemText(item); text != "" {
					refusalText = text
				}
			}
			return nil, codexResponseFailure(response, firstNonEmpty(refusalText, textOutput.String()), eventType)
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if text := strings.TrimSpace(textOutput.String()); text != "" {
		return nil, newCodexImageError(text, false, nil)
	}
	return nil, errors.New("No image result found in response")
}

func newCodexImageError(reason string, policy bool, fields map[string]any) *ImageGenerationError {
	reason = strings.TrimSpace(reason)
	streamErr := parseCodexStreamError(fields)
	streamErr.Message = firstNonEmpty(streamErr.Message, reason)
	policy = policy || isPolicyCode(streamErr.Code) || IsContentPolicyMessage(reason)
	if reason == "" {
		reason = "Codex 图片生成失败"
	} else if !strings.HasPrefix(reason, "Codex 图片生成失败") && !policy {
		reason = "Codex 图片生成失败: " + reason
	}
	return &ImageGenerationError{Message: reason, PolicyViolation: policy, cause: streamErr}
}

func parseCodexStreamError(value map[string]any) *CodexStreamError {
	for _, key := range []string{"error", "incomplete_details", "status_details"} {
		if nested, ok := value[key].(map[string]any); ok && len(nested) != 0 {
			return parseCodexStreamError(nested)
		}
	}
	// ReadImage 使用 json.Unmarshal 解析到 map[string]any，数值字段均为 float64。
	resetsAt, _ := value["resets_at"].(float64)
	resetsIn, _ := value["resets_in_seconds"].(float64)
	if resetsIn == 0 {
		resetsIn, _ = value["clears_in"].(float64)
	}
	return &CodexStreamError{
		Code:            errorStringField(value, "code", "reason", "type"),
		Message:         errorStringField(value, "message", "detail"),
		ResetsAt:        int64(resetsAt),
		ResetsInSeconds: int(resetsIn),
	}
}

func codexItemError(item map[string]any, fallback map[string]any) *ImageGenerationError {
	if item != nil {
		if errText, policy := extractErrorValue(item["error"]); errText != "" {
			return newCodexImageError(errText, policy, item)
		}
		kind, _ := item["type"].(string)
		status, _ := item["status"].(string)
		status = strings.ToLower(strings.TrimSpace(status))
		if (kind == "image_generation_call" || kind == "image_generation") && (status == "failed" || status == "cancelled" || status == "incomplete") {
			reason, policy := codexReadableError(item)
			reason = firstNonEmpty(reason, "image generation call "+status)
			return newCodexImageError(reason, policy || isPolicyCode(reason), item)
		}
	}
	if fallback != nil {
		if reason, policy := codexReadableError(fallback); reason != "" {
			return newCodexImageError(reason, policy, fallback)
		}
	}
	return nil
}

func codexReadableError(value map[string]any) (string, bool) {
	if value == nil {
		return "", false
	}
	if errText, policy := extractErrorValue(value["error"]); errText != "" {
		return errText, policy
	}
	code, _ := value["code"].(string)
	policy := isPolicyCode(code)
	for _, key := range []string{"message", "detail"} {
		if text, ok := value[key].(string); ok && strings.TrimSpace(text) != "" {
			trimmed := strings.TrimSpace(text)
			return trimmed, policy || IsContentPolicyMessage(trimmed)
		}
	}
	for _, nestedKey := range []string{"incomplete_details", "status_details"} {
		if details, ok := value[nestedKey].(map[string]any); ok {
			if errText, nestedPolicy := extractErrorValue(details["error"]); errText != "" {
				return errText, policy || nestedPolicy
			}
			for _, key := range []string{"message", "reason"} {
				if text, ok := details[key].(string); ok && strings.TrimSpace(text) != "" {
					trimmed := strings.TrimSpace(text)
					return trimmed, policy || isPolicyCode(trimmed) || IsContentPolicyMessage(trimmed)
				}
			}
		}
	}
	if strings.TrimSpace(code) != "" {
		return strings.TrimSpace(code), policy
	}
	return "", policy
}

func codexMessageItemText(item map[string]any) string {
	if item == nil {
		return ""
	}
	kind, _ := item["type"].(string)
	if kind != "message" {
		return ""
	}
	contents, _ := item["content"].([]any)
	var out strings.Builder
	for _, raw := range contents {
		part, _ := raw.(map[string]any)
		if text, ok := part["text"].(string); ok && text != "" {
			out.WriteString(text)
		} else if refusal, ok := part["refusal"].(string); ok && refusal != "" {
			out.WriteString(refusal)
		}
	}
	return strings.TrimSpace(out.String())
}

func codexResponseFailure(response map[string]any, fallbackText string, eventType string) *ImageGenerationError {
	if response != nil {
		if errText, policy := extractErrorValue(response["error"]); errText != "" {
			return newCodexImageError(errText, policy, response)
		}
		if details, ok := response["incomplete_details"].(map[string]any); ok {
			reason, _ := details["reason"].(string)
			reason = strings.TrimSpace(reason)
			if reason != "" {
				policy := isPolicyCode(reason) || IsContentPolicyMessage(fallbackText)
				return newCodexImageError(firstNonEmpty(fallbackText, "response incomplete ("+reason+")"), policy, details)
			}
		}
		if reason, policy := codexReadableError(response); reason != "" {
			return newCodexImageError(reason, policy, response)
		}
	}
	if strings.TrimSpace(fallbackText) != "" {
		return newCodexImageError(fallbackText, false, response)
	}
	if eventType == "response.completed" {
		return newCodexImageError("No image result found in response", false, response)
	}
	return newCodexImageError("upstream "+eventType, false, response)
}

func decodeCodexImageItem(item map[string]any) ([]byte, bool) {
	if item == nil {
		return nil, false
	}
	kind, _ := item["type"].(string)
	if kind != "image_generation_call" && kind != "image_generation" {
		return nil, false
	}
	result, _ := item["result"].(string)
	if result == "" {
		return nil, false
	}
	data, err := base64.StdEncoding.DecodeString(result)
	if err != nil || len(data) == 0 {
		return nil, false
	}
	return data, true
}

func errorStringField(value map[string]any, keys ...string) string {
	for _, key := range keys {
		if text, ok := value[key].(string); ok && strings.TrimSpace(text) != "" {
			return strings.TrimSpace(text)
		}
	}
	return ""
}

func messageString(value map[string]any) string {
	if text := errorStringField(value, "message", "detail", "reason", "code"); text != "" {
		return text
	}
	data, _ := json.Marshal(value)
	return string(data)
}
