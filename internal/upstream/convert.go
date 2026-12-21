package upstream

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"strings"
	"time"

	"github.com/google/uuid"
	_ "golang.org/x/image/bmp"
	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/webp"
)

// ConvertThinkingEffort 保留上游支持的完整档位。不同套餐/模型开放的档位不同
// （免费号常见 standard / extended，Pro/Codex 还可能支持 low / medium / high /
// xhigh / max / ultra），这里只把别名归一化，其余非空值原样透传。
func ConvertThinkingEffort(value string) string {
	value = strings.ToLower(strings.TrimSpace(value))
	switch value {
	case "", "auto", "default":
		return ""
	case "extra-high", "extra_high":
		return "xhigh"
	default:
		return value
	}
}

func (u *OpenAIBackendAPI) convertMessage(ctx context.Context, message map[string]any) (map[string]any, error) {
	role, _ := message["role"].(string)
	if role == "" {
		role = "user"
	}
	parts := []any{}
	attachments := []map[string]any{}
	switch content := message["content"].(type) {
	case string:
		parts = append(parts, content)
	case []any:
		text := strings.Builder{}
		for _, raw := range content {
			item, _ := raw.(map[string]any)
			if item["type"] == "text" || item["type"] == "input_text" {
				text.WriteString(fmt.Sprint(item["text"]))
			}
			if item["type"] == "image" {
				data, ok := item["data"].([]byte)
				if !ok {
					return nil, errors.New("image data must be bytes")
				}
				width, height, mimeType, err := imageMetadata(data)
				if err != nil {
					return nil, err
				}
				name, _ := item["name"].(string)
				if name == "" {
					name = "image.png"
				}
				uploaded, err := u.Upload(ctx, data, width, height, mimeType, name)
				if err != nil {
					return nil, err
				}
				fileID := fmt.Sprint(uploaded["file_id"])
				parts = append(parts, map[string]any{"content_type": "image_asset_pointer", "asset_pointer": "sediment://" + fileID, "width": width, "height": height, "size_bytes": len(data)})
				attachment := map[string]any{"id": fileID, "name": name, "size": len(data), "width": width, "height": height, "mime_type": mimeType, "source": "local"}
				if libraryID, ok := uploaded["library_file_id"].(string); ok && libraryID != "" {
					attachment["library_file_id"] = libraryID
				}
				attachments = append(attachments, attachment)
			}
		}
		if text.Len() > 0 {
			parts = append(parts, text.String())
		}
	default:
		return nil, errors.New("only string or list message content is supported")
	}
	contentType := "text"
	if len(attachments) > 0 {
		contentType = "multimodal_text"
	}
	messageID := uuid.NewString()
	metadata := map[string]any{}
	if role == "user" {
		metadata["automation_creation_attribution"] = map[string]any{"origin": "conversation", "flow_id": messageID}
	}
	if len(attachments) > 0 {
		metadata["attachments"] = attachments
	}
	if settings, ok := message["image_generation_settings"]; ok && settings != nil {
		metadata["image_generation_settings"] = settings
	}
	return map[string]any{"id": messageID, "author": map[string]any{"role": role, "name": nil, "metadata": map[string]any{}}, "create_time": float64(time.Now().UnixNano()) / 1e9, "update_time": nil, "content": map[string]any{"content_type": contentType, "parts": parts}, "metadata": metadata, "channel": nil, "recipient": "all", "status": "finished_successfully", "end_turn": nil, "weight": 1}, nil
}

func readConversationSSE(reader io.Reader, delta func(string) error) (string, error) {
	return readConversationSSEWithTextRequirement(reader, delta, true)
}

func readConversationSSEWithTextRequirement(reader io.Reader, delta func(string) error, requireText bool, createdCallbacks ...func(string) error) (string, error) {
	conversationID, _, err := readConversationSSEWithMessage(reader, delta, requireText, createdCallbacks...)
	return conversationID, err
}

type conversationSSEResult struct {
	ConversationID string
	MessageID      string
	Text           string
	ImageIDs       []string
	ToolInvoked    bool
}

// readConversationSSEWithMessage also returns the assistant message id seen on
// the stream, so callers that need to address that message afterwards (speech
// synthesis) can skip a second round trip to fetch the conversation.
func readConversationSSEWithMessage(reader io.Reader, delta func(string) error, requireText bool, createdCallbacks ...func(string) error) (string, string, error) {
	state, err := readConversationSSEState(reader, delta, requireText, createdCallbacks...)
	return state.ConversationID, state.MessageID, err
}

func readConversationSSEState(reader io.Reader, delta func(string) error, requireText bool, createdCallbacks ...func(string) error) (conversationSSEResult, error) {
	var created func(string) error
	if len(createdCallbacks) > 0 {
		created = createdCallbacks[0]
	}
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, 64*1024), 32*1024*1024)
	state := conversationSSEResult{}
	current := ""
	completedFallbackText, completedFallbackID := "", ""
	commentaryPolicyText, moderationMessage := "", ""
	nonFinalText := ""
	nonFinalActive, sawUserTurn, moderationBlocked := false, false, false
	seenImages := map[string]bool{}
	eventCounts := map[string]int{}
	channels := map[string]bool{}
	started, createdSent := false, false
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		value := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if value == "[DONE]" {
			break
		}
		var event map[string]any
		if json.Unmarshal([]byte(value), &event) != nil {
			eventCounts["invalid_json"]++
			continue
		}
		eventType, _ := event["type"].(string)
		if eventType == "" {
			eventType = "event"
			if event["v"] != nil {
				eventType = "delta"
			}
		}
		eventCounts[eventType]++
		if id, ok := event["conversation_id"].(string); ok && id != "" {
			state.ConversationID = id
		}
		if nested, ok := event["v"].(map[string]any); ok {
			if id, ok := nested["conversation_id"].(string); ok && id != "" {
				state.ConversationID = id
			}
		}
		if !createdSent && state.ConversationID != "" {
			createdSent = true
			if created != nil {
				if err := created(state.ConversationID); err != nil {
					return state, err
				}
			}
		}
		if streamErr := sseEventError(event, eventType); streamErr != nil {
			if !requireText {
				return state, webSSEError(streamErr, event)
			}
			return state, streamErr
		}
		if blocked, msg := sseModerationBlocked(event, eventType); blocked {
			moderationBlocked = true
			if msg != "" {
				moderationMessage = msg
			}
		}
		if eventType == "server_ste_metadata" {
			if meta, ok := event["metadata"].(map[string]any); ok && meta["tool_invoked"] == true {
				state.ToolInvoked = true
			}
		}
		if rawMessage := eventMessage(event); rawMessage != nil {
			role := messageRole(rawMessage)
			if role == "user" || eventType == "input_message" {
				sawUserTurn = true
				completedFallbackText, completedFallbackID = "", ""
				nonFinalActive, nonFinalText = false, ""
			} else if role == "assistant" || role == "tool" {
				for _, fileID := range messageGeneratedImageIDs(rawMessage) {
					if !seenImages[fileID] {
						seenImages[fileID] = true
						state.ImageIDs = append(state.ImageIDs, fileID)
					}
				}
				if messageInvokesImageTool(rawMessage) {
					state.ToolInvoked = true
				}
				if msgErr := structuredMessageError(rawMessage); msgErr != nil {
					if !requireText {
						return state, webSSEError(msgErr, rawMessage)
					}
					return state, msgErr
				}
				if !requireText && assistantMessage(event) == nil {
					nonFinalActive = true
					nonFinalText = messageText(rawMessage)
					if notice := strings.TrimSpace(nonFinalText); IsContentPolicyMessage(notice) {
						commentaryPolicyText = notice
					}
				} else {
					nonFinalActive = false
				}
			}
		} else if eventType == "input_message" {
			sawUserTurn = true
			completedFallbackText, completedFallbackID = "", ""
			nonFinalActive, nonFinalText = false, ""
		} else if !requireText && nonFinalActive {
			nonFinalText = applyConversationTextPatch(event, nonFinalText)
			if IsToolCallParamsJSON(nonFinalText) {
				state.ToolInvoked = true
			}
			if notice := strings.TrimSpace(nonFinalText); IsContentPolicyMessage(notice) {
				commentaryPolicyText = notice
			}
		}
		text := current
		message := assistantMessage(event)
		if message != nil {
			channels[fmt.Sprint(message["channel"])] = true
			id, _ := message["id"].(string)
			status, _ := message["status"].(string)
			if !started && (message["end_turn"] == true || strings.HasPrefix(status, "finished")) {
				if !requireText || sawUserTurn {
					if candidate := messageText(message); candidate != "" {
						completedFallbackText = candidate
						completedFallbackID = id
					}
				}
				continue
			}
			if state.MessageID != "" && id != "" && id != state.MessageID {
				continue
			}
			started = true
			completedFallbackText, completedFallbackID = "", ""
			if state.MessageID == "" {
				state.MessageID = id
			}
			if value := messageText(message); value != "" {
				text = value
			}
		} else if started {
			text = applyConversationTextPatch(event, current)
		} else {
			continue
		}
		if text == current {
			continue
		}
		next := text
		if strings.HasPrefix(text, current) {
			next = strings.TrimPrefix(text, current)
		}
		current = text
		if IsToolCallParamsJSON(current) {
			state.ToolInvoked = true
		}
		if next != "" && delta != nil {
			if err := delta(next); err != nil {
				state.Text = current
				return state, err
			}
		}
	}
	if err := scanner.Err(); err != nil {
		state.Text = current
		return state, err
	}
	if !started && current == "" && completedFallbackText != "" {
		current = completedFallbackText
		if state.MessageID == "" {
			state.MessageID = completedFallbackID
		}
		if delta != nil {
			if err := delta(current); err != nil {
				state.Text = current
				return state, err
			}
		}
	}
	if moderationBlocked {
		defaultReason := "Request was rejected by upstream content policy"
		if !requireText {
			defaultReason = "Image generation was rejected by upstream content policy"
		}
		reason := firstNonEmpty(current, commentaryPolicyText, moderationMessage, defaultReason)
		state.Text = reason
		return state, newUpstreamImageError(reason, true)
	}
	if !requireText && len(state.ImageIDs) == 0 && current == "" && commentaryPolicyText != "" {
		current = commentaryPolicyText
		if delta != nil {
			if err := delta(commentaryPolicyText); err != nil {
				state.Text = current
				return state, err
			}
		}
	}
	state.Text = current
	if current == "" && requireText {
		return state, fmt.Errorf("ChatGPT SSE completed without assistant text: conversation_id=%s, events=%v, assistant_channels=%v", defaultConversationID(state.ConversationID), eventCounts, channels)
	}
	return state, nil
}

func imageMetadata(data []byte) (int, int, string, error) {
	metadata, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return 0, 0, "", err
	}
	if format == "jpg" {
		format = "jpeg"
	}
	return metadata.Width, metadata.Height, "image/" + format, nil
}

func defaultConversationID(value string) string {
	if value == "" {
		return "unknown"
	}
	return value
}

func assistantMessage(event map[string]any) map[string]any {
	candidates := []map[string]any{event}
	if value, ok := event["v"].(map[string]any); ok {
		candidates = append(candidates, value)
	}
	for _, candidate := range candidates {
		message, _ := candidate["message"].(map[string]any)
		author, _ := message["author"].(map[string]any)
		metadata, _ := message["metadata"].(map[string]any)
		recipient, _ := message["recipient"].(string)
		channel, _ := message["channel"].(string)
		if author["role"] == "assistant" && (metadata["is_visually_hidden_from_conversation"] != true || channel == "final") && (recipient == "" || recipient == "all") && (channel == "" || channel == "final") {
			return message
		}
	}
	return nil
}

func messageText(message map[string]any) string {
	content, _ := message["content"].(map[string]any)
	parts, _ := content["parts"].([]any)
	result := strings.Builder{}
	for _, part := range parts {
		if text, ok := part.(string); ok {
			result.WriteString(text)
		}
	}
	if result.Len() == 0 {
		if text, ok := content["text"].(string); ok {
			result.WriteString(text)
		}
	}
	return result.String()
}

func applyConversationTextPatch(event map[string]any, current string) string {
	if event["p"] == "/message/content/parts/0" {
		value, _ := event["v"].(string)
		if event["o"] == "replace" {
			return value
		}
		return current + value
	}
	if value, ok := event["v"].(string); ok && event["p"] == nil && event["o"] == nil {
		return current + value
	}
	if values, ok := event["v"].([]any); ok {
		for _, raw := range values {
			if operation, ok := raw.(map[string]any); ok {
				current = applyConversationTextPatch(operation, current)
			}
		}
	}
	return current
}

func isPolicyCode(value string) bool {
	lower := strings.ToLower(strings.TrimSpace(value))
	if lower == "" || lower == "<nil>" {
		return false
	}
	for _, token := range []string{"content_policy", "safety_policy", "policy_violation", "moderation", "content_filter", "safety_system", "guardrail"} {
		if strings.Contains(lower, token) {
			return true
		}
	}
	return false
}

func extractErrorValue(raw any) (string, bool) {
	switch value := raw.(type) {
	case nil, bool:
		return "", false
	case []any:
		if len(value) == 0 {
			return "", false
		}
		text := strings.TrimSpace(fmt.Sprint(value))
		return text, isPolicyCode(text) || IsContentPolicyMessage(text)
	case string:
		text := strings.TrimSpace(value)
		return text, isPolicyCode(text) || IsContentPolicyMessage(text)
	case map[string]any:
		if len(value) == 0 {
			return "", false
		}
		code := fmt.Sprint(value["code"]) + " " + fmt.Sprint(value["type"])
		text := strings.TrimSpace(messageString(value))
		return text, isPolicyCode(code) || IsContentPolicyMessage(text)
	default:
		text := strings.TrimSpace(fmt.Sprint(value))
		return text, isPolicyCode(text) || IsContentPolicyMessage(text)
	}
}

// Web 生图流的错误码和提示可能分开返回。保留原错误，以便调用方继续识别内容违规和快速失败。
func webSSEError(err *ImageGenerationError, event map[string]any) error {
	if err.PolicyViolation {
		return err
	}
	metadata, _ := event["metadata"].(map[string]any)
	var details []string
	for _, value := range []map[string]any{event, metadata} {
		nested, _ := value["error"].(map[string]any)
		for _, field := range []string{
			errorStringField(value, "error_code", "code"),
			errorStringField(value, "error"),
			errorStringField(nested, "code", "error_code", "reason", "type"),
			errorStringField(value, "message", "detail"),
			errorStringField(nested, "message", "detail"),
		} {
			if field != "" && field != err.Message {
				details = append(details, field)
			}
		}
	}
	if len(details) > 0 {
		return fmt.Errorf("ChatGPT SSE upstream error: %s: %w", strings.Join(details, " "), err)
	}
	return fmt.Errorf("ChatGPT SSE upstream error: %w", err)
}

func sseEventError(event map[string]any, eventType string) *ImageGenerationError {
	errText, errPolicy := extractErrorValue(event["error"])
	codeText, codePolicy := extractErrorValue(event["error_code"])
	isErrorType := eventType == "error" || eventType == "system_error"
	if errText == "" && codeText == "" && !isErrorType {
		return nil
	}
	msgText := ""
	if text, ok := event["message"].(string); ok {
		msgText = strings.TrimSpace(text)
	} else if text, ok := event["detail"].(string); ok {
		msgText = strings.TrimSpace(text)
	}
	reason := firstNonEmpty(errText, msgText, codeText)
	if reason == "" {
		reason = "Upstream stream error"
	}
	return newUpstreamImageError(reason, errPolicy || codePolicy || isPolicyCode(msgText))
}

func sseModerationBlocked(event map[string]any, eventType string) (bool, string) {
	if mod, ok := event["moderation_response"].(map[string]any); ok && mod["blocked"] == true {
		text, _ := mod["message"].(string)
		return true, strings.TrimSpace(text)
	}
	if eventType == "moderation" && event["blocked"] == true {
		text, _ := event["message"].(string)
		return true, strings.TrimSpace(text)
	}
	return false, ""
}

func eventMessage(event map[string]any) map[string]any {
	if msg, ok := event["message"].(map[string]any); ok {
		return msg
	}
	if msg, ok := event["input_message"].(map[string]any); ok {
		return msg
	}
	if nested, ok := event["v"].(map[string]any); ok {
		if msg, ok := nested["message"].(map[string]any); ok {
			return msg
		}
	}
	return nil
}

func messageRole(message map[string]any) string {
	author, _ := message["author"].(map[string]any)
	role, _ := author["role"].(string)
	return strings.ToLower(strings.TrimSpace(role))
}

func isImageToolMessage(message map[string]any) bool {
	author, _ := message["author"].(map[string]any)
	metadata, _ := message["metadata"].(map[string]any)
	name, _ := author["name"].(string)
	return author["role"] == "tool" || metadata["image_gen_async"] == true || metadata["async_task_type"] == "image_gen" || strings.HasPrefix(name, "t2uay3k") || name == "image_gen"
}

func messageInvokesImageTool(message map[string]any) bool {
	if isImageToolMessage(message) {
		return true
	}
	recipient, _ := message["recipient"].(string)
	if recipient == "image_gen" || strings.HasPrefix(recipient, "t2uay3k") || strings.Contains(recipient, "image_gen") {
		return true
	}
	return IsToolCallParamsJSON(messageText(message))
}

func messageGeneratedImageIDs(message map[string]any) []string {
	if !isImageToolMessage(message) {
		return nil
	}
	content, _ := message["content"].(map[string]any)
	parts, _ := content["parts"].([]any)
	result := []string{}
	for _, rawPart := range parts {
		part, _ := rawPart.(map[string]any)
		partMetadata, _ := part["metadata"].(map[string]any)
		if part["content_type"] != "image_asset_pointer" {
			continue
		}
		if partMetadata["generation"] == nil || partMetadata["generation"] == false {
			continue
		}
		pointer, _ := part["asset_pointer"].(string)
		fileID := strings.TrimPrefix(strings.TrimPrefix(pointer, "sediment://"), "file-service://")
		if fileID != "" {
			result = append(result, fileID)
		}
	}
	return result
}

func structuredMessageError(message map[string]any) *ImageGenerationError {
	status, _ := message["status"].(string)
	status = strings.ToLower(strings.TrimSpace(status))
	metadata, _ := message["metadata"].(map[string]any)
	content, _ := message["content"].(map[string]any)
	contentType, _ := content["content_type"].(string)
	contentType = strings.ToLower(strings.TrimSpace(contentType))

	isErr := metadata["is_error"] == true
	metaErrText, metaPolicy := extractErrorValue(metadata["error"])
	codeErrText, codePolicy := extractErrorValue(metadata["error_code"])
	msgErrText, msgPolicy := extractErrorValue(message["error"])
	statusErr := status == "error" || status == "failed" || status == "cancelled"
	contentErr := contentType == "system_error" || contentType == "error"
	if !isErr && metaErrText == "" && codeErrText == "" && msgErrText == "" && !statusErr && !contentErr {
		return nil
	}
	text := strings.TrimSpace(messageText(message))
	if text != "" && IsToolCallParamsJSON(text) && !statusErr && !contentErr {
		return nil
	}
	policy := metaPolicy || codePolicy || msgPolicy
	if finishDetails, ok := metadata["finish_details"].(map[string]any); ok {
		if isPolicyCode(fmt.Sprint(finishDetails["type"])) || isPolicyCode(fmt.Sprint(finishDetails["reason"])) {
			policy = true
		}
	}
	reason := firstNonEmpty(text, metaErrText, msgErrText, codeErrText, "Upstream message returned error")
	return newUpstreamImageError(reason, policy)
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if trimmed := strings.TrimSpace(value); trimmed != "" {
			return trimmed
		}
	}
	return ""
}
