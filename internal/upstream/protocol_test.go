package upstream

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
	fhttp "github.com/bogdanfinn/fhttp"
	tls_client "github.com/bogdanfinn/tls-client"
)

func TestConvertThinkingEffort(t *testing.T) {
	cases := map[string]string{"auto": "", "default": "", "": "", "standard": "standard", "low": "low", "medium": "medium", "minimal": "minimal", "extended": "extended", "high": "high", "xhigh": "xhigh", "max": "max", "ultra": "ultra", "none": "none", "extra-high": "xhigh", " HIGH ": "high"}
	for input, expected := range cases {
		if actual := ConvertThinkingEffort(input); actual != expected {
			t.Fatalf("ConvertThinkingEffort(%q) = %q, want %q", input, actual, expected)
		}
	}
}

func TestConversationPayloadUsesCurrentFields(t *testing.T) {
	api := &OpenAIBackendAPI{options: OpenAIBackendOptions{DefaultThinkingEffort: "extended"}}
	payload := api.conversationPayload([]map[string]any{{"role": "user", "content": "hi"}}, "auto", "", []string{"picture_v2"}, true)
	for _, stale := range []string{"conversation_mode", "supports_buffering", "force_parallel_switch", "paragen_cot_summary_display_override", "enable_message_followups"} {
		if _, ok := payload[stale]; ok {
			t.Fatalf("payload still contains non-current field %q", stale)
		}
	}
	for _, key := range []string{"turn_attribution", "action", "messages", "model", "parent_message_id", "client_prepare_state", "supported_encodings", "genui_state_snapshots", "client_contextual_info", "timezone", "timezone_offset_min"} {
		if _, ok := payload[key]; !ok {
			t.Fatalf("payload missing field %q", key)
		}
	}
	if payload["thinking_effort"] != "extended" {
		t.Fatalf("thinking_effort = %v", payload["thinking_effort"])
	}
	if payload["force_use_search"] != true {
		t.Fatal("search flag missing")
	}
	hints, _ := payload["system_hints"].([]string)
	if !containsString(hints, "search") || !containsString(hints, "picture_v2") {
		t.Fatalf("unexpected hints: %v", hints)
	}
	contextual, _ := payload["client_contextual_info"].(map[string]any)
	if contextual["app_name"] != "chatgpt.com" || contextual["app_surface"] != "codex_browser" {
		t.Fatalf("unexpected contextual info: %v", contextual)
	}
	turnAttribution, _ := payload["turn_attribution"].(map[string]string)
	if turnAttribution["turn_trigger"] != "composer" {
		t.Fatalf("unexpected turn attribution: %v", turnAttribution)
	}
	if snapshots, ok := payload["genui_state_snapshots"].([]any); !ok || len(snapshots) != 0 {
		t.Fatalf("unexpected genui snapshots: %v", payload["genui_state_snapshots"])
	}
}

func TestConversationPayloadOmitsEmptyHints(t *testing.T) {
	api := &OpenAIBackendAPI{}
	payload := api.conversationPayload([]map[string]any{{"role": "user", "content": "hi"}}, "auto", "", nil, false)
	if _, ok := payload["system_hints"]; ok {
		t.Fatal("system_hints should be omitted for a normal chat")
	}
	if _, ok := payload["thinking_effort"]; ok {
		t.Fatal("thinking_effort should be omitted when auto")
	}
}

func TestConvertMessageCurrentShape(t *testing.T) {
	api := &OpenAIBackendAPI{}
	message, err := api.convertMessage(context.Background(), map[string]any{"role": "user", "content": "hello", "image_generation_settings": map[string]any{"aspect_ratio": "16:9"}})
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"channel", "recipient", "status", "end_turn", "weight"} {
		if _, ok := message[key]; !ok {
			t.Fatalf("message missing field %q", key)
		}
	}
	metadata, _ := message["metadata"].(map[string]any)
	settings, _ := metadata["image_generation_settings"].(map[string]any)
	if settings["aspect_ratio"] != "16:9" {
		t.Fatalf("image settings missing: %v", metadata)
	}
	author, _ := message["author"].(map[string]any)
	if author["role"] != "user" {
		t.Fatalf("author = %v", author)
	}
	if _, ok := author["metadata"]; !ok {
		t.Fatal("author metadata missing")
	}
}

func TestGeneratedImageIDsFromMapping(t *testing.T) {
	detail := map[string]any{"current_node": "node-2", "mapping": map[string]any{
		"node-root": map[string]any{"id": "node-root", "parent": nil, "message": nil},
		"node-1": map[string]any{"id": "node-1", "parent": "node-root", "message": map[string]any{
			"author":      map[string]any{"role": "tool", "name": "t2uay3k.sj1i4kz"},
			"create_time": float64(2),
			"content": map[string]any{"content_type": "multimodal_text", "parts": []any{
				map[string]any{"content_type": "image_asset_pointer", "asset_pointer": "sediment://file_abc", "metadata": map[string]any{"generation": map[string]any{"gen_id": "g1"}}},
			}},
		}},
		"node-2": map[string]any{"id": "node-2", "parent": "node-1", "message": map[string]any{
			"author":      map[string]any{"role": "tool", "name": "image_gen"},
			"create_time": float64(3),
			"content": map[string]any{"content_type": "multimodal_text", "parts": []any{
				map[string]any{"content_type": "image_asset_pointer", "asset_pointer": "file-service://file_def", "metadata": map[string]any{"generation": map[string]any{"gen_id": "g2"}}},
			}},
		}},
	}}
	ids := generatedImageIDs(detail)
	if len(ids) != 2 || ids[0] != "file_abc" || ids[1] != "file_def" {
		t.Fatalf("unexpected ids: %v", ids)
	}
}

func TestConversationRequestShapeMatchesCapture(t *testing.T) {
	api := &OpenAIBackendAPI{}
	message, err := api.convertMessage(context.Background(), map[string]any{"role": "user", "content": "只回复两个字：收到"})
	if err != nil {
		t.Fatal(err)
	}
	payload := api.conversationPayload([]map[string]any{message}, "auto", "", nil, false)
	data, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	if err := json.Unmarshal(data, &body); err != nil {
		t.Fatal(err)
	}
	assertKeys(t, body, "turn_attribution", "action", "messages", "model", "parent_message_id", "timezone", "timezone_offset_min", "is_do_not_remember", "client_contextual_info", "local_function_names", "supported_encodings", "genui_state_snapshots", "client_prepare_state")
	for _, forbidden := range []string{"conversation_mode", "system_hints", "supports_buffering", "force_parallel_switch", "paragen_cot_summary_display_override", "enable_message_followups"} {
		if _, ok := body[forbidden]; ok {
			t.Fatalf("normal text request should not contain %q", forbidden)
		}
	}
	messages, _ := body["messages"].([]any)
	if len(messages) != 1 {
		t.Fatalf("messages = %v", body["messages"])
	}
	item, _ := messages[0].(map[string]any)
	assertKeys(t, item, "author", "channel", "content", "create_time", "end_turn", "id", "metadata", "recipient", "status", "update_time", "weight")
	author, _ := item["author"].(map[string]any)
	assertKeys(t, author, "metadata", "name", "role")
	if author["name"] != nil {
		t.Fatalf("author.name = %v", author["name"])
	}
	metadata, _ := item["metadata"].(map[string]any)
	assertKeys(t, metadata, "automation_creation_attribution")
	attribution, _ := metadata["automation_creation_attribution"].(map[string]any)
	if attribution["origin"] != "conversation" || attribution["flow_id"] != item["id"] {
		t.Fatalf("unexpected attribution: %v", attribution)
	}
}

func TestImageRequestAddsSystemHints(t *testing.T) {
	api := &OpenAIBackendAPI{}
	message, err := api.convertMessage(context.Background(), map[string]any{"role": "user", "content": "画一个红苹果"})
	if err != nil {
		t.Fatal(err)
	}
	hints := []string{"picture_v2"}
	payload := api.conversationPayload([]map[string]any{message}, "auto", "", hints, false)
	applySystemHints([]map[string]any{message}, hints)
	if values, _ := payload["system_hints"].([]string); len(values) != 1 || values[0] != "picture_v2" {
		t.Fatalf("top-level system_hints = %v", payload["system_hints"])
	}
	metadata, _ := message["metadata"].(map[string]any)
	if values, _ := metadata["system_hints"].([]string); len(values) != 1 || values[0] != "picture_v2" {
		t.Fatalf("message system_hints = %v", metadata["system_hints"])
	}
}

func assertKeys(t *testing.T, value map[string]any, keys ...string) {
	t.Helper()
	for _, key := range keys {
		if _, ok := value[key]; !ok {
			t.Fatalf("missing key %q in %v", key, value)
		}
	}
}

func TestPreparePayloadIncludesAttachments(t *testing.T) {
	body := preparePayload("auto", []string{"picture_v2"}, []string{"image/png"}, []string{"file_a", "file_b"})
	assertKeys(t, body, "client_prepare_state", "action", "model", "parent_message_id", "timezone", "timezone_offset_min", "is_do_not_remember", "local_function_names", "client_prepare_dispatch", "client_prepare_source", "system_hints", "attachment_mime_types", "prepare_image_upload_ids")
	if body["client_prepare_state"] != "sent" {
		t.Fatalf("client_prepare_state = %v", body["client_prepare_state"])
	}
	if _, ok := body["messages"]; ok {
		t.Fatal("prepare payload must not contain messages")
	}
	if _, ok := body["partial_query"]; ok {
		t.Fatal("prepare payload must not contain partial_query")
	}
	mimeTypes, _ := body["attachment_mime_types"].([]string)
	if len(mimeTypes) != 1 || mimeTypes[0] != "image/png" {
		t.Fatalf("attachment_mime_types = %v", body["attachment_mime_types"])
	}
	uploadIDs, _ := body["prepare_image_upload_ids"].([]string)
	if len(uploadIDs) != 2 || uploadIDs[0] != "file_a" || uploadIDs[1] != "file_b" {
		t.Fatalf("prepare_image_upload_ids = %v", body["prepare_image_upload_ids"])
	}
}

func TestConversationAttachments(t *testing.T) {
	messages := []map[string]any{{
		"metadata": map[string]any{
			"attachments": []map[string]any{
				{"id": "file_a", "mime_type": "image/png"},
				{"id": "file_b", "mime_type": "image/png"},
				{"id": "file_c", "mime_type": "image/jpeg"},
			},
		},
	}}
	mimeTypes, uploadIDs := conversationAttachments(messages)
	if len(mimeTypes) != 2 || mimeTypes[0] != "image/jpeg" || mimeTypes[1] != "image/png" {
		t.Fatalf("mimeTypes = %v", mimeTypes)
	}
	if len(uploadIDs) != 3 || uploadIDs[0] != "file_a" || uploadIDs[2] != "file_c" {
		t.Fatalf("uploadIDs = %v", uploadIDs)
	}
}

func TestInspectImageConversationCases(t *testing.T) {
	refusal := "非常抱歉，生成的图片可能违反了关于裸露、色情或情色内容的防护限制。如果你认为此判断有误，请重试或修改提示语。"

	t.Run("success_with_generated_image", func(t *testing.T) {
		detail := map[string]any{"messages": []any{
			map[string]any{"author": map[string]any{"role": "user"}, "content": map[string]any{"parts": []any{"画一只猫"}}},
			map[string]any{"author": map[string]any{"role": "tool", "name": "t2uay3k.sj1i4kz"}, "status": "finished_successfully", "content": map[string]any{"parts": []any{
				map[string]any{"content_type": "image_asset_pointer", "asset_pointer": "sediment://file_00000000112233445566778899aabbcc", "metadata": map[string]any{"generation": map[string]any{"gen_id": "g1"}}},
			}}},
		}}
		ids, pending, err := inspectImageConversation(detail)
		if err != nil || pending || len(ids) != 1 || ids[0] != "file_00000000112233445566778899aabbcc" {
			t.Fatalf("ids=%v pending=%v err=%v", ids, pending, err)
		}
	})

	t.Run("post_generation_chinese_policy_refusal_aborts", func(t *testing.T) {
		detail := map[string]any{"messages": []any{
			map[string]any{"author": map[string]any{"role": "user"}, "content": map[string]any{"parts": []any{"prompt"}}},
			map[string]any{"author": map[string]any{"role": "assistant"}, "metadata": map[string]any{"image_gen_async": true}, "channel": "commentary", "content": map[string]any{"parts": []any{`{"size":"1024x1024","n":1}`}}},
			map[string]any{"author": map[string]any{"role": "assistant"}, "status": "finished_successfully", "end_turn": true, "channel": "final", "content": map[string]any{"parts": []any{refusal}}},
		}}
		ids, pending, err := inspectImageConversation(detail)
		var genErr *ImageGenerationError
		if len(ids) != 0 || pending || !errors.As(err, &genErr) || !genErr.PolicyViolation {
			t.Fatalf("ids=%v pending=%v err=%v", ids, pending, err)
		}
	})

	t.Run("async_image_generation_with_progress_text_stays_pending", func(t *testing.T) {
		detail := map[string]any{"messages": []any{
			map[string]any{"author": map[string]any{"role": "user"}, "content": map[string]any{"parts": []any{"画一片森林"}}},
			map[string]any{"author": map[string]any{"role": "assistant"}, "recipient": "t2uay3k.sj1i4kz", "channel": "commentary", "content": map[string]any{"parts": []any{`{"prompt":"forest","size":"1024x1024"}`}}},
			map[string]any{"author": map[string]any{"role": "tool", "name": "t2uay3k.sj1i4kz"}, "metadata": map[string]any{"image_gen_async": true}, "status": "finished_successfully", "content": map[string]any{"parts": []any{"Async generation started"}}},
			map[string]any{"author": map[string]any{"role": "assistant"}, "channel": "final", "status": "finished_successfully", "end_turn": true, "content": map[string]any{"parts": []any{"正在为您生成图片，请稍候。"}}},
		}}
		ids, pending, err := inspectImageConversation(detail)
		if err != nil || !pending || len(ids) != 0 {
			t.Fatalf("expected pending=true err=nil, got ids=%v pending=%v err=%v", ids, pending, err)
		}
	})

	t.Run("sync_tool_failure_without_async_aborts_immediately", func(t *testing.T) {
		detail := map[string]any{"messages": []any{
			map[string]any{"author": map[string]any{"role": "user"}, "content": map[string]any{"parts": []any{"画一只鸟"}}},
			map[string]any{"author": map[string]any{"role": "assistant"}, "recipient": "t2uay3k.sj1i4kz", "channel": "commentary", "content": map[string]any{"parts": []any{`{"prompt":"bird","size":"1024x1024","n":1}`}}},
			map[string]any{"author": map[string]any{"role": "tool", "name": "t2uay3k.sj1i4kz"}, "status": "finished_successfully", "content": map[string]any{"content_type": "text", "parts": []any{"Error: internal rendering backend unavailable"}}},
		}}
		_, pending, err := inspectImageConversation(detail)
		var genErr *ImageGenerationError
		if pending || !errors.As(err, &genErr) || genErr.PolicyViolation {
			t.Fatalf("expected immediate non-policy tool failure, got pending=%v err=%v", pending, err)
		}
	})

	t.Run("no_tool_invoked_plain_text_completion_aborts", func(t *testing.T) {
		detail := map[string]any{"messages": []any{
			map[string]any{"author": map[string]any{"role": "user"}, "content": map[string]any{"parts": []any{"画图"}}},
			map[string]any{"author": map[string]any{"role": "assistant"}, "channel": "final", "status": "finished_successfully", "end_turn": true, "content": map[string]any{"parts": []any{"这里是文字说明而非图片"}}},
		}}
		_, pending, err := inspectImageConversation(detail)
		if pending || err == nil {
			t.Fatalf("expected non-pending failure, got pending=%v err=%v", pending, err)
		}
	})

	t.Run("async_non_policy_error_aborts_instead_of_hanging", func(t *testing.T) {
		detail := map[string]any{"messages": []any{
			map[string]any{"author": map[string]any{"role": "user"}, "content": map[string]any{"parts": []any{"画一片大海"}}},
			map[string]any{"author": map[string]any{"role": "tool", "name": "t2uay3k.sj1i4kz"}, "metadata": map[string]any{"image_gen_async": true}, "status": "finished_successfully", "content": map[string]any{"parts": []any{"Async generation started"}}},
			map[string]any{"author": map[string]any{"role": "assistant"}, "channel": "final", "status": "finished_successfully", "end_turn": true, "content": map[string]any{"parts": []any{"抱歉，生成图片时出了点问题，请稍后重试。"}}},
		}}
		_, pending, err := inspectImageConversation(detail)
		var genErr *ImageGenerationError
		if pending || !errors.As(err, &genErr) || genErr.PolicyViolation {
			t.Fatalf("expected immediate non-policy failure, got pending=%v err=%v", pending, err)
		}
	})
}

type mockTLSClient struct {
	tls_client.HttpClient
	do func(*fhttp.Request) (*fhttp.Response, error)
}

func (m mockTLSClient) Do(req *fhttp.Request) (*fhttp.Response, error) {
	return m.do(req)
}

type mockClientProvider struct {
	do func(*fhttp.Request) (*fhttp.Response, error)
}

func (p mockClientProvider) TLSClient(string, bool, ...int) (tls_client.HttpClient, error) {
	return mockTLSClient{do: p.do}, nil
}

func (p mockClientProvider) UpstreamClearance(context.Context, string) (string, map[string]string) {
	return "", nil
}

func TestPollImagesAbortsImmediatelyWhenAsyncGenerationFails(t *testing.T) {
	var calls atomic.Int32
	refusal := "非常抱歉，生成的图片可能违反了关于裸露、色情或情色内容的防护限制。如果你认为此判断有误，请重试或修改提示语。"
	provider := mockClientProvider{do: func(req *fhttp.Request) (*fhttp.Response, error) {
		count := calls.Add(1)
		var payload map[string]any
		if count == 1 {
			payload = map[string]any{"messages": []any{
				map[string]any{"author": map[string]any{"role": "user"}, "content": map[string]any{"parts": []any{"test"}}},
				map[string]any{"author": map[string]any{"role": "tool", "name": "t2uay3k.sj1i4kz"}, "metadata": map[string]any{"image_gen_async": true}, "status": "in_progress"},
			}}
		} else {
			payload = map[string]any{"messages": []any{
				map[string]any{"author": map[string]any{"role": "user"}, "content": map[string]any{"parts": []any{"test"}}},
				map[string]any{"author": map[string]any{"role": "assistant"}, "channel": "final", "status": "finished_successfully", "end_turn": true, "content": map[string]any{"parts": []any{refusal}}},
			}}
		}
		raw, _ := json.Marshal(payload)
		return &fhttp.Response{
			StatusCode: 200,
			Body:       io.NopCloser(strings.NewReader(string(raw))),
			Header:     fhttp.Header{"Content-Type": []string{"application/json"}},
		}, nil
	}}
	cfg := &config.Config{Image: config.ImageSettings{PollTimeoutSeconds: 300, PollIntervalSeconds: 0.02, PollInitialWaitSeconds: 0.01}}
	client := NewOpenAIBackendAPI("token", "", provider, cfg)

	start := time.Now()
	_, err := client.PollImages(context.Background(), "conv_async_fail")
	elapsed := time.Since(start)
	if elapsed > 2*time.Second {
		t.Fatalf("PollImages did not abort immediately, took %v", elapsed)
	}
	var genErr *ImageGenerationError
	if !errors.As(err, &genErr) || !genErr.PolicyViolation {
		t.Fatalf("expected PolicyViolation ImageGenerationError, got %v", err)
	}
	if calls.Load() != 2 {
		t.Fatalf("expected exactly 2 poll requests, got %d", calls.Load())
	}
}

func TestCodexReadImageAbortsImmediatelyOnFailures(t *testing.T) {
	api := &CodexAPI{}

	t.Run("response_failed_policy_violation", func(t *testing.T) {
		stream := `data: {"type":"response.failed","response":{"error":{"code":"content_policy_violation","message":"Your request was rejected as a result of our safety system."}}}` + "\n"
		_, err := api.ReadImage(&panicAfterReader{reader: strings.NewReader(stream)})
		var genErr *ImageGenerationError
		if !errors.As(err, &genErr) || !genErr.PolicyViolation {
			t.Fatalf("expected policy violation, got %v", err)
		}
	})

	t.Run("response_incomplete_content_filter", func(t *testing.T) {
		stream := `data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"content_filter"}}}` + "\n"
		_, err := api.ReadImage(&panicAfterReader{reader: strings.NewReader(stream)})
		var genErr *ImageGenerationError
		if !errors.As(err, &genErr) || !genErr.PolicyViolation {
			t.Fatalf("expected content_filter policy violation, got %v", err)
		}
	})

	t.Run("output_item_failed_server_error", func(t *testing.T) {
		stream := `data: {"type":"response.output_item.done","item":{"type":"image_generation_call","status":"failed","error":{"code":"server_error","message":"Image backend crashed"}}}` + "\n"
		_, err := api.ReadImage(&panicAfterReader{reader: strings.NewReader(stream)})
		var genErr *ImageGenerationError
		if !errors.As(err, &genErr) || genErr.PolicyViolation {
			t.Fatalf("expected non-policy ImageGenerationError, got %v", err)
		}
	})

	t.Run("response_completed_without_image_aborts_before_eof", func(t *testing.T) {
		stream := `data: {"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"非常抱歉，生成的图片可能违反了关于裸露、色情或情色内容的防护限制。"}]}]}}` + "\n"
		_, err := api.ReadImage(&panicAfterReader{reader: strings.NewReader(stream)})
		var genErr *ImageGenerationError
		if !errors.As(err, &genErr) || !genErr.PolicyViolation {
			t.Fatalf("expected policy violation on completed refusal message, got %v", err)
		}
	})

	t.Run("output_item_failed_without_error_field_does_not_leak_json", func(t *testing.T) {
		stream := `data: {"type":"response.output_item.done","item":{"id":"ig_internal_1","type":"image_generation_call","status":"failed","result":null}}` + "\n"
		_, err := api.ReadImage(&panicAfterReader{reader: strings.NewReader(stream)})
		var genErr *ImageGenerationError
		if !errors.As(err, &genErr) || genErr.PolicyViolation {
			t.Fatalf("expected non-policy ImageGenerationError, got %v", err)
		}
		if strings.Contains(genErr.Error(), "ig_internal_1") || strings.Contains(genErr.Error(), "{") {
			t.Fatalf("error message leaked raw JSON item: %q", genErr.Error())
		}
	})

	t.Run("top_level_error_event_recognizes_policy_code", func(t *testing.T) {
		stream := `data: {"type":"error","code":"moderation_blocked","message":"Request blocked"}` + "\n"
		_, err := api.ReadImage(&panicAfterReader{reader: strings.NewReader(stream)})
		var genErr *ImageGenerationError
		if !errors.As(err, &genErr) || !genErr.PolicyViolation {
			t.Fatalf("expected PolicyViolation=true from error code, got %v", err)
		}
	})
}

func TestResolveImageIDsUsesStreamIDsAndToleratesPersistenceLag(t *testing.T) {
	t.Run("uses_stream_image_ids_without_extra_request", func(t *testing.T) {
		var calls atomic.Int32
		provider := mockClientProvider{do: func(req *fhttp.Request) (*fhttp.Response, error) {
			calls.Add(1)
			return nil, errors.New("unexpected conversation fetch")
		}}
		client := NewOpenAIBackendAPI("token", "", provider, &config.Config{})
		ids, err := client.ResolveImageIDs(context.Background(), ImageStreamResult{
			ConversationID: "conv_1",
			ImageIDs:       []string{"file_00000000112233445566778899aabbcc"},
			ToolInvoked:    true,
		}, nil)
		if err != nil || len(ids) != 1 || ids[0] != "file_00000000112233445566778899aabbcc" {
			t.Fatalf("ids=%v err=%v", ids, err)
		}
		if calls.Load() != 0 {
			t.Fatalf("expected 0 HTTP requests, got %d", calls.Load())
		}
	})

	t.Run("tolerates_persistence_lag_when_tool_was_invoked_in_stream", func(t *testing.T) {
		var calls atomic.Int32
		provider := mockClientProvider{do: func(req *fhttp.Request) (*fhttp.Response, error) {
			count := calls.Add(1)
			var payload map[string]any
			if count == 1 {
				// 模拟 0ms 会话查询时 assistant 结束语已落盘，但 tool 图片消息尚未落盘
				payload = map[string]any{"messages": []any{
					map[string]any{"author": map[string]any{"role": "user"}, "content": map[string]any{"parts": []any{"画一只猫"}}},
					map[string]any{"author": map[string]any{"role": "assistant"}, "channel": "final", "status": "finished_successfully", "end_turn": true, "content": map[string]any{"parts": []any{"这是为您生成的猫咪插画！"}}},
				}}
			} else {
				payload = map[string]any{"messages": []any{
					map[string]any{"author": map[string]any{"role": "user"}, "content": map[string]any{"parts": []any{"画一只猫"}}},
					map[string]any{"author": map[string]any{"role": "tool", "name": "t2uay3k.sj1i4kz"}, "status": "finished_successfully", "content": map[string]any{"parts": []any{
						map[string]any{"content_type": "image_asset_pointer", "asset_pointer": "sediment://file_00000000aabbccddeeff001122334455", "metadata": map[string]any{"generation": map[string]any{"gen_id": "g2"}}},
					}}},
					map[string]any{"author": map[string]any{"role": "assistant"}, "channel": "final", "status": "finished_successfully", "end_turn": true, "content": map[string]any{"parts": []any{"这是为您生成的猫咪插画！"}}},
				}}
			}
			raw, _ := json.Marshal(payload)
			return &fhttp.Response{
				StatusCode: 200,
				Body:       io.NopCloser(strings.NewReader(string(raw))),
				Header:     fhttp.Header{"Content-Type": []string{"application/json"}},
			}, nil
		}}
		cfg := &config.Config{Image: config.ImageSettings{PollTimeoutSeconds: 5, PollIntervalSeconds: 0.02, PollInitialWaitSeconds: 0.01}}
		client := NewOpenAIBackendAPI("token", "", provider, cfg)
		ids, err := client.ResolveImageIDs(context.Background(), ImageStreamResult{
			ConversationID: "conv_lag",
			Text:           "这是为您生成的猫咪插画！",
			ToolInvoked:    true,
		}, nil)
		if err != nil || len(ids) != 1 || ids[0] != "file_00000000aabbccddeeff001122334455" {
			t.Fatalf("expected lag tolerance to recover image id, got ids=%v err=%v", ids, err)
		}
	})
}
