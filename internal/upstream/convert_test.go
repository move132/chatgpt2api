package upstream

import (
	"context"
	"errors"
	"io"
	"net/url"
	"strings"
	"testing"
)

func TestReadConversationSSEIgnoresCompletedAssistantHistory(t *testing.T) {
	stream := strings.Join([]string{
		`data: {"v":{"message":{"id":"old","author":{"role":"assistant"},"status":"finished_successfully","end_turn":true,"content":{"parts":["old answer"]}}}}` + "\n\n",
		`data: {"v":{"message":{"id":"new","author":{"role":"assistant"},"status":"in_progress","content":{"parts":[""]}}}}` + "\n\n",
		`data: {"p":"/message/content/parts/0","o":"append","v":"new answer"}` + "\n\n",
		"data: [DONE]\n\n",
	}, "")
	var output strings.Builder
	if _, err := readConversationSSE(strings.NewReader(stream), func(value string) error { output.WriteString(value); return nil }); err != nil {
		t.Fatal(err)
	}
	if output.String() != "new answer" {
		t.Fatalf("got %q", output.String())
	}
}

type panicAfterReader struct {
	reader io.Reader
}

func (p *panicAfterReader) Read(buf []byte) (int, error) {
	n, err := p.reader.Read(buf)
	if err == io.EOF {
		panic("reader continued past terminal error event")
	}
	return n, err
}

func TestReadConversationSSEImageStreamAbortsImmediatelyOnTopLevelError(t *testing.T) {
	stream := strings.Join([]string{
		`data: {"type":"resume_conversation_token","conversation_id":"conv_top_err"}`,
		`data: {"error":{"message":"Upstream image worker crashed","code":"server_error"}}`,
		"",
	}, "\n")
	convID, err := readConversationSSEWithTextRequirement(&panicAfterReader{reader: strings.NewReader(stream)}, nil, false)
	if err == nil {
		t.Fatal("expected immediate error, got nil")
	}
	if convID != "conv_top_err" {
		t.Fatalf("convID = %q, want conv_top_err", convID)
	}
	var genErr *ImageGenerationError
	if !errors.As(err, &genErr) || genErr.PolicyViolation {
		t.Fatalf("unexpected error: %T %+v", err, err)
	}
}

func TestReadConversationSSEModerationAndSingleCompletedRefusal(t *testing.T) {
	refusal := "非常抱歉，生成的图片可能违反了关于裸露、色情或情色内容的防护限制。如果你认为此判断有误，请重试或修改提示语。"
	t.Run("moderation_blocked_event", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"type":"moderation","moderation_response":{"blocked":true},"conversation_id":"conv_mod"}`,
			`data: {"v":{"message":{"id":"m1","author":{"role":"assistant"},"status":"finished_successfully","end_turn":true,"content":{"parts":["` + refusal + `"]}}}}`,
			`data: [DONE]`,
			"",
		}, "\n")
		var deltaText strings.Builder
		convID, err := readConversationSSEWithTextRequirement(strings.NewReader(stream), func(v string) error {
			deltaText.WriteString(v)
			return nil
		}, false)
		if convID != "conv_mod" {
			t.Fatalf("convID = %q", convID)
		}
		var genErr *ImageGenerationError
		if !errors.As(err, &genErr) || !genErr.PolicyViolation {
			t.Fatalf("expected policy violation ImageGenerationError, got %v", err)
		}
		if !strings.Contains(genErr.Error(), "防护限制") {
			t.Fatalf("expected refusal message preserved, got %q", genErr.Error())
		}
	})

	t.Run("single_completed_refusal_without_in_progress", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"type":"input_message","conversation_id":"conv_refusal","input_message":{"author":{"role":"user"},"content":{"parts":["draw something"]}}}`,
			`data: {"v":{"message":{"id":"m2","author":{"role":"assistant"},"status":"finished_successfully","end_turn":true,"content":{"parts":["` + refusal + `"]}}}}`,
			`data: [DONE]`,
			"",
		}, "\n")
		var deltaText strings.Builder
		convID, msgID, err := readConversationSSEWithMessage(strings.NewReader(stream), func(v string) error {
			deltaText.WriteString(v)
			return nil
		}, false)
		if err != nil {
			t.Fatalf("unexpected stream err: %v", err)
		}
		if convID != "conv_refusal" || msgID != "m2" {
			t.Fatalf("convID=%q msgID=%q", convID, msgID)
		}
		if deltaText.String() != refusal {
			t.Fatalf("deltaText = %q, want %q", deltaText.String(), refusal)
		}
	})

	t.Run("tool_commentary_policy_notice_forwarded", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"v":{"conversation_id":"conv_tool_refusal","message":{"id":"t1","author":{"role":"tool","name":"t2uay3k.sj1i4kz"},"channel":"commentary","status":"finished_successfully","content":{"content_type":"text","parts":["` + refusal + `"]}}}}`,
			`data: [DONE]`,
			"",
		}, "\n")
		var deltaText strings.Builder
		_, err := readConversationSSEWithTextRequirement(strings.NewReader(stream), func(v string) error {
			deltaText.WriteString(v)
			return nil
		}, false)
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if deltaText.String() != refusal {
			t.Fatalf("deltaText = %q, want %q", deltaText.String(), refusal)
		}
	})

	t.Run("commentary_streamed_via_delta_patch_forwarded", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"v":{"conversation_id":"conv_patch_refusal","message":{"id":"c1","author":{"role":"assistant"},"channel":"commentary","status":"in_progress","content":{"content_type":"text","parts":[""]}}}}`,
			`data: {"p":"/message/content/parts/0","o":"append","v":"非常抱歉，生成的图片可能违反了"}`,
			`data: {"p":"/message/content/parts/0","o":"append","v":"关于裸露、色情或情色内容的防护限制。"}`,
			`data: [DONE]`,
			"",
		}, "\n")
		var deltaText strings.Builder
		_, err := readConversationSSEWithTextRequirement(strings.NewReader(stream), func(v string) error {
			deltaText.WriteString(v)
			return nil
		}, false)
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if !IsContentPolicyMessage(deltaText.String()) {
			t.Fatalf("expected policy text forwarded from delta patch, got %q", deltaText.String())
		}
	})
}

func TestIsTransientUpstreamErrorExcludesContextCanceled(t *testing.T) {
	wrapped := &url.Error{Op: "Get", URL: "https://chatgpt.com/backend-api/conversations/1", Err: context.Canceled}
	if isTransientUpstreamError(wrapped) {
		t.Fatal("url.Error wrapping context.Canceled must not be treated as transient")
	}
}

func TestReadConversationSSEStructuredMessageErrorAndToolJSONFilter(t *testing.T) {
	t.Run("is_error_with_policy_text_aborts_immediately", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"v":{"conversation_id":"conv_is_err","message":{"id":"e1","author":{"role":"assistant"},"metadata":{"is_error":true},"content":{"content_type":"text","parts":["非常抱歉，生成的图片可能违反了关于裸露、色情或情色内容的防护限制。"]}}}}`,
			"",
		}, "\n")
		_, err := readConversationSSEWithTextRequirement(&panicAfterReader{reader: strings.NewReader(stream)}, nil, false)
		var genErr *ImageGenerationError
		if !errors.As(err, &genErr) || !genErr.PolicyViolation {
			t.Fatalf("expected policy violation error, got %v", err)
		}
	})

	t.Run("is_error_with_tool_params_json_is_ignored", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"v":{"conversation_id":"conv_async_json","message":{"id":"p1","author":{"role":"assistant"},"metadata":{"is_error":true},"content":{"content_type":"text","parts":["{\"size\":\"1792x1024\",\"n\":1,\"prompt\":\"画一座违反重力的浮空城堡\"}"]}}}}`,
			`data: [DONE]`,
			"",
		}, "\n")
		convID, err := readConversationSSEWithTextRequirement(strings.NewReader(stream), nil, false)
		if err != nil {
			t.Fatalf("tool params JSON must not abort stream: %v", err)
		}
		if convID != "conv_async_json" {
			t.Fatalf("convID = %q", convID)
		}
	})

	t.Run("history_before_user_turn_not_replayed_when_turn_empty", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"v":{"message":{"id":"old","author":{"role":"assistant"},"status":"finished_successfully","end_turn":true,"content":{"parts":["old answer"]}}}}`,
			`data: {"type":"input_message","conversation_id":"conv_multi","input_message":{"author":{"role":"user"},"content":{"parts":["next turn"]}}}`,
			`data: [DONE]`,
			"",
		}, "\n")
		var output strings.Builder
		_, err := readConversationSSE(strings.NewReader(stream), func(v string) error {
			output.WriteString(v)
			return nil
		})
		if err == nil {
			t.Fatal("expected missing assistant text error on empty follow-up turn")
		}
		if output.Len() != 0 {
			t.Fatalf("unexpected replayed history %q", output.String())
		}
	})

	t.Run("history_without_input_message_not_replayed_on_require_text", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"v":{"message":{"id":"old","author":{"role":"assistant"},"status":"finished_successfully","end_turn":true,"content":{"parts":["old answer"]}}}}`,
			`data: [DONE]`,
			"",
		}, "\n")
		var output strings.Builder
		_, err := readConversationSSE(strings.NewReader(stream), func(v string) error {
			output.WriteString(v)
			return nil
		})
		if err == nil || output.Len() != 0 {
			t.Fatalf("expected error without replaying history, got err=%v output=%q", err, output.String())
		}
	})

	t.Run("extracts_stream_image_ids_and_tool_invoked", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"v":{"conversation_id":"conv_img","message":{"id":"t1","author":{"role":"tool","name":"t2uay3k.sj1i4kz"},"content":{"content_type":"multimodal_text","parts":[{"content_type":"image_asset_pointer","asset_pointer":"sediment://file_000000001234567890abcdef12345678","metadata":{"generation":{"gen_id":"g1"}}}]}}}}`,
			`data: [DONE]`,
			"",
		}, "\n")
		state, err := readConversationSSEState(strings.NewReader(stream), nil, false)
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if !state.ToolInvoked || len(state.ImageIDs) != 1 || state.ImageIDs[0] != "file_000000001234567890abcdef12345678" {
			t.Fatalf("unexpected stream state: %+v", state)
		}
	})
}
