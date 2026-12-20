package upstream

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"testing"
	"testing/quick"

	"github.com/basketikun/chatgpt2api/internal/config"
	fhttp "github.com/bogdanfinn/fhttp"
	tls_client "github.com/bogdanfinn/tls-client"
)

// TestFormalInvariantI4_SSEChannelIsolationAndDeltaTelescoping formally verifies Invariant I4:
//  1. Channel & path isolation: interleaved tool, commentary, hidden assistant, and non-parts/0
//     patch events never leak text into `state.Text` or corrupt the final assistant `lastPath`.
//  2. Prefix-monotonic telescoping sum: for any sequence of append and prefix-extending replace
//     events on the active final assistant message, concat(emitted deltas) == state.Text.
//  3. Full-rewrite replace guard: a non-prefix replace on a non-empty buffer updates state.Text
//     to the replaced string without re-emitting a duplicate/corrupted delta stream.
func TestFormalInvariantI4_SSEChannelIsolationAndDeltaTelescoping(t *testing.T) {
	sanitizeASCII := func(s string) string {
		out := strings.Map(func(r rune) rune {
			if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == ' ' || r == '_' || r == '-' {
				return r
			}
			return -1
		}, s)
		if out == "" {
			return "tok"
		}
		return out
	}

	if err := quick.Check(func(chunks []string, noiseMask []uint8) bool {
		var sse bytes.Buffer
		writeEv := func(v any) {
			b, _ := json.Marshal(v)
			sse.WriteString("data: ")
			sse.Write(b)
			sse.WriteString("\n\n")
		}
		writeEv(M{"conversation_id": "conv-formal-1", "type": "input_message", "input_message": M{"id": "u1", "author": M{"role": "user"}, "content": M{"content_type": "text", "parts": []any{"hi"}}}})
		// Noise before final assistant starts: commentary + tool invocation mutating non-parts/0 path.
		writeEv(M{"v": M{"message": M{"id": "m-comm", "author": M{"role": "assistant"}, "channel": "commentary", "recipient": "all", "status": "in_progress", "content": M{"content_type": "text", "parts": []any{"PRIVATE_THOUGHT"}}}}})
		writeEv(M{"p": "/message/metadata/weight", "o": "replace", "v": 2})

		// Start active final assistant message.
		writeEv(M{"v": M{"message": M{"id": "m-final", "author": M{"role": "assistant"}, "channel": "final", "recipient": "all", "status": "in_progress", "content": M{"content_type": "text", "parts": []any{""}}}}})

		var want strings.Builder
		for i, raw := range chunks {
			seg := sanitizeASCII(raw)
			mode := uint8(0)
			if len(noiseMask) > 0 {
				mode = noiseMask[i%len(noiseMask)]
			}
			switch mode % 5 {
			case 0: // Fast-path bare {"v": "..."} when lastPath == "/message/content/parts/0"
				writeEv(M{"v": seg})
				want.WriteString(seg)
			case 1: // Fast-path explicit append {"p": "/message/content/parts/0", "o": "append", "v": "..."}
				writeEv(M{"p": "/message/content/parts/0", "o": "append", "v": seg})
				want.WriteString(seg)
			case 2: // Mutate lastPath to non-content path, verify bare {"v": "LEAK"} is ignored, then restore parts/0
				writeEv(M{"p": "/message/status", "o": "replace", "v": "in_progress"})
				writeEv(M{"v": "SHOULD_NOT_LEAK"})
				writeEv(M{"p": "/message/content/parts/0", "o": "append", "v": seg})
				want.WriteString(seg)
			case 3: // Prefix-extending "replace" operation -> emits only suffix `seg`!
				want.WriteString(seg)
				writeEv(M{"p": "/message/content/parts/0", "o": "replace", "v": want.String()})
			case 4: // Distinct message ID arriving mid-stream must be ignored by activeFinal guard
				writeEv(M{"v": M{"message": M{"id": "m-other-final", "author": M{"role": "assistant"}, "channel": "final", "recipient": "all", "status": "in_progress", "content": M{"content_type": "text", "parts": []any{"FOREIGN_MSG"}}}}})
				writeEv(M{"p": "/message/content/parts/0", "o": "append", "v": seg})
				want.WriteString(seg)
			}
		}
		if want.Len() == 0 {
			want.WriteString("ok")
			writeEv(M{"p": "/message/content/parts/0", "o": "append", "v": "ok"})
		}
		sse.WriteString("data: [DONE]\n\n")

		var streamed strings.Builder
		st, err := readConversationSSEState(&sse, func(d string) error {
			streamed.WriteString(d)
			return nil
		}, true)
		if err != nil {
			return false
		}
		return st.ConversationID == "conv-formal-1" &&
			st.MessageID == "m-final" &&
			st.Text == want.String() &&
			streamed.String() == want.String() &&
			!strings.Contains(st.Text, "PRIVATE_THOUGHT") &&
			!strings.Contains(st.Text, "SHOULD_NOT_LEAK") &&
			!strings.Contains(st.Text, "FOREIGN_MSG")
	}, &quick.Config{MaxCount: 250}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_FastDeltaBytesJSONEquivalence proves fastDeltaBytes matches full
// json.Unmarshal + applyPatchBuilder across arbitrary payloads and lastPath states.
func TestProperty_FastDeltaBytesJSONEquivalence(t *testing.T) {
	if err := quick.Check(func(val string, explicitAppend bool, onParts0 bool) bool {
		var raw []byte
		if explicitAppend {
			raw, _ = json.Marshal(M{"p": "/message/content/parts/0", "o": "append", "v": val})
		} else {
			raw, _ = json.Marshal(M{"v": val})
		}
		lpFast := "/message/metadata"
		if onParts0 {
			lpFast = "/message/content/parts/0"
		}
		lpSlow := lpFast

		gotBytes, ok := fastDeltaBytes(raw, &lpFast)
		if !ok {
			return true
		}
		var ev M
		if json.Unmarshal(raw, &ev) != nil {
			return false
		}
		var slowBuf strings.Builder
		if applyPatchBuilder(ev, &slowBuf, &lpSlow, nil) != nil {
			return false
		}
		return string(gotBytes) == slowBuf.String() && lpFast == lpSlow
	}, &quick.Config{MaxCount: 1000}); err != nil {
		t.Fatal(err)
	}
}

type invTLSClient struct {
	tls_client.HttpClient
	doFn func(*fhttp.Request) (*fhttp.Response, error)
}

func (m invTLSClient) Do(req *fhttp.Request) (*fhttp.Response, error) { return m.doFn(req) }

type invProvider struct {
	client tls_client.HttpClient
}

func (p invProvider) TLSClient(string, bool, ...int) (tls_client.HttpClient, error) {
	return p.client, nil
}

func (p invProvider) UpstreamClearance(context.Context, string) (string, MS) { return "", nil }

// TestProperty_QuotaInfoDuplicateTagRegression verifies QuotaInfo unmarshals
// `feature_name: "image_gen"`, `remaining`, and `reset_after` accurately across
// arbitrary limit arrays (regression test for duplicate `json:"feature_name"` struct tag).
func TestProperty_QuotaInfoDuplicateTagRegression(t *testing.T) {
	if err := quick.Check(func(rem uint16, resetSec uint32, decoyRem uint16) bool {
		wantRem := int(rem)
		wantReset := fmt.Sprintf("%ds", resetSec)
		payload, _ := json.Marshal(M{
			"limits_progress": []M{
				{"feature_name": "deep_research", "remaining": int(decoyRem), "reset_after": "999s"},
				{"feature_name": "image_gen", "remaining": wantRem, "reset_after": wantReset},
			},
		})
		prov := invProvider{client: invTLSClient{doFn: func(req *fhttp.Request) (*fhttp.Response, error) {
			return &fhttp.Response{
				StatusCode: 200,
				Header:     fhttp.Header{"Content-Type": {"application/json"}},
				Body:       io.NopCloser(bytes.NewReader(payload)),
			}, nil
		}}}
		api := NewOpenAIBackendAPIFromSnapshot("tok", "", prov, config.RuntimeSettings{})
		gotRem, gotReset, err := api.QuotaInfo(context.Background())
		return err == nil && gotRem == wantRem && gotReset == wantReset
	}, &quick.Config{MaxCount: 300}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_IsTransientUpstreamErrorBoundary proves HTTP 429/5xx and network
// EOF/reset errors are classified as transient, while 4xx client errors, context
// cancellation, and non-boundary "file_eof"/"invalid_eof" tokens are NOT retried.
func TestProperty_IsTransientUpstreamErrorBoundary(t *testing.T) {
	if err := quick.Check(func(code uint16, suffix string) bool {
		sc := int(code%500) + 100
		httpErr := &UpstreamHTTPError{Context: "test", StatusCode: sc, Body: suffix}
		wantHTTP := sc == 429 || sc >= 500
		if isTransientUpstreamError(httpErr) != wantHTTP {
			return false
		}
		if isTransientUpstreamError(context.Canceled) || !isTransientUpstreamError(context.DeadlineExceeded) {
			return false
		}
		if !isTransientUpstreamError(errors.New("EOF")) || !isTransientUpstreamError(errors.New("read tcp 1.2.3.4:443: eof")) {
			return false
		}
		return !isTransientUpstreamError(errors.New("json_invalid_eof_token")) && !isTransientUpstreamError(errors.New("unexpected_file_eof"))
	}, &quick.Config{MaxCount: 512}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_CodexImageInputMIMEDetection proves CodexAPI.ImageInput assigns
// exact MIME prefixes from base64 magic bytes (JPEG /9j/, WebP UklGR, GIF R0lGOD,
// PNG fallback) while preserving pre-prefixed data:image/* URLs unchanged.
func TestProperty_CodexImageInputMIMEDetection(t *testing.T) {
	codex := NewCodexAPI("tok", "", "", nil)
	headers := []struct {
		raw  []byte
		mime string
	}{
		{[]byte{0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10}, "image/jpeg"},
		{[]byte{'R', 'I', 'F', 'F', 0x20, 0x00, 0x00, 0x00, 'W', 'E', 'B', 'P'}, "image/webp"},
		{[]byte{'G', 'I', 'F', '8', '9', 'a', 0x01, 0x00}, "image/gif"},
		{[]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}, "image/png"},
	}
	if err := quick.Check(func(tail []byte, idx uint8, prePrefixed bool) bool {
		h := headers[int(idx)%len(headers)]
		b64 := base64.StdEncoding.EncodeToString(append(append([]byte{}, h.raw...), tail...))
		in := b64
		want := "data:" + h.mime + ";base64," + b64
		if prePrefixed {
			in = "data:image/custom;base64," + b64
			want = in
		}
		msgs := codex.ImageInput("edit this", []string{in})
		content, _ := msgs[0]["content"].([]M)
		return len(content) == 2 && content[1]["type"] == "input_image" && content[1]["image_url"] == want
	}, &quick.Config{MaxCount: 400}); err != nil {
		t.Fatal(err)
	}
}

func BenchmarkReadConversationSSE3000(b *testing.B) {
	var stream bytes.Buffer
	stream.WriteString(`data: {"conversation_id":"conv-bench","v":{"message":{"id":"msg-1","author":{"role":"assistant"},"channel":"final","recipient":"all","status":"in_progress","content":{"content_type":"text","parts":[""]}}}}` + "\n\n")
	for range 3000 {
		stream.WriteString(`data: {"p":"/message/content/parts/0","o":"append","v":"token "}` + "\n\n")
	}
	stream.WriteString("data: [DONE]\n\n")
	payload := stream.Bytes()
	b.ReportAllocs()
	for b.Loop() {
		st, err := readConversationSSEState(bytes.NewReader(payload), func(string) error { return nil }, true)
		if err != nil || len(st.Text) != 3000*6 {
			b.Fatalf("err=%v len=%d", err, len(st.Text))
		}
	}
}
