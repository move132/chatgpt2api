package service

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"image"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/repository"
	fhttp "github.com/bogdanfinn/fhttp"
)

func TestImageResultsAcrossAccounts(t *testing.T) {
	repo, err := repository.Open("sqlite:///" + filepath.Join(t.TempDir(), "test.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	emails := []string{"first@example.test", "second@example.test"}
	for _, email := range emails {
		claims, _ := json.Marshal(map[string]any{"client_id": codexClientID, "https://api.openai.com/profile": map[string]any{"email": email}})
		token := "test." + base64.RawURLEncoding.EncodeToString(claims) + ".test"
		if _, _, err := repo.SaveAccounts(t.Context(), []repository.Account{{AccessToken: token, Email: &email, Type: "plus", IsCodex: true, Status: "正常", Quota: 40, Remaining: 40}}); err != nil {
			t.Fatal(err)
		}
	}
	var data bytes.Buffer
	if err := png.Encode(&data, image.NewRGBA(image.Rect(0, 0, 64, 96))); err != nil {
		t.Fatal(err)
	}
	encoded := base64.StdEncoding.EncodeToString(data.Bytes())
	cfg := &config.Config{ImageModelName: "mock", Image: config.ImageSettings{AccountConcurrency: 3}}
	proxy := NewProxyService(cfg)
	var calls atomic.Int32
	ready := make(chan struct{})
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	mock := mockImageTLSClient{do: func(req *fhttp.Request) (*fhttp.Response, error) {
		body := `{"limits_progress":[{"feature_name":"image_gen","remaining":40}]}`
		if strings.HasSuffix(req.URL.Path, "codex/responses") {
			// 两个账号各处理三张，全部开始后再返回图片。
			if calls.Add(1) == 6 {
				for _, email := range emails {
					account, err := repo.AccountByEmail(ctx, email)
					if err != nil || account.ImageInflight != 3 {
						t.Errorf("reserved=%d err=%v", account.ImageInflight, err)
					}
				}
				close(ready)
			}
			select {
			case <-ready:
			case <-req.Context().Done():
				return nil, req.Context().Err()
			}
			body = `data: {"type":"response.output_item.done","item":{"type":"image_generation_call","result":"` + encoded + `"}}` + "\n"
		}
		return &fhttp.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(body)), Header: fhttp.Header{}}, nil
	}}
	proxy.tlsClient["|300"], proxy.tlsClient["|1200"] = mock, mock
	images := NewImageService(repo, cfg)
	images.root = t.TempDir()
	ai := NewAIService(NewAccountService(repo, proxy), nil, images, NewLogService(repo), proxy, cfg)
	var group sync.WaitGroup
	for _, format := range []string{"url", "b64_json"} {
		group.Go(func() {
			req := ImageRequest{Prompt: "test", Count: 3, ResponseFormat: format}
			results, err := ai.Images(ctx, req, nil)
			if err != nil || len(results) != req.Count {
				t.Errorf("format=%s err=%v n=%d", format, err, len(results))
				return
			}
			expect := ""
			if format == "b64_json" {
				expect = encoded
			}
			for _, result := range results {
				if result.width != 64 || result.height != 96 || result.URL == "" || result.B64 != expect {
					t.Errorf("wrong encoding or dimensions for %s", format)
				}
			}
			if got := ImageUsage(req, results)["output_tokens"]; got != req.Count*countGeneratedImageTokens(64, 96, "") {
				t.Errorf("usage=%v", got)
			}
		})
	}
	group.Wait()
	if calls.Load() != 6 {
		t.Fatalf("generated %d images", calls.Load())
	}
	for _, email := range emails {
		account, err := repo.AccountByEmail(ctx, email)
		if err != nil || account.ImageInflight != 0 {
			t.Fatalf("reserved=%d after completion, err=%v", account.ImageInflight, err)
		}
	}
}

func TestCancelledImageRequestFinishesLog(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	call := &CallLog{started: time.Now(), detail: map[string]any{}}
	ai := NewAIService(nil, nil, nil, nil, nil, &config.Config{})
	_, err := ai.Images(ctx, ImageRequest{Count: 1}, call)
	if !errors.Is(err, context.Canceled) || call.detail["status"] != "failed" || call.detail["ended_at"] == nil {
		t.Fatalf("cancelled request err=%v detail=%v", err, call.detail)
	}
}

func TestReviewFailurePreservesPolicyAndRedactsKey(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		io.WriteString(w, `{"error":{"message":"messages[0].content must be a string (review-secret)"}}`)
	}))
	defer server.Close()
	for _, open := range []bool{true, false} {
		cfg := &config.Config{AIReview: config.AIReviewSettings{Enabled: true, Scope: "image", ReviewImages: true, BaseURL: server.URL, Model: "test", APIKey: "review-secret", FailOpen: open}}
		ai := NewAIService(nil, nil, nil, nil, nil, cfg)
		call := &CallLog{started: time.Now(), detail: map[string]any{}}
		err := ai.ReviewImageRequest(t.Context(), ImageRequest{Prompt: "test", Images: [][]byte{[]byte("test")}}, call)
		if (err == nil) != open {
			t.Fatalf("fail_open=%v err=%v", open, err)
		}
		payload, _ := json.Marshal(call.events)
		if bytes.Contains(payload, []byte("review-secret")) || !bytes.Contains(payload, []byte("HTTP 400")) || !bytes.Contains(payload, []byte("content must be a string")) {
			t.Fatalf("bad review error: %s", payload)
		}
	}
}
