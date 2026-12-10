package service

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/repository"
	chatgpt "github.com/basketikun/chatgpt2api/internal/upstream"
	fhttp "github.com/bogdanfinn/fhttp"
	tls_client "github.com/bogdanfinn/tls-client"
)

func TestNewImageErrorPrepareRejection(t *testing.T) {
	err := &chatgpt.UpstreamHTTPError{Context: "/backend-api/f/conversation/prepare", StatusCode: http.StatusUnprocessableEntity, Body: `{"detail":"Invalid conversation body"}`}
	imageErr := newImageError(err)
	if imageErr.Status != http.StatusUnprocessableEntity || imageErr.Type != "invalid_request_error" || imageErr.Code != "upstream_prepare_rejected" {
		t.Fatalf("status=%d type=%q code=%q", imageErr.Status, imageErr.Type, imageErr.Code)
	}
	if imageRetryable(imageErr) {
		t.Fatal("prepare rejection must not switch accounts")
	}
}

func TestNewImageErrorKeepsOtherUpstreamErrors(t *testing.T) {
	err := &chatgpt.UpstreamHTTPError{Context: "/backend-api/f/conversation", StatusCode: http.StatusUnprocessableEntity, Body: "unexpected"}
	imageErr := newImageError(err)
	if imageErr.Status != http.StatusBadGateway || imageErr.Code != "upstream_error" {
		t.Fatalf("status=%d code=%q", imageErr.Status, imageErr.Code)
	}
	if !imageRetryable(imageErr) {
		t.Fatal("generic upstream failure should stay retryable")
	}
}

func TestNewImageErrorRecognizesChineseGuardrailsAndStructuredErrors(t *testing.T) {
	policyCases := []error{
		&chatgpt.ImageGenerationError{
			Message:         "非常抱歉，生成的图片可能违反了关于裸露、色情或情色内容的防护限制。如果你认为此判断有误，请重试或修改提示语。",
			PolicyViolation: true,
		},
		errors.New("非常抱歉，生成的图片可能违反了关于裸露、色情或情色内容的防护限制。如果你认为此判断有误，请重试或修改提示语。"),
		errors.New("抱歉，我无法生成该图片，这违反了我们的内容政策。"),
		errors.New("This image generation request was blocked by our safety system."),
	}
	for _, tc := range policyCases {
		imageErr := newImageError(tc)
		if imageErr.Status != http.StatusBadRequest || imageErr.Type != "invalid_request_error" || imageErr.Code != "content_policy_violation" {
			t.Fatalf("err=%q -> status=%d type=%q code=%q", tc.Error(), imageErr.Status, imageErr.Type, imageErr.Code)
		}
		if imageRetryable(imageErr) {
			t.Fatalf("policy violation must not switch accounts: %q", tc.Error())
		}
	}

	nonPolicyTechnicalFailures := []error{
		&chatgpt.ImageGenerationError{
			Message:         "Codex 图片生成失败: Image backend crashed",
			PolicyViolation: false,
		},
		errors.New("Unable to generate image due to an internal error, please try again later."),
		errors.New("抱歉，由于服务繁忙暂时无法生成该图片，请稍后重试。"),
	}
	for _, tc := range nonPolicyTechnicalFailures {
		mapped := newImageError(tc)
		if mapped.Status != http.StatusBadGateway || mapped.Code != "upstream_error" || !imageRetryable(mapped) {
			t.Fatalf("technical failure %q misclassified: status=%d code=%q retryable=%v", tc.Error(), mapped.Status, mapped.Code, imageRetryable(mapped))
		}
	}
	var unwrapped *chatgpt.ImageGenerationError
	if !errors.As(newImageError(nonPolicyTechnicalFailures[0]), &unwrapped) {
		t.Fatal("ImageError must unwrap underlying error via errors.As")
	}
}

type mockImageTLSClient struct {
	tls_client.HttpClient
	do func(*fhttp.Request) (*fhttp.Response, error)
}

func (m mockImageTLSClient) Do(req *fhttp.Request) (*fhttp.Response, error) {
	return m.do(req)
}

func TestImagesConcurrentShardsCancelImmediatelyOnPolicyViolation(t *testing.T) {
	repo, err := repository.Open("sqlite:///" + filepath.Join(t.TempDir(), "test.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()

	email := "codex@example.com"
	claims, _ := json.Marshal(map[string]any{
		"client_id":                   codexClientID,
		"https://api.openai.com/auth": map[string]any{"chatgpt_plan_type": "plus"},
		"https://api.openai.com/profile": map[string]any{
			"email": email,
		},
	})
	token := "header." + base64.RawURLEncoding.EncodeToString(claims) + ".sig"
	if _, _, err := repo.SaveAccounts(context.Background(), []repository.Account{{
		AccessToken: token,
		Email:       &email,
		Type:        "plus",
		IsCodex:     true,
		Status:      "正常",
		Quota:       5,
		Remaining:   5,
		CreatedAt:   time.Now().UTC().Format(time.RFC3339),
	}}); err != nil {
		t.Fatal(err)
	}

	cfg := &config.Config{
		ImageModelName: "gpt-image-2.6",
		DefaultModel:   "auto",
		Image: config.ImageSettings{
			AccountConcurrency: 2,
			AccountRetries:     3,
			CodexModel:         "gpt-5",
			CodexImageModel:    "gpt-image-1.5",
			PollTimeoutSeconds: 300,
		},
	}
	proxy := NewProxyService(cfg)
	var codexCalls atomic.Int32
	mockClient := mockImageTLSClient{do: func(req *fhttp.Request) (*fhttp.Response, error) {
		if strings.HasSuffix(req.URL.Path, "/backend-api/conversation/init") {
			body := `{"limits_progress":[{"feature_name":"image_gen","remaining":5,"reset_after":"2026-12-10T00:00:00Z"}]}`
			return &fhttp.Response{
				StatusCode: 200,
				Body:       io.NopCloser(strings.NewReader(body)),
				Header:     fhttp.Header{"Content-Type": []string{"application/json"}},
			}, nil
		}
		callNum := codexCalls.Add(1)
		if callNum == 1 {
			stream := `data: {"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"非常抱歉，生成的图片可能违反了关于裸露、色情或情色内容的防护限制。如果你认为此判断有误，请重试或修改提示语。"}]}]}}` + "\n"
			return &fhttp.Response{
				StatusCode: 200,
				Body:       io.NopCloser(strings.NewReader(stream)),
				Header:     fhttp.Header{"Content-Type": []string{"text/event-stream"}},
			}, nil
		}
		// 第二个并发分片模拟慢响应，验证第一个分片触发防护限制后会立即通过 cancel() 中断它。
		select {
		case <-req.Context().Done():
			return nil, errors.New("Post \"https://chatgpt.com/backend-api/codex/responses\": context canceled")
		case <-time.After(15 * time.Second):
			return nil, errors.New("unexpected timeout waiting for cancellation")
		}
	}}
	proxy.tlsClient["|300"] = mockClient
	proxy.tlsClient["|1200"] = mockClient

	accounts := NewAccountService(repo, proxy)
	logs := NewLogService(repo)
	images := NewImageService(repo, cfg)
	ai := NewAIService(accounts, nil, images, logs, proxy, cfg)
	callLog := logs.NewCallLog(Identity{ID: "admin", Routes: []string{"codex", "web"}}, "/v1/images/generations", "gpt-image-2.6", "文生图", "test prompt", time.Now())

	start := time.Now()
	_, err = ai.Images(context.Background(), ImageRequest{
		Prompt: "test prompt",
		Model:  "gpt-image-2.6",
		Count:  2,
	}, callLog)
	elapsed := time.Since(start)
	if elapsed > 2*time.Second {
		t.Fatalf("concurrent Images did not cancel sibling shard immediately, took %v", elapsed)
	}
	var imageErr *ImageError
	if !errors.As(err, &imageErr) {
		t.Fatalf("expected *ImageError, got %T %v", err, err)
	}
	if imageErr.Status != http.StatusBadRequest || imageErr.Code != "content_policy_violation" {
		t.Fatalf("expected 400 content_policy_violation (root cause preserved over context canceled), got status=%d code=%q msg=%q", imageErr.Status, imageErr.Code, imageErr.Error())
	}
	if codexCalls.Load() > 2 {
		t.Fatalf("policy violation must not retry accounts, codexCalls=%d", codexCalls.Load())
	}

	// 验证 callLog == nil 时调用 Images 不会触发空指针 panic。
	if _, err := ai.Images(context.Background(), ImageRequest{Prompt: "nil callLog check", Model: "gpt-image-2.6", Count: 1}, nil); err == nil {
		t.Fatal("expected policy violation error when callLog is nil")
	}
}
