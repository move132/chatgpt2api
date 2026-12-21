package handler

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/repository"
	"github.com/basketikun/chatgpt2api/internal/service"
	"github.com/gin-gonic/gin"
)

func TestParseImageRequestJSON(t *testing.T) {
	png := "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte("png"))
	jpeg := base64.StdEncoding.EncodeToString([]byte("jpeg"))
	body := map[string]any{"prompt": "merge", "images": []any{png, map[string]any{"b64_json": jpeg}, map[string]any{"image_url": map[string]any{"url": png}}}}
	request, err := parseJSONImageRequest(t, "/v1/images/edits", body)
	if err != nil {
		t.Fatal(err)
	}
	if request.Model != "" {
		t.Fatalf("got model %q", request.Model)
	}
	if len(request.Images) != 3 || string(request.Images[0]) != "png" || string(request.Images[1]) != "jpeg" || string(request.Images[2]) != "png" {
		t.Fatalf("got images %#v", request.Images)
	}
}

func TestParseImageRequestKeepsModel(t *testing.T) {
	request, err := parseJSONImageRequest(t, "/v1/images/edits", map[string]any{"model": "gpt-image-2.6", "prompt": "edit", "image": base64.StdEncoding.EncodeToString([]byte("image"))})
	if err != nil {
		t.Fatal(err)
	}
	if request.Model != "gpt-image-2.6" {
		t.Fatalf("got model %q", request.Model)
	}
}

func TestParseImageRequestMultipart(t *testing.T) {
	body := bytes.NewBuffer(nil)
	writer := multipart.NewWriter(body)
	if err := writer.WriteField("prompt", "merge"); err != nil {
		t.Fatal(err)
	}
	for _, file := range []struct{ field, name, data string }{{"image", "one.png", "one"}, {"image", "two.jpg", "two"}, {"image[]", "three.webp", "three"}} {
		part, err := writer.CreateFormFile(file.field, file.name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write([]byte(file.data)); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	context := testContext(httptest.NewRequest(http.MethodPost, "/v1/images/edits", body))
	context.Request.Header.Set("Content-Type", writer.FormDataContentType())
	request, err := parseImageRequest(context)
	if err != nil {
		t.Fatal(err)
	}
	if len(request.Images) != 3 || string(request.Images[0]) != "one" || string(request.Images[1]) != "two" || string(request.Images[2]) != "three" {
		t.Fatalf("got images %#v", request.Images)
	}
}

func TestParseImageRequestValidation(t *testing.T) {
	image := base64.StdEncoding.EncodeToString([]byte("image"))
	for _, test := range []struct {
		name, path string
		body       map[string]any
	}{
		{"prompt", "/v1/images/generations", map[string]any{}},
		{"count", "/v1/images/generations", map[string]any{"prompt": "draw", "n": 5}},
		{"edit image", "/v1/images/edits", map[string]any{"prompt": "edit"}},
		{"invalid image", "/v1/images/edits", map[string]any{"prompt": "edit", "image": image + "!"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			if _, err := parseJSONImageRequest(t, test.path, test.body); err == nil {
				t.Fatal("expected error")
			}
		})
	}
}

func parseJSONImageRequest(t *testing.T, path string, body map[string]any) (request service.ImageRequest, err error) {
	t.Helper()
	data, err := json.Marshal(body)
	if err != nil {
		return request, err
	}
	context := testContext(httptest.NewRequest(http.MethodPost, path, bytes.NewReader(data)))
	context.Request.Header.Set("Content-Type", "application/json")
	return parseImageRequest(context)
}

func testContext(request *http.Request) *gin.Context {
	context, _ := gin.CreateTestContext(httptest.NewRecorder())
	context.Request = request
	return context
}

func TestImageRequestLoggingSummarizesJSONAndMultipart(t *testing.T) {
	gin.SetMode(gin.TestMode)
	var logBuf bytes.Buffer
	handlerLogMu.Lock()
	handlerLogOutput = &logBuf
	handlerLogMu.Unlock()
	defer func() {
		handlerLogMu.Lock()
		handlerLogOutput = nil
		handlerLogMu.Unlock()
	}()

	// 1. JSON 与 multipart 只解析一次，摘要不得泄漏凭据
	dataURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte("png-data"))
	rawB64 := base64.StdEncoding.EncodeToString([]byte("raw-b64"))
	jsonPayload, _ := json.Marshal(map[string]any{
		"prompt":  "edit image",
		"images":  []any{dataURL, map[string]any{"b64_json": rawB64}},
		"options": map[string]any{"api_key": "body-secret", "url": "https://name:url-secret@cdn.example/keep.png?sig=other-secret"},
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/images/edits?trace=1&trace=2&access%5Ftoken=query-secret", bytes.NewReader(jsonPayload))
	req.RemoteAddr = "10.0.0.8:54321"
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer raw-secret-token")

	req.Header.Add("Cookie", "cookie-secret")
	req.Header.Add("X-API-Key", "key-secret")
	req.Header.Add("Proxy-Authorization", "proxy-secret")
	parsedReq, err := parseImageRequest(testContext(req))
	if err != nil || len(parsedReq.Images) != 2 || req.Header.Get("Authorization") != "Bearer raw-secret-token" {
		t.Fatalf("parseImageRequest: %v, images=%d", err, len(parsedReq.Images))
	}
	if strings.Contains(logBuf.String(), "secret") {
		t.Fatal("request log contains a credential")
	}

	var logged map[string]any
	if err := json.Unmarshal(bytes.TrimSpace(logBuf.Bytes()), &logged); err != nil {
		t.Fatalf("invalid json log: %v\nraw: %s", err, logBuf.String())
	}
	if logged["event"] != "image_generation_incoming_request" || logged["path"] != "/v1/images/edits" {
		t.Fatalf("unexpected log metadata: %#v", logged)
	}
	headers, _ := logged["headers"].(map[string]any)
	if headers["Authorization"] != redacted || headers["Content-Type"] != "application/json" {
		t.Fatal("request headers not properly sanitized")
	}
	params, _ := logged["parameters"].(map[string]any)
	imgs, _ := params["images"].([]any)
	if len(imgs) != 2 {
		t.Fatalf("summarized images = %#v", imgs)
	}
	firstImg, _ := imgs[0].(map[string]any)
	if firstImg["type"] != "data_url" || firstImg["media_type"] != "data:image/png" {
		t.Fatalf("first image summary = %#v", firstImg)
	}
	secondObj, _ := imgs[1].(map[string]any)
	secondB64, _ := secondObj["b64_json"].(map[string]any)
	if secondB64["type"] != "inline_image_data" {
		t.Fatalf("second image summary = %#v", secondObj)
	}
	if params["options"].(map[string]any)["url"] != "https://cdn.example/keep.png" {
		t.Fatal("URL should retain the path without credentials or query")
	}

	// 2. Multipart 请求：记录表单字段与上传文件元信息，且不影响后续 parseImageRequest
	logBuf.Reset()
	var mpBody bytes.Buffer
	writer := multipart.NewWriter(&mpBody)
	_ = writer.WriteField("prompt", "multipart edit")
	_ = writer.WriteField("access_token", "multipart-secret")
	part, err := writer.CreateFormFile("image", "upload.png")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = part.Write([]byte("123456"))
	_ = writer.Close()

	mpReq := httptest.NewRequest(http.MethodPost, "/v1/images/edits", &mpBody)
	mpReq.Header.Set("Content-Type", writer.FormDataContentType())
	mpCtx := testContext(mpReq)
	mpParsed, err := parseImageRequest(mpCtx)
	if file, err := mpReq.MultipartForm.File["image"][0].Open(); err == nil {
		file.Close()
		t.Fatal("temporary upload retained after parsing")
	}
	if strings.Contains(logBuf.String(), "multipart-secret") {
		t.Fatal("multipart log contains a credential")
	}
	if err != nil || len(mpParsed.Images) != 1 || string(mpParsed.Images[0]) != "123456" {
		t.Fatalf("parseImageRequest after multipart log failed: %v, images=%d", err, len(mpParsed.Images))
	}
	var mpLogged map[string]any
	if err := json.Unmarshal(bytes.TrimSpace(logBuf.Bytes()), &mpLogged); err != nil {
		t.Fatal(err)
	}
	files, _ := mpLogged["files"].([]any)
	if len(files) != 1 || files[0].(map[string]any)["filename"] != "upload.png" {
		t.Fatalf("logged files = %#v", files)
	}
}

func TestChatCompletionsRejectsImageRequestsAndLogs(t *testing.T) {
	gin.SetMode(gin.TestMode)
	var logBuf bytes.Buffer
	handlerLogMu.Lock()
	handlerLogOutput = &logBuf
	handlerLogMu.Unlock()
	defer func() {
		handlerLogMu.Lock()
		handlerLogOutput = nil
		handlerLogMu.Unlock()
	}()

	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	_ = os.WriteFile(cfgPath, []byte("api-key: test\nimage_model_name: gpt-image-2.6\n"), 0600)
	t.Setenv("CHATGPT2API_AUTH_KEY", "")
	cfg, err := config.Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	aiSvc := service.NewAIService(nil, nil, nil, nil, nil, cfg)
	h := NewAIHandler(aiSvc, nil)

	for _, tc := range []struct {
		name string
		body map[string]any
	}{
		{"image_model", map[string]any{"model": "gpt-image-2.6", "messages": []any{map[string]any{"role": "user", "content": "draw"}}}},
		{"image_modality", map[string]any{"model": "auto", "modalities": []any{"text", "image"}, "messages": []any{map[string]any{"role": "user", "content": "draw"}}}},
		{"image_tool", map[string]any{"model": "auto", "tools": []any{map[string]any{"type": "image_generation"}}, "messages": []any{map[string]any{"role": "user", "content": "draw"}}}},
		{"image_tool_choice", map[string]any{"model": "auto", "tool_choice": map[string]any{"type": "image_generation"}, "messages": []any{map[string]any{"role": "user", "content": "draw"}}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logBuf.Reset()
			raw, _ := json.Marshal(tc.body)
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			c.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(raw))
			c.Request.Header.Set("Content-Type", "application/json")
			h.chat(c)
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, want 400; body = %s", rec.Code, rec.Body.String())
			}
			if !strings.Contains(rec.Body.String(), "image generation is not supported on /v1/chat/completions") {
				t.Fatalf("unexpected error body: %s", rec.Body.String())
			}
			if !strings.Contains(logBuf.String(), "image_generation_incoming_request") {
				t.Fatalf("expected incoming image request log, got: %s", logBuf.String())
			}
		})
	}
}

func TestResponsesAndMessagesRejectImageModel(t *testing.T) {
	gin.SetMode(gin.TestMode)
	var logBuf bytes.Buffer
	handlerLogMu.Lock()
	handlerLogOutput = &logBuf
	handlerLogMu.Unlock()
	defer func() {
		handlerLogMu.Lock()
		handlerLogOutput = nil
		handlerLogMu.Unlock()
	}()

	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	_ = os.WriteFile(cfgPath, []byte("api-key: test\nimage_model_name: gpt-image-2.6\n"), 0600)
	t.Setenv("CHATGPT2API_AUTH_KEY", "")
	cfg, err := config.Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	aiSvc := service.NewAIService(nil, nil, nil, nil, nil, cfg)
	h := NewAIHandler(aiSvc, nil)

	for _, tc := range []struct {
		name     string
		path     string
		handler  func(*gin.Context)
		body     map[string]any
		wantText string
	}{
		{
			name:     "responses_image_model",
			path:     "/v1/responses",
			handler:  h.responses,
			body:     map[string]any{"model": "gpt-image-2.6", "input": "draw"},
			wantText: "image model is not supported on /v1/responses; use /v1/images/generations or /v1/images/edits instead",
		},
		{
			name:     "responses_image_model_with_tool",
			path:     "/v1/responses",
			handler:  h.responses,
			body:     map[string]any{"model": "gpt-image-2.6", "input": "draw", "tools": []any{map[string]any{"type": "image_generation"}}},
			wantText: "image model is not supported on /v1/responses; use /v1/images/generations or /v1/images/edits instead",
		},
		{
			name:     "messages_image_model",
			path:     "/v1/messages",
			handler:  h.messages,
			body:     map[string]any{"model": "gpt-image-2.6", "messages": []any{map[string]any{"role": "user", "content": "draw"}}},
			wantText: "image model is not supported on /v1/messages; use /v1/images/generations or /v1/images/edits instead",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logBuf.Reset()
			raw, _ := json.Marshal(tc.body)
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			c.Request = httptest.NewRequest(http.MethodPost, tc.path, bytes.NewReader(raw))
			c.Request.Header.Set("Content-Type", "application/json")
			tc.handler(c)
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, want 400; body = %s", rec.Code, rec.Body.String())
			}
			if !strings.Contains(rec.Body.String(), tc.wantText) {
				t.Fatalf("unexpected error body: %s", rec.Body.String())
			}
			if !strings.Contains(logBuf.String(), "image_generation_incoming_request") {
				t.Fatalf("expected incoming image request log, got: %s", logBuf.String())
			}
		})
	}
}

func TestImageRequestFromMessagesSkipsSystemPrompt(t *testing.T) {
	messages := []map[string]any{
		{"role": "system", "content": "You are a helpful assistant"},
		{"role": "user", "content": "敏感词"},
	}
	req := imageRequestFromMessages(messages, "gpt-4.1", map[string]any{}, "http://localhost:3000")
	if req.Prompt != "敏感词" {
		t.Fatalf("Prompt = %q, want %q", req.Prompt, "敏感词")
	}
}

func TestAIReviewErrorHandlingInImageAndTaskHandlers(t *testing.T) {
	gin.SetMode(gin.TestMode)
	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	_ = os.WriteFile(cfgPath, []byte("api-key: test\nai_review:\n  enabled: true\n  base_url: https://review.example.com\n"), 0600)
	t.Setenv("CHATGPT2API_AUTH_KEY", "")
	cfg, err := config.Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	aiSvc := service.NewAIService(nil, nil, nil, nil, nil, cfg)

	// Verify ImageError from AI review produces HTTP 400 JSON error.
	_, err = aiSvc.Images(t.Context(), service.ImageRequest{Prompt: "draw a cat", Count: 1}, nil)
	if err == nil {
		t.Fatal("expected error for incomplete ai_review config")
	}
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	writeImageError(c, err)
	if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "ai_review_config_incomplete") {
		t.Fatalf("writeImageError status=%d body=%s", rec.Code, rec.Body.String())
	}

	// Verify writeTask maps ReviewError status code accurately.
	recTask := httptest.NewRecorder()
	cTask, _ := gin.CreateTestContext(recTask)
	writeTask(cTask, repository.Task{}, &service.ReviewError{
		Err:    err,
		Status: http.StatusServiceUnavailable,
		Type:   "server_error",
		Code:   "ai_review_unavailable",
	})
	if recTask.Code != http.StatusServiceUnavailable {
		t.Fatalf("writeTask status = %d, want 503", recTask.Code)
	}
}

func BenchmarkCachedChatSSE(b *testing.B) {
	gin.SetMode(gin.TestMode)
	repo, err := repository.Open("sqlite:///" + filepath.Join(b.TempDir(), "cache.db"))
	if err != nil {
		b.Fatal(err)
	}
	defer repo.Close()
	cfg := &config.Config{Cache: config.CacheSettings{Enabled: true, StreamCache: true, TTLSeconds: 600, MaxEntries: 16}}
	ai := service.NewAIService(nil, nil, nil, nil, nil, cfg)
	h := NewAIHandler(ai, service.NewLogService(repo))
	body := map[string]any{"model": "auto", "prompt": "hello", "stream": true}
	raw, _ := json.Marshal(body)
	key := ai.ProtocolCacheKey("chat.completions", body, []map[string]any{{"role": "user", "content": "hello"}}, true)
	events := make([]gin.H, 1024)
	for i := range events {
		events[i] = gin.H{"id": "chatcmpl-1", "model": "auto", "object": "chat.completion.chunk", "choices": []any{gin.H{"index": 0, "delta": gin.H{"content": "文字"}, "finish_reason": nil}}}
	}
	seed, _ := gin.CreateTestContext(httptest.NewRecorder())
	emit, finish := h.streamProtocol(seed, key)
	for _, event := range events {
		emit(event)
	}
	finish(true)
	b.ReportAllocs()
	for b.Loop() {
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		c.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(raw))
		c.Set("identity", service.Identity{ID: "test"})
		h.chat(c)
		if rec.Code != http.StatusOK || !bytes.HasSuffix(rec.Body.Bytes(), []byte("data: [DONE]\n\n")) {
			b.Fatal("missing stream terminator")
		}
	}
}

func TestProtocolReplayAndLogCompletion(t *testing.T) {
	gin.SetMode(gin.TestMode)
	repo, err := repository.Open("sqlite:///" + filepath.Join(t.TempDir(), "cache.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	logs := service.NewLogService(repo)
	cfg := &config.Config{Cache: config.CacheSettings{Enabled: true, StreamCache: true, TTLSeconds: 60, MaxEntries: 8}}
	ai := service.NewAIService(nil, nil, nil, logs, nil, cfg)
	h := NewAIHandler(ai, logs)
	messages := []map[string]any{{"role": "user", "content": "hello"}}
	count := 0
	for _, name := range []string{"chat.completions", "responses"} {
		for _, stream := range []bool{false, true} {
			body := map[string]any{"model": "auto", "input": "hello", "prompt": "hello", "stream": stream}
			key := ai.ProtocolCacheKey(name, body, messages, stream)
			orig := httptest.NewRecorder()
			seed, _ := gin.CreateTestContext(orig)
			item := gin.H{"protocol": name, "number": int64(1<<54 + 1), "text": "猫\n\n<>&"}
			if stream {
				emit, finish := h.streamProtocol(seed, key)
				emit(item)
				emit(gin.H{"end": true})
				finish(true)
			} else {
				h.writeProtocolJSON(seed, key, item)
			}
			payload, _ := json.Marshal(body)
			dst := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(dst)
			c.Request = httptest.NewRequest(http.MethodPost, "/v1/"+strings.ReplaceAll(name, ".", "/"), bytes.NewReader(payload))
			c.Set("identity", service.Identity{ID: "test"})
			if name == "responses" {
				h.responses(c)
			} else {
				h.chat(c)
			}
			if dst.Code != 200 || !bytes.Equal(orig.Body.Bytes(), dst.Body.Bytes()) || dst.Header().Get("Content-Type") != orig.Header().Get("Content-Type") {
				t.Fatalf("%s stream=%t: %q vs %q", name, stream, dst.Body.String(), orig.Body.String())
			}
			count++
		}
	}
	rows, _, err := logs.List(t.Context(), "", "", "", 1, 10)
	if err != nil || len(rows) != count {
		t.Fatalf("logs=%d err=%v", len(rows), err)
	}
	for _, row := range rows {
		if row.Status != "success" || row.Detail["ended_at"] == nil || row.Detail["stage"] != "命中缓存" || row.Detail["cache"] != nil {
			t.Fatalf("unfinished cache hit: %v", row.Detail)
		}
	}
	for _, tc := range []struct {
		key     string
		value   any
		success bool
	}{
		{"", true, true}, {"failed", true, false}, {"invalid", make(chan int), true},
	} {
		seed, _ := gin.CreateTestContext(httptest.NewRecorder())
		emit, finish := h.streamProtocol(seed, tc.key)
		emit(gin.H{"test": tc.value})
		finish(tc.success)
		if _, ok := ai.CachedProtocol(tc.key); ok {
			t.Fatal("bypassed or failed stream was cached")
		}
	}
}
