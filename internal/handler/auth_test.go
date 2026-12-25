package handler

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/repository"
	"github.com/basketikun/chatgpt2api/internal/service"
	"github.com/gin-gonic/gin"
)

type apiKeyResp struct {
	ID         string     `json:"id"`
	Name       string     `json:"name"`
	Role       string     `json:"role"`
	Key        string     `json:"key"`
	Plan       []string   `json:"plan"`
	Route      []string   `json:"route"`
	Enabled    bool       `json:"enabled"`
	CreatedAt  time.Time  `json:"created_at"`
	LastUsedAt *time.Time `json:"last_used_at"`
}

func setupAuthTestRouter(t *testing.T) (*gin.Engine, *repository.Repository, *service.Hub) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	tmp := t.TempDir()
	cfgPath := filepath.Join(tmp, "config.yaml")
	if err := os.WriteFile(cfgPath, []byte("api-key: admin-secret\n"), 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CHATGPT2API_AUTH_KEY", "")
	cfg, err := config.Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	repo, err := repository.Open("sqlite:///" + filepath.Join(tmp, "auth.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = repo.Close() })
	hub := service.NewHub(cfg, repo)
	hub.Uploads = service.NewUploadServiceWithRoot(cfg, filepath.Join(tmp, "uploads"))
	engine := gin.New()
	Register(engine, hub)
	return engine, repo, hub
}

func doAuthJSON(t *testing.T, engine *gin.Engine, method, path string, payload any) *httptest.ResponseRecorder {
	t.Helper()
	var body *bytes.Reader
	if payload == nil {
		body = bytes.NewReader(nil)
	} else {
		raw, err := json.Marshal(payload)
		if err != nil {
			t.Fatal(err)
		}
		body = bytes.NewReader(raw)
	}
	req := httptest.NewRequest(method, path, body)
	req.Header.Set("Authorization", "Bearer admin-secret")
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	rec := httptest.NewRecorder()
	engine.ServeHTTP(rec, req)
	return rec
}

func TestAuthUsersCreateUpdateLongPlansAndDynamicOptions(t *testing.T) {
	engine, repo, hub := setupAuthTestRouter(t)
	ctx := context.Background()

	e1, e2, e3 := "biz@example.test", "edu@example.test", "ent@example.test"
	if _, _, err := repo.SaveAccounts(ctx, []repository.Account{
		{AccessToken: "tok-biz", Email: &e1, Type: "self_serve_business_prolite", Status: "正常", CreatedAt: time.Now().UTC().Format(time.RFC3339)},
		{AccessToken: "tok-edu", Email: &e2, Type: "edu", Status: "正常", CreatedAt: time.Now().UTC().Format(time.RFC3339)},
		{AccessToken: "tok-ent", Email: &e3, Type: "enterprise", Status: "正常", CreatedAt: time.Now().UTC().Format(time.RFC3339)},
	}); err != nil {
		t.Fatal(err)
	}

	listRec := doAuthJSON(t, engine, http.MethodGet, "/api/auth/users", nil)
	if listRec.Code != http.StatusOK {
		t.Fatalf("GET status = %d body = %s", listRec.Code, listRec.Body.String())
	}
	var listResp struct {
		Items []apiKeyResp `json:"items"`
		Plans []string     `json:"plans"`
	}
	if err := json.Unmarshal(listRec.Body.Bytes(), &listResp); err != nil {
		t.Fatal(err)
	}
	wantInitialPlans := []string{"free", "plus", "team", "pro", "self_serve_business_prolite", "edu", "enterprise"}
	if !reflect.DeepEqual(listResp.Plans, wantInitialPlans) {
		t.Fatalf("plans = %v, want %v", listResp.Plans, wantInitialPlans)
	}

	createRec := doAuthJSON(t, engine, http.MethodPost, "/api/auth/users", map[string]any{
		"name":  "Business User",
		"key":   "user-biz-key",
		"plan":  []string{" Free ", "plus", "TEAM", "pro", "self_serve_business_prolite", "edu", "plus"},
		"route": []string{"web", "codex"},
	})
	if createRec.Code != http.StatusOK {
		t.Fatalf("POST create status = %d body = %s", createRec.Code, createRec.Body.String())
	}
	var createResp struct {
		Item  apiKeyResp   `json:"item"`
		Items []apiKeyResp `json:"items"`
		Plans []string     `json:"plans"`
	}
	if err := json.Unmarshal(createRec.Body.Bytes(), &createResp); err != nil {
		t.Fatal(err)
	}
	wantCreatedPlans := []string{"free", "plus", "team", "pro", "self_serve_business_prolite", "edu"}
	if !reflect.DeepEqual(createResp.Item.Plan, wantCreatedPlans) {
		t.Fatalf("created plan = %v, want %v", createResp.Item.Plan, wantCreatedPlans)
	}
	if joined := strings.Join(createResp.Item.Plan, ","); len(joined) <= 32 {
		t.Fatalf("expected joined plan length > 32, got %d (%q)", len(joined), joined)
	}

	ident, err := hub.Authenticate(ctx, "Bearer user-biz-key", false)
	if err != nil {
		t.Fatalf("Authenticate failed: %v", err)
	}
	if !reflect.DeepEqual(ident.Plans, wantCreatedPlans) {
		t.Fatalf("identity plans = %v, want %v", ident.Plans, wantCreatedPlans)
	}

	updatedPlans := []string{"free", "plus", "team", "pro", "self_serve_business_prolite", "edu", "custom_tier_v2"}
	updateRec := doAuthJSON(t, engine, http.MethodPost, "/api/auth/users/"+createResp.Item.ID, map[string]any{
		"plan": updatedPlans,
	})
	if updateRec.Code != http.StatusOK {
		t.Fatalf("POST update status = %d body = %s", updateRec.Code, updateRec.Body.String())
	}
	var updateResp struct {
		Item  apiKeyResp `json:"item"`
		Plans []string   `json:"plans"`
	}
	if err := json.Unmarshal(updateRec.Body.Bytes(), &updateResp); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(updateResp.Item.Plan, updatedPlans) {
		t.Fatalf("updated plan = %v, want %v", updateResp.Item.Plan, updatedPlans)
	}
	wantAfterPlans := []string{"free", "plus", "team", "pro", "self_serve_business_prolite", "edu", "enterprise", "custom_tier_v2"}
	if !reflect.DeepEqual(updateResp.Plans, wantAfterPlans) {
		t.Fatalf("updated available plans = %v, want %v", updateResp.Plans, wantAfterPlans)
	}

	toggleRec := doAuthJSON(t, engine, http.MethodPost, "/api/auth/users/"+createResp.Item.ID, map[string]any{
		"enabled": false,
	})
	if toggleRec.Code != http.StatusOK {
		t.Fatalf("toggle status = %d body = %s", toggleRec.Code, toggleRec.Body.String())
	}
	reloaded, err := repository.First[repository.APIKey](repo.DB(ctx).Where("id = ?", createResp.Item.ID))
	if err != nil {
		t.Fatal(err)
	}
	if reloaded.Enabled || reloaded.Plan != strings.Join(updatedPlans, ",") {
		t.Fatalf("unexpected reloaded key: %+v", reloaded)
	}
}

func TestAuthUsersRejectsInvalidPlans(t *testing.T) {
	engine, _, _ := setupAuthTestRouter(t)

	validRec := doAuthJSON(t, engine, http.MethodPost, "/api/auth/users", map[string]any{
		"name":  "Valid Key",
		"key":   "valid-user-key",
		"plan":  []string{"free"},
		"route": []string{"web"},
	})
	if validRec.Code != http.StatusOK {
		t.Fatalf("seed key failed: %d %s", validRec.Code, validRec.Body.String())
	}
	var seeded struct {
		Item apiKeyResp `json:"item"`
	}
	if err := json.Unmarshal(validRec.Body.Bytes(), &seeded); err != nil {
		t.Fatal(err)
	}

	invalidCases := []struct {
		name  string
		plans []string
	}{
		{"empty slice", []string{}},
		{"empty string", []string{""}},
		{"blank string", []string{"   "}},
		{"contains comma", []string{"free,plus"}},
		{"contains space", []string{"business pro"}},
		{"contains special char", []string{"plus!"}},
		{"contains slash", []string{"free/pro"}},
		{"leading hyphen", []string{"-pro"}},
		{"leading underscore", []string{"_pro"}},
		{"exceeds 64 chars", []string{strings.Repeat("a", 65)}},
	}

	for _, tc := range invalidCases {
		t.Run("create_"+tc.name, func(t *testing.T) {
			rec := doAuthJSON(t, engine, http.MethodPost, "/api/auth/users", map[string]any{
				"name":  "Bad " + tc.name,
				"key":   "bad-key-" + tc.name,
				"plan":  tc.plans,
				"route": []string{"web"},
			})
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("create %s: status = %d, want 400 (body=%s)", tc.name, rec.Code, rec.Body.String())
			}
		})
		t.Run("update_"+tc.name, func(t *testing.T) {
			rec := doAuthJSON(t, engine, http.MethodPost, "/api/auth/users/"+seeded.Item.ID, map[string]any{
				"plan": tc.plans,
			})
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("update %s: status = %d, want 400 (body=%s)", tc.name, rec.Code, rec.Body.String())
			}
		})
	}
}

func TestUploadAndLocalImageResolver(t *testing.T) {
	engine, _, hub := setupAuthTestRouter(t)

	var pngBuf bytes.Buffer
	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	img.Set(0, 0, color.RGBA{R: 255, A: 255})
	if err := png.Encode(&pngBuf, img); err != nil {
		t.Fatal(err)
	}

	var mp bytes.Buffer
	w := multipart.NewWriter(&mp)
	part, err := w.CreateFormFile("file", "ref.png")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = part.Write(pngBuf.Bytes())
	_ = w.Close()

	req := httptest.NewRequest(http.MethodPost, "/api/uploads", &mp)
	req.Header.Set("Authorization", "Bearer admin-secret")
	req.Header.Set("Content-Type", w.FormDataContentType())
	rec := httptest.NewRecorder()
	engine.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("upload status = %d body = %s", rec.Code, rec.Body.String())
	}
	var uploaded service.UploadedImage
	if err := json.Unmarshal(rec.Body.Bytes(), &uploaded); err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(uploaded.URL, "/api/uploads/") {
		t.Fatalf("unexpected upload url: %q", uploaded.URL)
	}

	// GET uploaded image back
	getReq := httptest.NewRequest(http.MethodGet, uploaded.URL, nil)
	getReq.Header.Set("Authorization", "Bearer admin-secret")
	getRec := httptest.NewRecorder()
	engine.ServeHTTP(getRec, getReq)
	if getRec.Code != http.StatusOK || !bytes.Equal(getRec.Body.Bytes(), pngBuf.Bytes()) {
		t.Fatalf("GET upload status=%d len=%d", getRec.Code, getRec.Body.Len())
	}

	// Local resolver resolves /api/uploads/* for the owning identity
	resolver := newLocalImageResolver(hub.Uploads, hub.Images, hub.Config)
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest(http.MethodPost, "/api/tasks/image-edit", nil)
	c.Set("identity", service.Identity{ID: "admin"})
	dec, handled, err := resolver.resolve(c, imageReference{Value: uploaded.URL})
	if err != nil || !handled || !bytes.Equal(dec.Data, pngBuf.Bytes()) {
		t.Fatalf("resolve failed: handled=%v err=%v len=%d", handled, err, len(dec.Data))
	}
}

func makeHandlerTestJWT(t *testing.T, email string) string {
	t.Helper()
	raw, err := json.Marshal(map[string]any{
		"https://api.openai.com/profile": map[string]any{"email": email},
	})
	if err != nil {
		t.Fatal(err)
	}
	return "eyJhbGciOiJub25lIn0." + base64.RawURLEncoding.EncodeToString(raw) + ".sig"
}

func TestAccountUpdateQuotaValidation(t *testing.T) {
	engine, repo, _ := setupAuthTestRouter(t)
	ctx := context.Background()
	email := "quota@example.test"
	tok := makeHandlerTestJWT(t, email)
	if _, _, err := repo.SaveAccounts(ctx, []repository.Account{{
		Email:       &email,
		AccessToken: tok,
		Type:        "plus",
		Status:      "正常",
		Quota:       5,
		Remaining:   5,
		CreatedAt:   time.Now().UTC().Format(time.RFC3339),
	}}); err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name  string
		quota any
	}{
		{"fraction", 1.5},
		{"string", "10"},
		{"negative", -1},
		{"overflow", 1e30},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rec := doAuthJSON(t, engine, http.MethodPost, "/api/accounts/update", map[string]any{
				"access_token": tok,
				"quota":        tc.quota,
			})
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("quota=%v: status=%d, want 400 (body=%s)", tc.quota, rec.Code, rec.Body.String())
			}
		})
	}

	okRec := doAuthJSON(t, engine, http.MethodPost, "/api/accounts/update", map[string]any{
		"access_token": tok,
		"quota":        12,
	})
	if okRec.Code != http.StatusOK {
		t.Fatalf("valid quota status=%d, want 200 (body=%s)", okRec.Code, okRec.Body.String())
	}
	acc, err := repo.AccountByEmail(ctx, email)
	if err != nil || acc.Remaining != 12 {
		t.Fatalf("unexpected account after quota update: %+v err=%v", acc, err)
	}
}

func TestOverviewSystemEndpointNoPanic(t *testing.T) {
	engine, _, hub := setupAuthTestRouter(t)

	rec := doAuthJSON(t, engine, http.MethodGet, "/api/overview/system", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/overview/system status = %d, want 200 (body=%s)", rec.Code, rec.Body.String())
	}
	var payload struct {
		SampledAt string            `json:"sampled_at"`
		Memory    map[string]any    `json:"memory"`
		Disk      map[string]any    `json:"disk"`
		Errors    map[string]string `json:"errors"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal response failed: %v (body=%s)", err, rec.Body.String())
	}
	if payload.SampledAt == "" {
		t.Fatalf("expected non-empty sampled_at, got %+v", payload)
	}
	if payload.Errors == nil {
		t.Fatalf("expected non-nil errors map, got %+v", payload)
	}
	if payload.Memory == nil {
		t.Fatalf("expected non-nil memory object, got %+v", payload)
	}
	if total, _ := payload.Memory["total"].(float64); total <= 0 {
		t.Fatalf("expected memory.total > 0, got %#v", payload.Memory["total"])
	}
	if payload.Disk == nil {
		t.Fatalf("expected non-nil disk object, got %+v", payload)
	}
	if total, _ := payload.Disk["total"].(float64); total <= 0 {
		t.Fatalf("expected disk.total > 0, got %#v", payload.Disk["total"])
	}

	// Ensure rejectOnTextReview handles nil service and review failures without panicking.
	rec2 := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec2)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	if (&AIHandler{}).rejectOnTextReview(c, nil, nil) {
		t.Fatal("expected nil-service rejectOnTextReview to return false")
	}
	cfg := &config.Config{AIReview: config.AIReviewSettings{Enabled: true, Scope: "all", FailOpen: false}}
	aiSvc := service.NewAIService(nil, nil, nil, hub.Logs, nil, cfg)
	h := NewAIHandler(aiSvc, hub.Logs)
	if !h.rejectOnTextReview(c, []M{{"role": "user", "content": "hello"}}, nil) {
		t.Fatal("expected rejectOnTextReview to reject when AI review is enabled with fail_open=false and missing endpoint")
	}
	if rec2.Code == 0 {
		t.Fatal("expected error status written by rejectOnTextReview")
	}
}
