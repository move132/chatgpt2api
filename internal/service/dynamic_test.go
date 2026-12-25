package service

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/repository"
	chatgpt "github.com/basketikun/chatgpt2api/internal/upstream"
)

func TestClassifyAssistantNoImageText(t *testing.T) {
	now := time.Date(2026, 12, 24, 6, 0, 0, 0, time.UTC) // 14:00 Asia/Shanghai

	cases := []struct {
		name     string
		text     string
		wantKind AssistantTextKind
		wantCool bool
	}{
		{"policy veto over quota", "抱歉，这违反了内容政策，并且额度不足", AssistantTextContentPolicy, false},
		{"plan quota with cn duration", "您当前的套餐图片生成额度不足，请等待 30 分钟后再试", AssistantTextImageQuota, true},
		{"rate limit with en duration", "You are generating images too quickly, slow down and try again in 5 minutes", AssistantTextImageRateLimit, true},
		{"technical error", "生图服务暂时出现技术故障，请稍后重试", AssistantTextTechnicalError, false},
		{"tool params json ignored", `{"size":"1024x1024","n":1,"prompt":"cat"}`, AssistantTextUnknown, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ClassifyAssistantNoImageText(tc.text, now)
			if got.Kind != tc.wantKind {
				t.Fatalf("kind = %v, want %v (reason=%q)", got.Kind, tc.wantKind, got.Reason)
			}
			if tc.wantCool && got.CooldownUntil <= now.Unix() {
				t.Fatalf("expected cooldown > now, got %d", got.CooldownUntil)
			}
		})
	}
}

func TestClassifyUpstreamLimitError(t *testing.T) {
	now := time.Date(2026, 12, 24, 6, 0, 0, 0, time.UTC)

	uploadErr := &chatgpt.UpstreamHTTPError{
		Context:    "/backend-api/files",
		StatusCode: http.StatusTooManyRequests,
		Body:       `{"detail":{"message":"upload_protection_limit_exceeded","clears_in":120}}`,
	}
	upDec := ClassifyUpstreamLimitError(uploadErr, now)
	if !upDec.Matched || upDec.OutcomeKind != repository.ImageOutcomeUploadCooldown || upDec.CooldownUntil <= now.Unix() {
		t.Fatalf("unexpected upload decision: %+v", upDec)
	}

	codexErr := &chatgpt.CodexStreamError{Code: "rate_limit_exceeded", ResetsInSeconds: 90}
	cdDec := ClassifyUpstreamLimitError(codexErr, now)
	if !cdDec.Matched || cdDec.OutcomeKind != repository.ImageOutcomeImageCooldown || cdDec.RetryAfterSecs < 90 {
		t.Fatalf("unexpected codex decision: %+v", cdDec)
	}

	dlErr := &chatgpt.UpstreamHTTPError{Context: "/backend-api/files/download/abc", StatusCode: http.StatusTooManyRequests}
	if ClassifyUpstreamLimitError(dlErr, now).Matched {
		t.Fatal("download 429 must not trigger upload/image cooldown")
	}
}

func TestDynamicSchedulingLeaseAndAuthorization(t *testing.T) {
	tmp := t.TempDir()
	cfgPath := filepath.Join(tmp, "config.yaml")
	if err := os.WriteFile(cfgPath, []byte("api-key: test\nimage:\n  scheduling_mode: dynamic\n  account_daily_limit: 1\n  account_concurrency: 2\n"), 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CHATGPT2API_AUTH_KEY", "")
	cfg, err := config.Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	repo, err := repository.Open("sqlite:///" + filepath.Join(tmp, "dyn.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()

	hub := NewHub(cfg, repo)
	ctx := context.Background()
	email := "plus@example.test"
	if _, _, err := repo.SaveAccounts(ctx, []repository.Account{{
		Email:       &email,
		AccessToken: "tok-1",
		AccountID:   "acc-1",
		Type:        "plus",
		Status:      "限流",
		Quota:       0,
		Remaining:   0,
		CreatedAt:   time.Now().UTC().Format(time.RFC3339),
	}}); err != nil {
		t.Fatal(err)
	}

	// PrepareImageScheduling migrates legacy "限流" -> "正常" + probe sentinel (1).
	if err := hub.Accounts.PrepareImageScheduling(ctx); err != nil {
		t.Fatal(err)
	}
	acc, err := repo.AccountByEmail(ctx, email)
	if err != nil || acc.Status != "正常" || acc.ImageCooldownUntil != 1 {
		t.Fatalf("unexpected migrated account: %+v err=%v", acc, err)
	}

	// Unauthorized plan returns 403 no_authorized_image_account.
	_, err = hub.Accounts.AcquireImageLease(ctx, []string{"web"}, []string{"pro"}, false, nil)
	var ie *ImageError
	if !errors.As(err, &ie) || ie.Status != http.StatusForbidden || ie.Code != "no_authorized_image_account" {
		t.Fatalf("expected 403 unauthorized error, got %v", err)
	}

	// Authorized lease acquires in probing state, then clears cooldown on success and hits daily limit (1).
	lease, err := hub.Accounts.AcquireImageLease(ctx, []string{"web"}, []string{"plus"}, false, nil)
	if err != nil || !lease.ImageProbing {
		t.Fatalf("expected probing lease, got %+v err=%v", lease, err)
	}
	hub.Accounts.FinishImageLease(ctx, lease, repository.ImageOutcome{Kind: repository.ImageOutcomeSuccess})

	after, err := repo.AccountByEmail(ctx, email)
	if err != nil || after.ImageCooldownUntil != 0 || after.DailyImageCount != 1 {
		t.Fatalf("unexpected post-success account: %+v err=%v", after, err)
	}

	// Second acquisition hits daily limit -> 429 insufficient_quota with RetryAfter > 0.
	_, err = hub.Accounts.AcquireImageLease(ctx, []string{"web"}, []string{"plus"}, false, nil)
	if !errors.As(err, &ie) || ie.Status != http.StatusTooManyRequests || ie.Code != "insufficient_quota" || ie.RetryAfter <= 0 {
		t.Fatalf("expected 429 insufficient_quota with RetryAfter, got %v", err)
	}
}

func makeTestJWT(t *testing.T, email, plan string) string {
	t.Helper()
	claims := map[string]any{
		"https://api.openai.com/profile": map[string]any{"email": email},
		"https://api.openai.com/auth": map[string]any{
			"chatgpt_user_id":    "user-" + email,
			"chatgpt_account_id": "acc-" + email,
			"chatgpt_plan_type":  plan,
		},
	}
	raw, err := json.Marshal(claims)
	if err != nil {
		t.Fatal(err)
	}
	return "eyJhbGciOiJub25lIn0." + base64.RawURLEncoding.EncodeToString(raw) + ".sig"
}

func TestStaticAccountSummaryIncludesInflight(t *testing.T) {
	tmp := t.TempDir()
	cfgPath := filepath.Join(tmp, "config.yaml")
	if err := os.WriteFile(cfgPath, []byte("api-key: test\nimage:\n  scheduling_mode: static\n"), 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CHATGPT2API_AUTH_KEY", "")
	cfg, err := config.Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	repo, err := repository.Open("sqlite:///" + filepath.Join(tmp, "static.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()

	hub := NewHub(cfg, repo)
	ctx := context.Background()
	e1, e2 := "a1@example.test", "a2@example.test"
	if _, _, err := repo.SaveAccounts(ctx, []repository.Account{
		{Email: &e1, AccessToken: makeTestJWT(t, e1, "plus"), Type: "plus", Status: "正常", Quota: 50, Remaining: 50, ImageInflight: 2, CreatedAt: time.Now().UTC().Format(time.RFC3339)},
		{Email: &e2, AccessToken: makeTestJWT(t, e2, "plus"), Type: "plus", Status: "限流", Quota: 0, Remaining: 0, ImageInflight: 1, CreatedAt: time.Now().UTC().Format(time.RFC3339)},
	}); err != nil {
		t.Fatal(err)
	}

	summary, err := hub.Accounts.Summary(ctx)
	if err != nil {
		t.Fatalf("Summary failed: %v", err)
	}
	if summary["inflight"] != 3 || summary["total"] != 2 || summary["active"] != 1 || summary["limited"] != 1 || summary["quota"] != 50 {
		t.Fatalf("unexpected static summary: %+v", summary)
	}
}

func TestDynamicAccountAddNormalizesLimitedStatus(t *testing.T) {
	tmp := t.TempDir()
	cfgPath := filepath.Join(tmp, "config.yaml")
	if err := os.WriteFile(cfgPath, []byte("api-key: test\nimage:\n  scheduling_mode: dynamic\n"), 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CHATGPT2API_AUTH_KEY", "")
	cfg, err := config.Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	repo, err := repository.Open("sqlite:///" + filepath.Join(tmp, "dyn_add.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()

	hub := NewHub(cfg, repo)
	hub.Accounts.WithUpstreamBaseURLs("http://127.0.0.1:1", "http://127.0.0.1:1")
	ctx := context.Background()

	// 1. Importing a new account exported from static mode with status "限流" succeeds and normalizes to "正常".
	newTok := makeTestJWT(t, "newlim@example.test", "plus")
	added, skipped, _, _, err := hub.Accounts.Add(ctx, []repository.Account{{
		AccessToken: newTok,
		Status:      "限流",
	}})
	if err != nil {
		t.Fatalf("Add limited account in dynamic mode failed: %v", err)
	}
	if added != 1 || skipped != 0 {
		t.Fatalf("got added=%d skipped=%d, want 1, 0", added, skipped)
	}
	saved, err := repo.AccountByEmail(ctx, "newlim@example.test")
	if err != nil || saved.Status != "正常" {
		t.Fatalf("unexpected saved account: %+v err=%v", saved, err)
	}

	// 2. Re-importing over an existing DB row that still has legacy status "限流" succeeds.
	legacyEmail := "legacy@example.test"
	oldTok := makeTestJWT(t, legacyEmail, "plus")
	if _, _, err := repo.SaveAccounts(ctx, []repository.Account{{
		Email:       &legacyEmail,
		AccessToken: oldTok,
		Type:        "plus",
		Status:      "限流",
		CreatedAt:   time.Now().UTC().Format(time.RFC3339),
	}}); err != nil {
		t.Fatal(err)
	}
	newLegacyTok := makeTestJWT(t, legacyEmail, "pro")
	added, skipped, _, _, err = hub.Accounts.Add(ctx, []repository.Account{{
		AccessToken: newLegacyTok,
	}})
	if err != nil {
		t.Fatalf("Add merging legacy limited account failed: %v", err)
	}
	if added != 0 || skipped != 1 {
		t.Fatalf("got added=%d skipped=%d, want 0, 1", added, skipped)
	}

	// 3. Direct Update to "限流" in dynamic mode remains strictly rejected.
	if _, err := hub.Accounts.Update(ctx, newTok, M{"status": "限流"}); !errors.Is(err, ErrInvalidAccountStatus) {
		t.Fatalf("expected ErrInvalidAccountStatus on Update, got %v", err)
	}
}
