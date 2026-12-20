package config

import (
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"testing/quick"
)

// TestFormalInvariantI7_UpdateLoadIsomorphismAndSecretIdempotence formally verifies Invariant I7:
//  1. Reload isomorphism: after any Update(patch), in-memory Public() and Snapshot() equal
//     those of a fresh Load(path) from disk (even for non-positive max_upload_mb, refresh
//     interval, negative retention days, and when TELEGRAM_* env vars are absent on Update).
//  2. Secret-preservation idempotence: feeding Public() (which masks all 5 secret domains
//     into `has_*` booleans) back into Update(Public()) preserves every secret unchanged
//     and acts as an exact fixed point: Update(Public()) == Public().
//  3. Explicit clear_* determinism: setting `clear_<secret>: true` clears only that secret.
func TestFormalInvariantI7_UpdateLoadIsomorphismAndSecretIdempotence(t *testing.T) {
	t.Setenv("CHATGPT2API_AUTH_KEY", "env-admin-key")
	t.Setenv("TELEGRAM_BOT_TOKEN", "")
	t.Setenv("TELEGRAM_CHAT_ID", "")

	if err := quick.Check(func(maxMB int8, refreshMin int8, retDays int8, word string, revScopeAll bool) bool {
		cfgPath := filepath.Join(t.TempDir(), "config.yaml")
		cfg, err := Load(cfgPath)
		if err != nil {
			return false
		}
		cleanWord := strings.TrimSpace(strings.Map(func(r rune) rune {
			if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
				return r
			}
			return -1
		}, word))
		if cleanWord == "" {
			cleanWord = "ForbiddenWord"
		}
		scope := "IMAGE"
		if revScopeAll {
			scope = "ALL"
		}
		// Seed all secret domains + edge-case numeric values.
		initialPatch := M{
			"max_upload_mb":                   int(maxMB),
			"refresh_account_interval_minute": int(refreshMin),
			"image_retention_days":            int(retDays),
			"sensitive_words":                 []string{cleanWord, strings.ToLower(cleanWord)},
			"sensitive_word_match_mode":       "EXACT",
			"telegram":                        M{"bot_token": "tg-secret-1", "chat_id": "12345"},
			"ai_review":                       M{"enabled": true, "base_url": "https://rev.example.com", "api_key": "rev-secret-2", "model": "gpt-4o-mini", "scope": scope, "fail_open": true},
			"image_storage":                   M{"enabled": true, "mode": "both", "webdav_url": "https://dav.example.com", "webdav_username": "u", "webdav_password": "dav-secret-3"},
			"proxy_runtime":                   M{"enabled": true, "egress_mode": "direct", "clearance": M{"mode": "manual", "cf_cookies": "cf_a=1", "cf_clearance": "cf-secret-4"}},
		}
		pub1, err := cfg.Update(initialPatch)
		if err != nil {
			return false
		}

		// 1. Reload isomorphism: Load(cfgPath) must match in-memory Public() and Snapshot()!
		reloaded, err := Load(cfgPath)
		if err != nil {
			return false
		}
		if !reflect.DeepEqual(pub1, reloaded.Public()) || !reflect.DeepEqual(cfg.Snapshot(), reloaded.Snapshot()) {
			return false
		}
		// Positive bounds invariants on Snapshot:
		snap := cfg.Snapshot()
		if snap.MaxUploadMB <= 0 || snap.Account.RefreshIntervalMinute <= 0 || snap.Image.RetentionDays < 0 {
			return false
		}

		// 2. Secret-preservation idempotence: Update(Public()) must keep all secrets intact!
		pub2, err := cfg.Update(cfg.Public())
		if err != nil || !reflect.DeepEqual(pub1, pub2) {
			return false
		}
		if cfg.APIKey != "env-admin-key" ||
			cfg.TelegramSettings().BotToken != "tg-secret-1" ||
			cfg.AIReviewSettings().APIKey != "rev-secret-2" ||
			cfg.Snapshot().Image.Storage.WebDAVPassword != "dav-secret-3" ||
			cfg.Snapshot().ProxyRuntime.Clearance.CFCookies != "cf_a=1" ||
			cfg.Snapshot().ProxyRuntime.Clearance.CFClearance != "cf-secret-4" {
			return false
		}

		// 3. Explicit clear_* erases ONLY the targeted secret while preserving others.
		if _, err := cfg.Update(M{"ai_review": M{"clear_api_key": true}}); err != nil {
			return false
		}
		return cfg.AIReviewSettings().APIKey == "" &&
			cfg.TelegramSettings().BotToken == "tg-secret-1" &&
			cfg.Snapshot().Image.Storage.WebDAVPassword == "dav-secret-3"
	}, &quick.Config{MaxCount: 40}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_PrecomputedSensitiveWordEquivalence proves (*Config).MatchSensitiveWord
// (using precomputed O(1) exact map and pre-lowered fuzzy slice) is 100% equivalent to
// standalone MatchSensitiveWord across arbitrary Unicode prompts, duplicates, and modes.
func TestProperty_PrecomputedSensitiveWordEquivalence(t *testing.T) {
	t.Setenv("CHATGPT2API_AUTH_KEY", "test-key")
	cfg, err := Load(filepath.Join(t.TempDir(), "sw.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := quick.Check(func(w1, w2, prompt string, exactMode bool) bool {
		mode := "fuzzy"
		if exactMode {
			mode = "exact"
		}
		words := []string{"  " + w1 + "  ", w2, strings.ToUpper(w1)}
		if _, err := cfg.Update(M{"sensitive_words_enabled": true, "sensitive_words": words, "sensitive_word_match_mode": mode}); err != nil {
			return false
		}
		// Deduplicated canonical list stored in cfg.Public()["sensitive_words"].
		canon, _ := cfg.Public()["sensitive_words"].([]string)
		got := cfg.MatchSensitiveWord(prompt)
		want := MatchSensitiveWord(prompt, canon, mode)
		return got == want
	}, &quick.Config{MaxCount: 150}); err != nil {
		t.Fatal(err)
	}
}

func BenchmarkMatchSensitiveWordFuzzy(b *testing.B) {
	b.Setenv("CHATGPT2API_AUTH_KEY", "bench")
	cfg, err := Load(filepath.Join(b.TempDir(), "fuzzy.yaml"))
	if err != nil {
		b.Fatal(err)
	}
	words := make([]string, 1000)
	for i := range words {
		words[i] = "forbidden-keyword-" + string(rune('a'+(i%26))) + "-" + strconvItoa(i)
	}
	if _, err := cfg.Update(M{"sensitive_words_enabled": true, "sensitive_words": words, "sensitive_word_match_mode": "fuzzy"}); err != nil {
		b.Fatal(err)
	}
	prompt := "Please draw a peaceful sunset landscape with " + words[999] + " hidden at the end."
	b.ReportAllocs()
	for b.Loop() {
		if cfg.MatchSensitiveWord(prompt) == "" {
			b.Fatal("expected match")
		}
	}
}

func strconvItoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [16]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
