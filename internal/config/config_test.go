package config

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"testing/quick"
)

func BenchmarkSettings(b *testing.B) {
	b.Setenv("CHATGPT2API_AUTH_KEY", "test")
	cfg, err := Load(filepath.Join(b.TempDir(), "config.yaml"))
	if err != nil {
		b.Fatal(err)
	}
	words := make([]string, 1000)
	for i := range words {
		words[i] = fmt.Sprintf("keyword-%04d", i)
	}
	if _, err := cfg.Update(map[string]any{"sensitive_words": words, "sensitive_word_match_mode": "exact"}); err != nil {
		b.Fatal(err)
	}
	b.Run("Public", func(b *testing.B) {
		for b.Loop() {
			cfg.Public()
		}
	})
	b.Run("Exact", func(b *testing.B) {
		for b.Loop() {
			cfg.MatchSensitiveWord("Keyword-0999")
		}
	})
}

func TestValidateBind(t *testing.T) {
	for _, value := range []string{"127.0.0.1", "0.0.0.0", "::1", "::", "fe80::1%eth0", "localhost"} {
		if err := validateBind(value); err != nil {
			t.Errorf("validateBind(%q) = %v", value, err)
		}
	}
	for _, value := range []string{"127.0.0.1:8080", "localhost:3000", "[::1]", "1.2.3.4/24", "127.0.0.1 192.168.1.1"} {
		if err := validateBind(value); err == nil {
			t.Errorf("validateBind(%q) = nil, want error", value)
		}
	}
}

func TestLoadBind(t *testing.T) {
	t.Setenv("CHATGPT2API_AUTH_KEY", "test-key")
	t.Setenv("PORT", "3999")
	path := filepath.Join(t.TempDir(), "config.yaml")

	t.Setenv("BIND_ADDR", " 127.0.0.1 ")
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Bind != "127.0.0.1" || cfg.Port != "3999" {
		t.Fatalf("Bind = %q, Port = %q", cfg.Bind, cfg.Port)
	}

	t.Setenv("BIND_ADDR", "127.0.0.1:8080")
	if _, err := Load(path); err == nil || !strings.Contains(err.Error(), "PORT") {
		t.Fatalf("Load error = %v, want hint about PORT", err)
	}
}

func TestMatchSensitiveWordKeywordAndExact(t *testing.T) {
	words := []string{"测试词", "Forbidden"}
	if got := MatchSensitiveWord("测试词", words); got != "测试词" {
		t.Fatalf("exact match = %q, want 测试词", got)
	}
	if got := MatchSensitiveWord("帮我画一张包含测试词的图片", words); got != "测试词" {
		t.Fatalf("substring match = %q, want 测试词", got)
	}
	if got := MatchSensitiveWord("draw a FORBIDDEN scene", words); got != "Forbidden" {
		t.Fatalf("case-insensitive substring match = %q, want Forbidden", got)
	}
	if got := MatchSensitiveWord("画一只橘猫", words); got != "" {
		t.Fatalf("unexpected match = %q", got)
	}
}

func TestTelegramConfigLegacyAndNumericChatID(t *testing.T) {
	t.Setenv("CHATGPT2API_AUTH_KEY", "")
	t.Setenv("TELEGRAM_BOT_TOKEN", "")
	t.Setenv("TELEGRAM_CHAT_ID", "")

	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte("api-key: secret\nbot_token: \"123456:legacy-token\"\nchat_id: -1001234567890\n"), 0600); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	tg := cfg.TelegramSettings()
	if tg.BotToken != "123456:legacy-token" || tg.ChatID != "-1001234567890" {
		t.Fatalf("legacy telegram settings = %#v", tg)
	}
	pub := cfg.Public()
	if _, leaked := pub["bot_token"]; leaked {
		t.Fatalf("Public() leaked top-level bot_token: %#v", pub)
	}

	// Numeric float64 chat_id from JSON must not become scientific notation.
	if _, err := cfg.Update(map[string]any{
		"telegram": map[string]any{
			"chat_id": float64(-1001234567890),
		},
	}); err != nil {
		t.Fatal(err)
	}
	tg = cfg.TelegramSettings()
	if tg.BotToken != "123456:legacy-token" {
		t.Fatalf("bot_token lost after chat_id update: %#v", tg)
	}
	if tg.ChatID != "-1001234567890" {
		t.Fatalf("chat_id = %q, want -1001234567890", tg.ChatID)
	}
}

func settingsFixture(t *testing.T) *Config {
	t.Helper()
	const data = "api-key: secret-admin\nbot_token: secret-telegram\nai_review: {api_key: secret-model, fail_open: false}\nimage: {storage: {webdav_password: secret-store}}\nproxy_runtime: {clearance: {cf_cookies: secret-jar, cf_clearance: secret-cookie}}\n"
	return loadTestConfig(t, data)
}

func loadTestConfig(t *testing.T, data string) *Config {
	t.Helper()
	for _, key := range []string{"CHATGPT2API_AUTH_KEY", "BIND_ADDR", "TELEGRAM_CHAT_ID", "TELEGRAM_BOT_TOKEN"} {
		t.Setenv(key, "")
	}
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(data), 0600); err != nil {
		t.Fatal(err)
	}
	cfg, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestTelegramPatchPrecedence(t *testing.T) {
	cfg := settingsFixture(t)
	for _, tokenKey := range []string{"bot_token", "telegram_bot_token"} {
		for _, chatKey := range []string{"chat_id", "telegram_chat_id"} {
			for _, tc := range []struct {
				patch map[string]any
				want  TelegramSettings
			}{
				{map[string]any{"telegram": map[string]any{"bot_token": "nested"}, chatKey: float64(-1001234567890)}, TelegramSettings{BotToken: "nested", ChatID: "-1001234567890"}},
				{map[string]any{"telegram": map[string]any{"chat_id": "next"}, tokenKey: "legacy"}, TelegramSettings{BotToken: "legacy", ChatID: "next"}},
				{map[string]any{"telegram": map[string]any{"bot_token": "nested", "chat_id": "nested"}, tokenKey: "legacy", chatKey: "legacy"}, TelegramSettings{BotToken: "nested", ChatID: "nested"}},
				{map[string]any{tokenKey: "old-format", chatKey: "other"}, TelegramSettings{BotToken: "old-format", ChatID: "other"}},
				{map[string]any{"telegram": map[string]any{"clear_bot_token": true, "chat_id": ""}, tokenKey: "legacy", chatKey: "legacy"}, TelegramSettings{}},
			} {
				before, _ := json.Marshal(tc.patch)
				if _, err := cfg.Update(tc.patch); err != nil {
					t.Fatal(err)
				}
				after, _ := json.Marshal(tc.patch)
				if !bytes.Equal(before, after) {
					t.Fatal("mutated patch")
				}
				reloaded, err := Load(cfg.path)
				if err != nil {
					t.Fatal(err)
				}
				for _, current := range []*Config{cfg, reloaded} {
					if got := current.TelegramSettings(); got != tc.want {
						t.Fatalf("%s/%s: got %+v want %+v", tokenKey, chatKey, got, tc.want)
					}
					for _, key := range []string{tokenKey, chatKey} {
						if _, exists := current.raw[key]; exists {
							t.Fatalf("legacy field %s persisted", key)
						}
					}
				}
			}
		}
	}
}

func TestPublicSettingsIsolateYAMLMaps(t *testing.T) {
	cfg := loadTestConfig(t, "api-key: test\ncustom: {1: initial, 2: [{nested: {3: original}}]}\n")
	nested := func(m map[any]any) map[any]any {
		return m[2].([]any)[0].(map[string]any)["nested"].(map[any]any)
	}
	updated, err := cfg.Update(map[string]any{"base_url": "updated"})
	if err != nil {
		t.Fatal(err)
	}
	for _, public := range []map[string]any{updated, cfg.Public()} {
		custom := public["custom"].(map[any]any)
		custom[1] = "changed"
		nested(custom)[3] = "changed"
	}
	if _, err := cfg.Update(map[string]any{"proxy": "next"}); err != nil {
		t.Fatal(err)
	}
	reloaded, err := Load(cfg.path)
	if err != nil {
		t.Fatal(err)
	}
	for _, current := range []*Config{cfg, reloaded} {
		got := current.Public()["custom"].(map[any]any)
		if got[1] != "initial" || nested(got)[3] != "original" {
			t.Fatalf("public mutation persisted: %v", got)
		}
	}
}

func TestPartialSettingsMatchReload(t *testing.T) {
	cfg := settingsFixture(t)
	prop := func(n uint16, enabled bool, exact bool) bool {
		mode := "FuZzY"
		if exact {
			mode = " ExAct "
		}
		patch := map[string]any{
			"image_account_retries": int(n), "sensitive_word_match_mode": mode,
			"sensitive_words": []string{" Test ", "test", " 猫 ", " "},
			"telegram":        map[string]any{"chat_id": float64(-int(n)), "bot_token": " "},
			"ai_review":       map[string]any{"enabled": enabled, "api_key": ""},
		}
		before, _ := json.Marshal(patch)
		public, err := cfg.Update(patch)
		if err != nil {
			t.Fatal(err)
		}
		after, _ := json.Marshal(patch)
		reloaded, err := Load(cfg.path)
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := json.Marshal(public)
		if bytes.Contains(raw, []byte("secret-")) {
			t.Fatal("public settings exposed a secret")
		}
		return bytes.Equal(before, after) && reflect.DeepEqual(public, reloaded.Public()) &&
			cfg.Image == reloaded.Image && cfg.Account == reloaded.Account && cfg.Cache == reloaded.Cache &&
			cfg.DefaultModel == reloaded.DefaultModel && cfg.ThinkingEffort == reloaded.ThinkingEffort &&
			cfg.Image.AccountRetries == int(n) && cfg.Image.Storage.WebDAVPassword == "secret-store" &&
			cfg.Telegram.BotToken == "secret-telegram" && cfg.AIReview.APIKey == "secret-model" &&
			cfg.AIReview.Enabled == enabled && !cfg.AIReview.FailOpen &&
			cfg.MatchSensitiveWord("TEST") == "Test" && (cfg.MatchSensitiveWord("Test猫") == "") == exact
	}
	if err := quick.Check(prop, &quick.Config{MaxCount: 24}); err != nil {
		t.Fatal(err)
	}
}

func TestRejectedSettingsLeaveStateUnchanged(t *testing.T) {
	cfg := settingsFixture(t)
	original, err := os.ReadFile(cfg.path)
	if err != nil {
		t.Fatal(err)
	}
	before := cfg.Public()
	for _, field := range []string{"image_account_retries", "max_upload_mb", "refresh_account_interval_minute", "sensitive_words"} {
		if _, err := cfg.Update(map[string]any{field: map[string]any{"invalid": true}, "proxy": "should-not-stick"}); err == nil {
			t.Fatal(field)
		}
		data, err := os.ReadFile(cfg.path)
		if err != nil || !bytes.Equal(data, original) || !reflect.DeepEqual(before, cfg.Public()) {
			t.Fatalf("failed %s update changed stored or public settings", field)
		}
	}
	path := cfg.path
	cfg.path = t.TempDir()
	if _, err := cfg.Update(map[string]any{"proxy": "write-failure"}); err == nil {
		t.Fatal("expected write error")
	}
	cfg.path = path
	if _, err := cfg.Update(map[string]any{"base_url": "next"}); err != nil || cfg.Proxy != "" {
		t.Fatalf("failed update survived: %v", err)
	}
}

func TestSensitiveWordOrder(t *testing.T) {
	prop := func(data []byte, match uint8) bool {
		words := []string{"", "   ", " CAT ", "Cat", "猫", "İ", "i", "犬", "Cat猫", "  犬猫 ", "K", "K"}
		var list []string
		for _, n := range data {
			list = append(list, words[int(n)%len(words)])
		}
		prompt := words[int(match)%len(words)]
		p := strings.ToLower(strings.TrimSpace(prompt))
		for _, mode := range []string{"exact", "fuzzy"} {
			want := ""
			for _, w := range list {
				key := strings.ToLower(strings.TrimSpace(w))
				if key != "" && (p == key || mode == "fuzzy" && strings.Contains(p, key)) {
					want = strings.TrimSpace(w)
					break
				}
			}
			cfg := Config{SensitiveWords: list, SensitiveWordsEnabled: true, SensitiveWordMatchMode: mode}
			cfg.prepareSensitiveWords()
			if MatchSensitiveWord(prompt, list, mode) != want || cfg.MatchSensitiveWord(prompt) != want {
				return false
			}
		}
		return true
	}
	if err := quick.Check(prop, &quick.Config{MaxCount: 500}); err != nil {
		t.Fatal(err)
	}
}

func TestSecretUpdates(t *testing.T) {
	for _, clear := range []bool{false, true} {
		for _, input := range []string{"", "  ", " replacement "} {
			cfg := settingsFixture(t)
			pub := cfg.Public()
			patch := map[string]any{
				"telegram":      map[string]any{"bot_token": input, "clear_bot_token": clear},
				"ai_review":     map[string]any{"api_key": input, "clear_api_key": clear},
				"image_storage": pub["image_storage"], "proxy_runtime": pub["proxy_runtime"],
			}
			before, _ := json.Marshal(patch)
			response, err := cfg.Update(patch)
			if err != nil {
				t.Fatal(err)
			}
			after, _ := json.Marshal(patch)
			if !bytes.Equal(before, after) {
				t.Fatal("credential fields mutated caller's patch")
			}
			public, _ := json.Marshal(response)
			if bytes.Contains(public, []byte("secret-")) || bytes.Contains(public, []byte("replacement")) {
				t.Fatal("secret in public configuration")
			}
			wantBot, wantKey := "secret-telegram", "secret-model"
			if text := strings.TrimSpace(input); text != "" {
				wantBot, wantKey = text, text
			}
			if clear {
				wantBot, wantKey = "", ""
			}
			if cfg.Telegram.BotToken != wantBot || cfg.AIReview.APIKey != wantKey || cfg.Image.Storage.WebDAVPassword != "secret-store" || cfg.ProxyRuntime.Clearance.CFCookies != "secret-jar" || cfg.ProxyRuntime.Clearance.CFClearance != "secret-cookie" {
				t.Fatal("unexpected credential change")
			}
			response["proxy_runtime"].(map[string]any)["clearance"] = nil
			if !reflect.DeepEqual(cfg.Public()["proxy_runtime"], pub["proxy_runtime"]) {
				t.Fatal("caller changed live settings")
			}
		}
	}
}

func TestConcurrentSettingsSnapshots(t *testing.T) {
	cfg := settingsFixture(t)
	var readers sync.WaitGroup
	done := make(chan struct{})
	defer readers.Wait()
	defer close(done)
	for range 4 {
		readers.Go(func() {
			for {
				select {
				case <-done:
					return
				default:
					view := cfg.Snapshot()
					if view.BaseURL != view.Proxy {
						t.Error("mixed configuration versions")
						return
					}
					if got := cfg.MatchSensitiveWord("needle"); got != "" && got != "Needle" {
						t.Error("unexpected match")
						return
					}
					pub := cfg.Public()
					if pub["base_url"] != pub["proxy"] {
						t.Error("mixed public settings")
						return
					}
				}
			}
		})
	}
	for i := range 20 {
		value := fmt.Sprint(i)
		if _, err := cfg.Update(map[string]any{"base_url": value, "proxy": value, "sensitive_words": []string{"Needle"}, "sensitive_words_enabled": i%2 == 0, "sensitive_word_match_mode": "exact"}); err != nil {
			t.Fatal(err)
		}
	}
}

func TestErrStrNilAndNonNil(t *testing.T) {
	if got := ErrStr(nil); got != "" {
		t.Fatalf("ErrStr(nil) = %q, want empty string", got)
	}
	if got := ErrStr(errors.New("boom")); got != "boom" {
		t.Fatalf("ErrStr(boom) = %q, want boom", got)
	}
}
