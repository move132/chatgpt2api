package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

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
