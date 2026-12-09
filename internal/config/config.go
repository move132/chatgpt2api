package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/netip"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"gopkg.in/yaml.v3"
)

type Config struct {
	APIKey         string           `yaml:"api-key" json:"-"`
	DatabaseURL    string           `yaml:"-" json:"-"`
	BaseURL        string           `yaml:"base_url" json:"base_url"`
	Proxy          string           `yaml:"proxy" json:"proxy"`
	SystemPrompt   string           `yaml:"global_system_prompt" json:"global_system_prompt"`
	DefaultModel   string           `yaml:"default_upstream_model_name" json:"default_upstream_model_name"`
	ThinkingEffort string           `yaml:"default_thinking_effort" json:"default_thinking_effort"`
	ImageModelName string           `yaml:"image_model_name" json:"image_model_name"`
	Telegram               TelegramSettings `yaml:"telegram" json:"telegram"`
	SensitiveWordsEnabled  bool             `yaml:"sensitive_words_enabled" json:"sensitive_words_enabled"`
	SensitiveWords         []string         `yaml:"sensitive_words" json:"sensitive_words"`
	SensitiveWordMatchMode string           `yaml:"sensitive_word_match_mode" json:"sensitive_word_match_mode"`
	AIReview               AIReviewSettings `yaml:"ai_review" json:"ai_review"`
	Account        AccountSettings  `yaml:"account" json:"account"`
	Image          ImageSettings    `yaml:"image" json:"image"`
	ProxyRuntime   ProxyRuntime     `yaml:"proxy_runtime" json:"proxy_runtime"`
	Cache          CacheSettings    `yaml:"chat_completion_cache" json:"chat_completion_cache"`
	MaxUploadMB    int64            `yaml:"max_upload_mb" json:"max_upload_mb"`
	Port           string           `yaml:"-" json:"-"`
	Bind           string           `yaml:"-" json:"-"`
	Version        string           `yaml:"-" json:"-"`
	path           string
	raw            map[string]any
	mu             sync.RWMutex
}

// 未配置对外生图模型名称时使用的名称
const defaultImageModelName = "gpt-image-2.6"

const (
	SensitiveWordMatchFuzzy = "fuzzy"
	SensitiveWordMatchExact = "exact"
)

type TelegramSettings struct {
	BotToken string `yaml:"bot_token" json:"-"`
	ChatID   string `yaml:"chat_id" json:"chat_id"`
}

type AIReviewSettings struct {
	Enabled      bool   `yaml:"enabled" json:"enabled"`
	BaseURL      string `yaml:"base_url" json:"base_url"`
	APIKey       string `yaml:"api_key" json:"-"`
	Model        string `yaml:"model" json:"model"`
	Prompt       string `yaml:"prompt" json:"prompt"`
	Scope        string `yaml:"scope" json:"scope"`
	ReviewImages bool   `yaml:"review_images" json:"review_images"`
	FailOpen     bool   `yaml:"fail_open" json:"fail_open"`
}

type AccountSettings struct {
	RefreshIntervalMinute int  `yaml:"refresh_interval_minute" json:"refresh_interval_minute"`
	AutoRemoveInvalid     bool `yaml:"auto_remove_invalid" json:"auto_remove_invalid"`
	RemoveConversation    bool `yaml:"remove_conversation_after_result" json:"remove_conversation_after_result"`
}

type ImageSettings struct {
	RetentionDays          int          `yaml:"retention_days" json:"retention_days"`
	PollTimeoutSeconds     int          `yaml:"poll_timeout_secs" json:"poll_timeout_secs"`
	PollIntervalSeconds    float64      `yaml:"poll_interval_secs" json:"poll_interval_secs"`
	PollInitialWaitSeconds float64      `yaml:"poll_initial_wait_secs" json:"poll_initial_wait_secs"`
	AccountConcurrency     int          `yaml:"account_concurrency" json:"account_concurrency"`
	AccountRetries         int          `yaml:"account_retries" json:"account_retries"`
	CodexModel             string       `yaml:"codex_model" json:"codex_model"`
	CodexImageModel        string       `yaml:"codex_image_model" json:"codex_image_model"`
	MinFreeMB              int          `yaml:"min_free_mb" json:"min_free_mb"`
	Storage                ImageStorage `yaml:"storage" json:"storage"`
}

type ImageStorage struct {
	Enabled        bool   `yaml:"enabled" json:"enabled"`
	Mode           string `yaml:"mode" json:"mode"`
	WebDAVURL      string `yaml:"webdav_url" json:"webdav_url"`
	WebDAVUsername string `yaml:"webdav_username" json:"webdav_username"`
	WebDAVPassword string `yaml:"webdav_password" json:"-"`
	WebDAVRootPath string `yaml:"webdav_root_path" json:"webdav_root_path"`
	PublicBaseURL  string `yaml:"public_base_url" json:"public_base_url"`
}

type ProxyRuntime struct {
	Enabled          bool              `yaml:"enabled" json:"enabled"`
	EgressMode       string            `yaml:"egress_mode" json:"egress_mode"`
	ProxyURL         string            `yaml:"proxy_url" json:"proxy_url"`
	ResourceProxyURL string            `yaml:"resource_proxy_url" json:"resource_proxy_url"`
	Clearance        ClearanceSettings `yaml:"clearance" json:"clearance"`
}

type ClearanceSettings struct {
	Mode            string `yaml:"mode" json:"mode"`
	CFCookies       string `yaml:"cf_cookies" json:"-"`
	CFClearance     string `yaml:"cf_clearance" json:"-"`
	UserAgent       string `yaml:"user_agent" json:"user_agent"`
	FlareSolverrURL string `yaml:"flaresolverr_url" json:"flaresolverr_url"`
	TimeoutSeconds  int    `yaml:"timeout_sec" json:"timeout_sec"`
	RefreshInterval int    `yaml:"refresh_interval" json:"refresh_interval"`
}

type CacheSettings struct {
	Enabled                bool `yaml:"enabled" json:"enabled"`
	TTLSeconds             int  `yaml:"ttl_seconds" json:"ttl_seconds"`
	MaxEntries             int  `yaml:"max_entries" json:"max_entries"`
	StreamCache            bool `yaml:"stream_cache" json:"stream_cache"`
	NormalizeMessages      bool `yaml:"normalize_messages" json:"normalize_messages"`
	DropAdjacentDuplicates bool `yaml:"drop_adjacent_duplicates" json:"drop_adjacent_duplicates"`
	DropAssistantHistory   bool `yaml:"drop_assistant_history" json:"drop_assistant_history"`
}

func Load(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	cfg := &Config{DefaultModel: "auto", ThinkingEffort: "auto", MaxUploadMB: 50, Port: "3000", Version: "0.0.0", path: path, raw: map[string]any{}, SensitiveWords: []string{}, SensitiveWordMatchMode: SensitiveWordMatchFuzzy, AIReview: AIReviewSettings{Scope: "image", FailOpen: true}, Account: AccountSettings{RefreshIntervalMinute: 5, AutoRemoveInvalid: false}, Image: ImageSettings{RetentionDays: 30, PollTimeoutSeconds: 300, PollIntervalSeconds: 5, PollInitialWaitSeconds: 10, AccountConcurrency: 3, AccountRetries: 2, CodexModel: "gpt-6-luna", CodexImageModel: "gpt-image-2.6", MinFreeMB: 500, Storage: ImageStorage{Mode: "local", WebDAVRootPath: "chatgpt2api/images"}}, Cache: CacheSettings{Enabled: true, TTLSeconds: 60, MaxEntries: 256, StreamCache: true, NormalizeMessages: true, DropAdjacentDuplicates: true}}
	if len(data) > 0 {
		if err := yaml.Unmarshal(data, cfg); err != nil {
			return nil, err
		}
		if err := yaml.Unmarshal(data, &cfg.raw); err != nil {
			return nil, err
		}
	}
	if cfg.ImageModelName == "" {
		cfg.ImageModelName = defaultImageModelName
	}
	cfg.Telegram = resolveTelegramSettings(cfg.Telegram, cfg.raw)
	cfg.SensitiveWords = normalizeSensitiveWords(cfg.SensitiveWords)
	cfg.SensitiveWordsEnabled = resolveSensitiveWordsEnabled(cfg.SensitiveWordsEnabled, cfg.SensitiveWords, cfg.raw)
	cfg.SensitiveWordMatchMode = NormalizeSensitiveWordMatchMode(cfg.SensitiveWordMatchMode)
	cfg.AIReview = resolveAIReviewSettings(cfg.AIReview, cfg.raw)
	cfg.DatabaseURL = os.Getenv("DATABASE_URL")
	if cfg.DatabaseURL == "" {
		cfg.DatabaseURL = "sqlite:///" + filepath.Join("data", "chatgpt2api.db")
	}
	if value := os.Getenv("CHATGPT2API_AUTH_KEY"); value != "" {
		cfg.APIKey = value
	}
	if value := os.Getenv("PORT"); value != "" {
		cfg.Port = value
	}
	// 监听地址。默认空 = 监听全部网卡(0.0.0.0)，与历史行为一致。
	// 需要收紧到回环时设 BIND_ADDR=127.0.0.1；端口仍由 PORT 决定，不要写进 BIND_ADDR。
	if value := strings.TrimSpace(os.Getenv("BIND_ADDR")); value != "" {
		if err := validateBind(value); err != nil {
			return nil, err
		}
		cfg.Bind = value
	}
	if data, err := os.ReadFile("VERSION"); err == nil && strings.TrimSpace(string(data)) != "" {
		cfg.Version = strings.TrimSpace(string(data))
	}
	if cfg.APIKey == "" {
		return nil, errors.New("请先在 config.yaml 或 CHATGPT2API_AUTH_KEY 中设置管理员密钥")
	}
	return cfg, nil
}

func normalizeSensitiveWords(words []string) []string {
	seen := make(map[string]struct{}, len(words))
	result := make([]string, 0, len(words))
	for _, word := range words {
		word = strings.TrimSpace(word)
		if word == "" {
			continue
		}
		key := strings.ToLower(word)
		if _, ok := seen[key]; ok {
			continue
		}
		seen[key] = struct{}{}
		result = append(result, word)
	}
	return result
}

func resolveSensitiveWordsEnabled(base bool, words []string, raw map[string]any) bool {
	if raw != nil {
		if _, exists := raw["sensitive_words_enabled"]; exists {
			return base
		}
	}
	return len(words) > 0
}

func NormalizeSensitiveWordMatchMode(mode string) string {
	switch strings.ToLower(strings.TrimSpace(mode)) {
	case SensitiveWordMatchExact:
		return SensitiveWordMatchExact
	default:
		return SensitiveWordMatchFuzzy
	}
}

func MatchSensitiveWord(prompt string, words []string, mode ...string) string {
	prompt = strings.TrimSpace(prompt)
	if prompt == "" {
		return ""
	}
	matchMode := SensitiveWordMatchFuzzy
	if len(mode) > 0 {
		matchMode = NormalizeSensitiveWordMatchMode(mode[0])
	}
	lowerPrompt := strings.ToLower(prompt)
	for _, word := range normalizeSensitiveWords(words) {
		lowerWord := strings.ToLower(word)
		if matchMode == SensitiveWordMatchExact {
			if lowerPrompt == lowerWord {
				return word
			}
			continue
		}
		if strings.Contains(lowerPrompt, lowerWord) {
			return word
		}
	}
	return ""
}

func formatScalarString(value any) string {
	switch v := value.(type) {
	case nil:
		return ""
	case string:
		return strings.TrimSpace(v)
	case json.Number:
		return strings.TrimSpace(v.String())
	case int:
		return strconv.Itoa(v)
	case int64:
		return strconv.FormatInt(v, 10)
	case uint64:
		return strconv.FormatUint(v, 10)
	case float64:
		if math.Trunc(v) == v && !math.IsInf(v, 0) && !math.IsNaN(v) {
			return strconv.FormatInt(int64(v), 10)
		}
		return strings.TrimSpace(strconv.FormatFloat(v, 'f', -1, 64))
	default:
		return strings.TrimSpace(fmt.Sprint(v))
	}
}

func resolveTelegramSettings(base TelegramSettings, raw map[string]any) TelegramSettings {
	result := TelegramSettings{
		BotToken: strings.TrimSpace(base.BotToken),
		ChatID:   strings.TrimSpace(base.ChatID),
	}
	if result.BotToken == "" {
		for _, key := range []string{"bot_token", "telegram_bot_token"} {
			if value := formatScalarString(raw[key]); value != "" {
				result.BotToken = value
				break
			}
		}
	}
	if result.ChatID == "" {
		for _, key := range []string{"chat_id", "telegram_chat_id"} {
			if value := formatScalarString(raw[key]); value != "" {
				result.ChatID = value
				break
			}
		}
	}
	if value := strings.TrimSpace(os.Getenv("TELEGRAM_BOT_TOKEN")); value != "" {
		result.BotToken = value
	}
	if value := strings.TrimSpace(os.Getenv("TELEGRAM_CHAT_ID")); value != "" {
		result.ChatID = value
	}
	return result
}

func resolveAIReviewSettings(base AIReviewSettings, raw map[string]any) AIReviewSettings {
	result := AIReviewSettings{
		Enabled:      base.Enabled,
		BaseURL:      strings.TrimSpace(base.BaseURL),
		APIKey:       strings.TrimSpace(base.APIKey),
		Model:        strings.TrimSpace(base.Model),
		Prompt:       strings.TrimSpace(base.Prompt),
		Scope:        normalizeAIReviewScope(base.Scope),
		ReviewImages: base.ReviewImages,
		FailOpen:     base.FailOpen,
	}
	section, _ := raw["ai_review"].(map[string]any)
	if section == nil {
		result.FailOpen = true
		return result
	}
	if _, exists := section["fail_open"]; !exists {
		result.FailOpen = true
	}
	return result
}

func normalizeAIReviewScope(scope string) string {
	switch strings.ToLower(strings.TrimSpace(scope)) {
	case "all":
		return "all"
	default:
		return "image"
	}
}

func (c *Config) AIReviewSettings() AIReviewSettings {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.AIReview
}

// validateBind 只接受裸的监听地址（IP 或主机名），端口必须通过 PORT 配置。
// 否则 net.JoinHostPort 会把 "127.0.0.1:8080" 当成主机名，启动时只报难以理解的解析错误。
func validateBind(value string) error {
	if _, err := netip.ParseAddr(value); err == nil {
		return nil
	}
	if strings.ContainsAny(value, ":/[]") {
		return fmt.Errorf("BIND_ADDR 只填写监听地址（IP 或主机名），不要包含端口或方括号；端口请用 PORT 配置：%q", value)
	}
	if strings.ContainsAny(value, " \t\r\n%") {
		return fmt.Errorf("BIND_ADDR 不是合法的监听地址：%q", value)
	}
	return nil
}

func (c *Config) Public() map[string]any {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.publicLocked()
}

func (c *Config) TelegramSettings() TelegramSettings {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.Telegram
}

func (c *Config) SensitiveWordList() []string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return append([]string(nil), c.SensitiveWords...)
}

func (c *Config) SensitiveWordMatchModeValue() string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return NormalizeSensitiveWordMatchMode(c.SensitiveWordMatchMode)
}

func (c *Config) SensitiveWordsEnabledValue() bool {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.SensitiveWordsEnabled
}

func (c *Config) MatchSensitiveWord(prompt string) string {
	c.mu.RLock()
	enabled := c.SensitiveWordsEnabled
	words := append([]string(nil), c.SensitiveWords...)
	mode := c.SensitiveWordMatchMode
	c.mu.RUnlock()
	if !enabled {
		return ""
	}
	return MatchSensitiveWord(prompt, words, mode)
}

func (c *Config) Update(values map[string]any) (map[string]any, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	image, _ := c.raw["image"].(map[string]any)
	if image == nil {
		image = map[string]any{}
	}
	account, _ := c.raw["account"].(map[string]any)
	if account == nil {
		account = map[string]any{}
	}
	imageFields := map[string]string{"image_retention_days": "retention_days", "image_poll_timeout_secs": "poll_timeout_secs", "image_poll_interval_secs": "poll_interval_secs", "image_poll_initial_wait_secs": "poll_initial_wait_secs", "image_account_concurrency": "account_concurrency", "image_account_retries": "account_retries", "image_codex_model": "codex_model", "image_codex_image_model": "codex_image_model", "image_min_free_mb": "min_free_mb"}
	accountFields := map[string]string{"refresh_account_interval_minute": "refresh_interval_minute", "auto_remove_invalid_accounts": "auto_remove_invalid", "remove_conversation_after_result": "remove_conversation_after_result"}
	for field, key := range imageFields {
		if value, ok := values[field]; ok {
			image[key] = value
			delete(values, field)
		}
	}
	for field, key := range accountFields {
		if value, ok := values[field]; ok {
			account[key] = value
			delete(values, field)
		}
	}
	if value, ok := values["telegram"]; ok {
		previous, _ := c.raw["telegram"].(map[string]any)
		incoming, _ := value.(map[string]any)
		next := map[string]any{}
		if prevToken := formatScalarString(previous["bot_token"]); prevToken != "" {
			next["bot_token"] = prevToken
		} else {
			next["bot_token"] = ""
			for _, key := range []string{"bot_token", "telegram_bot_token"} {
				if legacy := formatScalarString(c.raw[key]); legacy != "" {
					next["bot_token"] = legacy
					break
				}
			}
		}
		if prevChatID := formatScalarString(previous["chat_id"]); prevChatID != "" {
			next["chat_id"] = prevChatID
		} else {
			next["chat_id"] = ""
			for _, key := range []string{"chat_id", "telegram_chat_id"} {
				if legacy := formatScalarString(c.raw[key]); legacy != "" {
					next["chat_id"] = legacy
					break
				}
			}
		}
		if incoming != nil {
			if clearToken, _ := incoming["clear_bot_token"].(bool); clearToken {
				next["bot_token"] = ""
			} else if rawToken, exists := incoming["bot_token"]; exists && rawToken != nil {
				if token := formatScalarString(rawToken); token != "" {
					next["bot_token"] = token
				}
			}
			if rawChatID, exists := incoming["chat_id"]; exists {
				next["chat_id"] = formatScalarString(rawChatID)
			}
		}
		c.raw["telegram"] = next
		delete(c.raw, "bot_token")
		delete(c.raw, "telegram_bot_token")
		delete(c.raw, "chat_id")
		delete(c.raw, "telegram_chat_id")
		delete(values, "telegram")
	}
	if value, ok := values["sensitive_words_enabled"]; ok {
		if enabled, ok := value.(bool); ok {
			c.raw["sensitive_words_enabled"] = enabled
		}
		delete(values, "sensitive_words_enabled")
	}
	if value, ok := values["sensitive_word_match_mode"]; ok {
		c.raw["sensitive_word_match_mode"] = NormalizeSensitiveWordMatchMode(formatScalarString(value))
		delete(values, "sensitive_word_match_mode")
	}
	if value, ok := values["ai_review"]; ok {
		previous, _ := c.raw["ai_review"].(map[string]any)
		incoming, _ := value.(map[string]any)
		next := map[string]any{
			"enabled":       false,
			"base_url":      "",
			"api_key":       "",
			"model":         "",
			"prompt":        "",
			"scope":         "image",
			"review_images": false,
			"fail_open":     true,
		}
		if previous != nil {
			if enabled, ok := previous["enabled"].(bool); ok {
				next["enabled"] = enabled
			}
			if baseURL := formatScalarString(previous["base_url"]); baseURL != "" {
				next["base_url"] = baseURL
			}
			if apiKey := formatScalarString(previous["api_key"]); apiKey != "" {
				next["api_key"] = apiKey
			}
			if model := formatScalarString(previous["model"]); model != "" {
				next["model"] = model
			}
			if prompt, ok := previous["prompt"].(string); ok {
				next["prompt"] = strings.TrimSpace(prompt)
			}
			if scope := formatScalarString(previous["scope"]); scope != "" {
				next["scope"] = normalizeAIReviewScope(scope)
			}
			if reviewImages, ok := previous["review_images"].(bool); ok {
				next["review_images"] = reviewImages
			}
			if failOpen, ok := previous["fail_open"].(bool); ok {
				next["fail_open"] = failOpen
			}
		}
		if incoming != nil {
			if enabled, exists := incoming["enabled"]; exists {
				if v, ok := enabled.(bool); ok {
					next["enabled"] = v
				}
			}
			if baseURL, exists := incoming["base_url"]; exists {
				next["base_url"] = formatScalarString(baseURL)
			}
			if clearKey, _ := incoming["clear_api_key"].(bool); clearKey {
				next["api_key"] = ""
			} else if rawKey, exists := incoming["api_key"]; exists && rawKey != nil {
				if apiKey := formatScalarString(rawKey); apiKey != "" {
					next["api_key"] = apiKey
				}
			}
			if model, exists := incoming["model"]; exists {
				next["model"] = formatScalarString(model)
			}
			if prompt, exists := incoming["prompt"]; exists {
				if v, ok := prompt.(string); ok {
					next["prompt"] = strings.TrimSpace(v)
				} else if prompt == nil {
					next["prompt"] = ""
				}
			}
			if scope, exists := incoming["scope"]; exists {
				next["scope"] = normalizeAIReviewScope(formatScalarString(scope))
			}
			if reviewImages, exists := incoming["review_images"]; exists {
				if v, ok := reviewImages.(bool); ok {
					next["review_images"] = v
				}
			}
			if failOpen, exists := incoming["fail_open"]; exists {
				if v, ok := failOpen.(bool); ok {
					next["fail_open"] = v
				}
			}
		}
		c.raw["ai_review"] = next
		delete(values, "ai_review")
	}
	if value, ok := values["image_storage"]; ok {
		if storage, ok := value.(map[string]any); ok {
			previous, _ := image["storage"].(map[string]any)
			if storage["webdav_password"] == nil || storage["webdav_password"] == "" {
				storage["webdav_password"] = previous["webdav_password"]
			}
			delete(storage, "has_webdav_password")
		}
		image["storage"] = value
		delete(values, "image_storage")
	}
	c.raw["image"], c.raw["account"] = image, account
	for key, value := range values {
		if key != "api-key" {
			if key == "proxy_runtime" {
				value = preserveClearance(c.raw[key], value)
			}
			c.raw[key] = value
		}
	}
	data, err := yaml.Marshal(c.raw)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(c.path, data, 0600); err != nil {
		return nil, err
	}
	var current Config
	if err := yaml.Unmarshal(data, &current); err != nil {
		return nil, err
	}
	c.Proxy, c.BaseURL, c.SystemPrompt, c.DefaultModel, c.ThinkingEffort, c.Account, c.Image, c.ProxyRuntime, c.Cache = current.Proxy, current.BaseURL, current.SystemPrompt, current.DefaultModel, current.ThinkingEffort, current.Account, current.Image, current.ProxyRuntime, current.Cache
	c.ImageModelName = current.ImageModelName
	c.Telegram = resolveTelegramSettings(current.Telegram, c.raw)
	c.SensitiveWords = normalizeSensitiveWords(current.SensitiveWords)
	c.SensitiveWordsEnabled = resolveSensitiveWordsEnabled(current.SensitiveWordsEnabled, c.SensitiveWords, c.raw)
	c.SensitiveWordMatchMode = NormalizeSensitiveWordMatchMode(current.SensitiveWordMatchMode)
	c.AIReview = resolveAIReviewSettings(current.AIReview, c.raw)
	if current.MaxUploadMB > 0 {
		c.MaxUploadMB = current.MaxUploadMB
	}
	if c.ImageModelName == "" {
		c.ImageModelName = defaultImageModelName
	}
	return c.publicLocked(), nil
}

func (c *Config) publicLocked() map[string]any {
	result := publicCopy(c.raw)
	delete(result, "image")
	delete(result, "account")
	result["image_model_name"] = c.ImageModelName
	result["image_retention_days"] = c.Image.RetentionDays
	result["image_poll_timeout_secs"] = c.Image.PollTimeoutSeconds
	result["image_poll_interval_secs"] = c.Image.PollIntervalSeconds
	result["image_poll_initial_wait_secs"] = c.Image.PollInitialWaitSeconds
	result["image_account_concurrency"] = c.Image.AccountConcurrency
	result["image_account_retries"] = c.Image.AccountRetries
	result["image_codex_model"] = c.Image.CodexModel
	result["image_codex_image_model"] = c.Image.CodexImageModel
	result["image_min_free_mb"] = c.Image.MinFreeMB
	result["refresh_account_interval_minute"] = c.Account.RefreshIntervalMinute
	result["auto_remove_invalid_accounts"] = c.Account.AutoRemoveInvalid
	result["remove_conversation_after_result"] = c.Account.RemoveConversation
	storage := map[string]any{}
	data, _ := yaml.Marshal(c.Image.Storage)
	yaml.Unmarshal(data, &storage)
	storage["has_webdav_password"] = c.Image.Storage.WebDAVPassword != ""
	delete(storage, "webdav_password")
	result["image_storage"] = storage
	result["sensitive_words_enabled"] = c.SensitiveWordsEnabled
	result["sensitive_words"] = append([]string{}, c.SensitiveWords...)
	result["sensitive_word_match_mode"] = NormalizeSensitiveWordMatchMode(c.SensitiveWordMatchMode)
	delete(result, "bot_token")
	delete(result, "telegram_bot_token")
	delete(result, "chat_id")
	delete(result, "telegram_chat_id")
	result["telegram"] = map[string]any{
		"chat_id":       c.Telegram.ChatID,
		"has_bot_token": c.Telegram.BotToken != "",
	}
	result["ai_review"] = map[string]any{
		"enabled":       c.AIReview.Enabled,
		"base_url":      c.AIReview.BaseURL,
		"has_api_key":   c.AIReview.APIKey != "",
		"model":         c.AIReview.Model,
		"prompt":        c.AIReview.Prompt,
		"scope":         c.AIReview.Scope,
		"review_images": c.AIReview.ReviewImages,
		"fail_open":     c.AIReview.FailOpen,
	}
	maskSecrets(result)
	return result
}
func publicCopy(values map[string]any) map[string]any {
	data, _ := yaml.Marshal(values)
	result := map[string]any{}
	yaml.Unmarshal(data, &result)
	delete(result, "api-key")
	return result
}
func maskSecrets(values map[string]any) {
	if runtime, ok := values["proxy_runtime"].(map[string]any); ok {
		if clearance, ok := runtime["clearance"].(map[string]any); ok {
			cookies, _ := clearance["cf_cookies"].(string)
			token, _ := clearance["cf_clearance"].(string)
			clearance["has_cf_cookies"] = cookies != ""
			clearance["has_cf_clearance"] = token != ""
			delete(clearance, "cf_cookies")
			delete(clearance, "cf_clearance")
		}
	}
}
func preserveClearance(current any, incoming any) any {
	next, ok := incoming.(map[string]any)
	if !ok {
		return incoming
	}
	previous, _ := current.(map[string]any)
	previousClearance, _ := previous["clearance"].(map[string]any)
	clearance, _ := next["clearance"].(map[string]any)
	if clearance == nil {
		return incoming
	}
	if clearance["has_cf_cookies"] == true && clearance["cf_cookies"] == nil {
		clearance["cf_cookies"] = previousClearance["cf_cookies"]
	}
	if clearance["has_cf_clearance"] == true && clearance["cf_clearance"] == nil {
		clearance["cf_clearance"] = previousClearance["cf_clearance"]
	}
	delete(clearance, "has_cf_cookies")
	delete(clearance, "has_cf_clearance")
	return next
}
