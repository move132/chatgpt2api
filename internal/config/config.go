package config

import (
	"errors"
	"fmt"
	"maps"
	"net/netip"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"gopkg.in/yaml.v3"
)

type Config struct {
	APIKey                 string           `yaml:"api-key" json:"-"`
	DatabaseURL            string           `yaml:"-" json:"-"`
	BaseURL                string           `yaml:"base_url" json:"base_url"`
	Proxy                  string           `yaml:"proxy" json:"proxy"`
	SystemPrompt           string           `yaml:"global_system_prompt" json:"global_system_prompt"`
	DefaultModel           string           `yaml:"default_upstream_model_name" json:"default_upstream_model_name"`
	ThinkingEffort         string           `yaml:"default_thinking_effort" json:"default_thinking_effort"`
	ImageModelName         string           `yaml:"image_model_name" json:"image_model_name"`
	Telegram               TelegramSettings `yaml:"telegram" json:"telegram"`
	SensitiveWordsEnabled  bool             `yaml:"sensitive_words_enabled" json:"sensitive_words_enabled"`
	SensitiveWords         []string         `yaml:"sensitive_words" json:"sensitive_words"`
	SensitiveWordMatchMode string           `yaml:"sensitive_word_match_mode" json:"sensitive_word_match_mode"`
	AIReview               AIReviewSettings `yaml:"ai_review" json:"ai_review"`
	Account                AccountSettings  `yaml:"account" json:"account"`
	Image                  ImageSettings    `yaml:"image" json:"image"`
	ProxyRuntime           ProxyRuntime     `yaml:"proxy_runtime" json:"proxy_runtime"`
	Cache                  CacheSettings    `yaml:"chat_completion_cache" json:"chat_completion_cache"`
	MaxUploadMB            int64            `yaml:"max_upload_mb" json:"max_upload_mb"`
	Port                   string           `yaml:"-" json:"-"`
	Bind                   string           `yaml:"-" json:"-"`
	Version                string           `yaml:"-" json:"-"`
	path                   string
	raw                    map[string]any
	exactWords             map[string]string
	mu                     sync.RWMutex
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
	SchedulingMode         string       `yaml:"scheduling_mode" json:"scheduling_mode"`
	AccountDailyLimit      int          `yaml:"account_daily_limit" json:"account_daily_limit"`
	CleanupWebDAV          bool         `yaml:"cleanup_webdav" json:"cleanup_webdav"`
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
	cfg, err := decodeSettings(data)
	if err != nil {
		return nil, err
	}
	cfg.path = path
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

func decodeSettings(data []byte) (*Config, error) {
	cfg := &Config{
		DefaultModel: "auto", ThinkingEffort: "auto", MaxUploadMB: 50,
		Port: "3000", Version: "0.0.0", raw: map[string]any{},
		AIReview: AIReviewSettings{Scope: "image", FailOpen: true},
		Account:  AccountSettings{RefreshIntervalMinute: 5},
		Image: ImageSettings{
			RetentionDays: 30, PollTimeoutSeconds: 300, PollIntervalSeconds: 5, PollInitialWaitSeconds: 10,
			AccountConcurrency: 3, AccountRetries: 2, CodexModel: "gpt-6-luna", CodexImageModel: "gpt-image-2.6",
			MinFreeMB: 500, Storage: ImageStorage{Mode: "local", WebDAVRootPath: "chatgpt2api/images"},
		},
		Cache: CacheSettings{Enabled: true, TTLSeconds: 60, MaxEntries: 256, StreamCache: true, NormalizeMessages: true, DropAdjacentDuplicates: true},
	}
	if err := yaml.Unmarshal(data, cfg); err != nil {
		return nil, err
	}
	if err := yaml.Unmarshal(data, &cfg.raw); err != nil {
		return nil, err
	}
	if cfg.ImageModelName == "" {
		cfg.ImageModelName = defaultImageModelName
	}
	switch strings.ToLower(strings.TrimSpace(cfg.Image.SchedulingMode)) {
	case "", "static":
		cfg.Image.SchedulingMode = "static"
	case "dynamic":
		cfg.Image.SchedulingMode = "dynamic"
	default:
		return nil, errors.New("图片调度模式只支持 static 或 dynamic")
	}
	// yaml 解码为 int 时会截掉小数，避免 0.5 之类的值意外变成“不限制”。
	image, _ := cfg.raw["image"].(map[string]any)
	if value, ok := image["account_daily_limit"].(float64); cfg.Image.AccountDailyLimit < 0 || (ok && value != float64(cfg.Image.AccountDailyLimit)) {
		return nil, errors.New("单账号每日生图软上限应为非负整数")
	}
	cfg.Telegram = resolveTelegramSettings(cfg.Telegram, cfg.raw)
	cfg.prepareSensitiveWords()
	review := &cfg.AIReview
	review.BaseURL = strings.TrimSpace(review.BaseURL)
	review.Model = strings.TrimSpace(review.Model)
	review.APIKey = strings.TrimSpace(review.APIKey)
	review.Prompt = strings.TrimSpace(review.Prompt)
	review.Scope = normalizeAIReviewScope(review.Scope)
	return cfg, nil
}

func (c *Config) prepareSensitiveWords() {
	words := make([]string, 0, len(c.SensitiveWords))
	c.exactWords = make(map[string]string, len(c.SensitiveWords))
	for _, word := range c.SensitiveWords {
		word = strings.TrimSpace(word)
		key := strings.ToLower(word)
		if word != "" && c.exactWords[key] == "" {
			c.exactWords[key] = word
			words = append(words, word)
		}
	}
	c.SensitiveWords = words
	c.SensitiveWordMatchMode = NormalizeSensitiveWordMatchMode(c.SensitiveWordMatchMode)
	if _, explicit := c.raw["sensitive_words_enabled"]; !explicit {
		c.SensitiveWordsEnabled = len(words) > 0
	}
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
	prompt = strings.ToLower(strings.TrimSpace(prompt))
	if prompt == "" {
		return ""
	}
	exact := len(mode) > 0 && NormalizeSensitiveWordMatchMode(mode[0]) == SensitiveWordMatchExact
	for _, word := range words {
		word = strings.TrimSpace(word)
		lower := strings.ToLower(word)
		if lower != "" && (lower == prompt || !exact && strings.Contains(prompt, lower)) {
			return word
		}
	}
	return ""
}

func formatScalarString(value any) string {
	switch v := value.(type) {
	case nil:
		return ""
	case float64:
		return strconv.FormatFloat(v, 'f', -1, 64)
	default:
		return strings.TrimSpace(fmt.Sprint(v))
	}
}

func firstSetting(values ...any) string {
	for _, v := range values {
		if text := formatScalarString(v); text != "" {
			return text
		}
	}
	return ""
}

func resolveTelegramSettings(base TelegramSettings, raw map[string]any) TelegramSettings {
	result := TelegramSettings{
		BotToken: firstSetting(base.BotToken, raw["bot_token"], raw["telegram_bot_token"]),
		ChatID:   firstSetting(base.ChatID, raw["chat_id"], raw["telegram_chat_id"]),
	}
	if value := strings.TrimSpace(os.Getenv("TELEGRAM_BOT_TOKEN")); value != "" {
		result.BotToken = value
	}
	if value := strings.TrimSpace(os.Getenv("TELEGRAM_CHAT_ID")); value != "" {
		result.ChatID = value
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

// RuntimeSettings 只包含值类型。请求在同一次读取中取得相关字段，避免热更新时混用两版设置。
type RuntimeSettings struct {
	BaseURL, Proxy, SystemPrompt, DefaultModel, ThinkingEffort, ImageModelName string
	Account                                                                    AccountSettings
	Image                                                                      ImageSettings
	ProxyRuntime                                                               ProxyRuntime
	Cache                                                                      CacheSettings
	MaxUploadMB                                                                int64
}

func (c *Config) Snapshot() RuntimeSettings {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return RuntimeSettings{
		BaseURL: c.BaseURL, Proxy: c.Proxy, SystemPrompt: c.SystemPrompt, DefaultModel: c.DefaultModel,
		ThinkingEffort: c.ThinkingEffort, ImageModelName: c.ImageModelName, Account: c.Account,
		Image: c.Image, ProxyRuntime: c.ProxyRuntime, Cache: c.Cache, MaxUploadMB: c.MaxUploadMB,
	}
}

func (c CacheSettings) EnabledFor(stream bool) bool {
	return c.Enabled && c.TTLSeconds > 0 && (!stream || c.StreamCache)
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

func (c *Config) SensitiveWordMatchModeValue() string {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return NormalizeSensitiveWordMatchMode(c.SensitiveWordMatchMode)
}

func (c *Config) MatchSensitiveWord(prompt string) string {
	c.mu.RLock()
	enabled, mode, words, index := c.SensitiveWordsEnabled, c.SensitiveWordMatchMode, c.SensitiveWords, c.exactWords
	c.mu.RUnlock()
	if !enabled {
		return ""
	}
	if mode == SensitiveWordMatchExact && index != nil {
		return index[strings.ToLower(strings.TrimSpace(prompt))]
	}
	return MatchSensitiveWord(prompt, words, mode)
}

func section(value any) map[string]any {
	fields, _ := value.(map[string]any)
	result := make(map[string]any, len(fields))
	maps.Copy(result, fields)
	return result
}

func updatedSecret(current string, fields map[string]any, key string) string {
	if fields["clear_"+key] == true {
		return ""
	}
	return firstSetting(fields[key], current)
}

// 按字段合并本次提交的嵌套值、旧版别名和已保存值。环境变量只在加载时覆盖。
func patchTelegram(raw, patch map[string]any) {
	prev, _ := raw["telegram"].(map[string]any)
	fields, _ := patch["telegram"].(map[string]any)
	token := firstSetting(patch["bot_token"], patch["telegram_bot_token"], prev["bot_token"], raw["bot_token"], raw["telegram_bot_token"])
	chat := firstSetting(patch["chat_id"], patch["telegram_chat_id"], prev["chat_id"], raw["chat_id"], raw["telegram_chat_id"])
	if v, ok := fields["chat_id"]; ok {
		chat = formatScalarString(v)
	}
	raw["telegram"] = TelegramSettings{BotToken: updatedSecret(token, fields, "bot_token"), ChatID: chat}
	for _, key := range []string{"bot_token", "telegram_bot_token", "chat_id", "telegram_chat_id"} {
		delete(raw, key)
	}
}

func updateReview(review AIReviewSettings, fields map[string]any) AIReviewSettings {
	review.APIKey = updatedSecret(review.APIKey, fields, "api_key")
	for key, target := range map[string]*bool{"enabled": &review.Enabled, "review_images": &review.ReviewImages, "fail_open": &review.FailOpen} {
		if v, ok := fields[key].(bool); ok {
			*target = v
		}
	}
	for key, target := range map[string]*string{"base_url": &review.BaseURL, "model": &review.Model, "scope": &review.Scope} {
		if v, ok := fields[key]; ok {
			*target = formatScalarString(v)
		}
	}
	if v, ok := fields["prompt"]; ok {
		if prompt, valid := v.(string); valid || v == nil {
			review.Prompt = strings.TrimSpace(prompt)
		}
	}
	review.Scope = normalizeAIReviewScope(review.Scope)
	return review
}

// 只在副本上合并补丁。调用方和运行中的配置都不能看到未通过校验的值。
func (c *Config) patchedSettings(values map[string]any) map[string]any {
	raw := section(c.raw)
	image, account := section(raw["image"]), section(raw["account"])
	raw["image"], raw["account"] = image, account
	imageFields := map[string]string{"image_retention_days": "retention_days", "image_poll_timeout_secs": "poll_timeout_secs", "image_poll_interval_secs": "poll_interval_secs", "image_poll_initial_wait_secs": "poll_initial_wait_secs", "image_account_concurrency": "account_concurrency", "image_account_retries": "account_retries", "image_scheduling_mode": "scheduling_mode", "image_account_daily_limit": "account_daily_limit", "image_cleanup_webdav": "cleanup_webdav", "image_codex_model": "codex_model", "image_codex_image_model": "codex_image_model", "image_min_free_mb": "min_free_mb"}
	accountFields := map[string]string{"refresh_account_interval_minute": "refresh_interval_minute", "auto_remove_invalid_accounts": "auto_remove_invalid", "remove_conversation_after_result": "remove_conversation_after_result"}
	telegramChanged := false
	for key, value := range values {
		if field, ok := imageFields[key]; ok {
			image[field] = value
			continue
		}
		if field, ok := accountFields[key]; ok {
			account[field] = value
			continue
		}
		fields, _ := value.(map[string]any)
		switch key {
		case "api-key":
			continue
		case "telegram", "bot_token", "telegram_bot_token", "chat_id", "telegram_chat_id":
			telegramChanged = true
		case "ai_review":
			raw[key] = updateReview(c.AIReview, fields)
		case "sensitive_words_enabled":
			if enabled, ok := value.(bool); ok {
				raw[key] = enabled
			}
		case "sensitive_word_match_mode":
			raw[key] = NormalizeSensitiveWordMatchMode(formatScalarString(value))
		case "image_storage":
			if fields != nil {
				storage := section(fields)
				if storage["webdav_password"] == nil || storage["webdav_password"] == "" {
					storage["webdav_password"] = c.Image.Storage.WebDAVPassword
				}
				delete(storage, "has_webdav_password")
				value = storage
			}
			image["storage"] = value
		case "proxy_runtime":
			raw[key] = preserveClearance(c.raw[key], copySetting(value))
		default:
			raw[key] = value
		}
	}
	if telegramChanged {
		patchTelegram(raw, values)
	}
	return raw
}

func (c *Config) Update(values map[string]any) (map[string]any, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	data, err := yaml.Marshal(c.patchedSettings(values))
	if err != nil {
		return nil, err
	}
	current, err := decodeSettings(data)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(c.path, data, 0600); err != nil {
		return nil, err
	}
	c.raw = current.raw
	c.Proxy, c.BaseURL, c.SystemPrompt = current.Proxy, current.BaseURL, current.SystemPrompt
	c.DefaultModel, c.ThinkingEffort, c.ImageModelName = current.DefaultModel, current.ThinkingEffort, current.ImageModelName
	c.Account, c.Image, c.ProxyRuntime, c.Cache = current.Account, current.Image, current.ProxyRuntime, current.Cache
	c.Telegram, c.AIReview = current.Telegram, current.AIReview
	c.SensitiveWords, c.exactWords = current.SensitiveWords, current.exactWords
	c.SensitiveWordsEnabled, c.SensitiveWordMatchMode = current.SensitiveWordsEnabled, current.SensitiveWordMatchMode
	if current.MaxUploadMB > 0 {
		c.MaxUploadMB = current.MaxUploadMB
	}
	return c.publicLocked(), nil
}

func (c *Config) publicLocked() map[string]any {
	result := make(map[string]any, len(c.raw)+16)
	for key, value := range c.raw {
		switch key {
		case "api-key", "image", "account", "bot_token", "telegram_bot_token", "chat_id", "telegram_chat_id", "telegram", "ai_review", "sensitive_words":
			continue
		}
		result[key] = copySetting(value)
	}
	result["image_model_name"] = c.ImageModelName
	result["image_retention_days"] = c.Image.RetentionDays
	result["image_poll_timeout_secs"] = c.Image.PollTimeoutSeconds
	result["image_poll_interval_secs"] = c.Image.PollIntervalSeconds
	result["image_poll_initial_wait_secs"] = c.Image.PollInitialWaitSeconds
	result["image_account_concurrency"] = c.Image.AccountConcurrency
	result["image_account_retries"] = c.Image.AccountRetries
	result["image_scheduling_mode"] = c.Image.SchedulingMode
	result["image_account_daily_limit"] = c.Image.AccountDailyLimit
	result["image_cleanup_webdav"] = c.Image.CleanupWebDAV
	result["image_codex_model"] = c.Image.CodexModel
	result["image_codex_image_model"] = c.Image.CodexImageModel
	result["image_min_free_mb"] = c.Image.MinFreeMB
	result["refresh_account_interval_minute"] = c.Account.RefreshIntervalMinute
	result["auto_remove_invalid_accounts"] = c.Account.AutoRemoveInvalid
	result["remove_conversation_after_result"] = c.Account.RemoveConversation
	storage := c.Image.Storage
	result["image_storage"] = map[string]any{
		"enabled": storage.Enabled, "mode": storage.Mode, "webdav_url": storage.WebDAVURL,
		"webdav_username": storage.WebDAVUsername, "has_webdav_password": storage.WebDAVPassword != "",
		"webdav_root_path": storage.WebDAVRootPath, "public_base_url": storage.PublicBaseURL,
	}
	result["sensitive_words_enabled"] = c.SensitiveWordsEnabled
	result["sensitive_words"] = append([]string{}, c.SensitiveWords...)
	result["sensitive_word_match_mode"] = NormalizeSensitiveWordMatchMode(c.SensitiveWordMatchMode)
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

func copySettingMap[K comparable](src map[K]any) map[K]any {
	out := make(map[K]any, len(src))
	for key, item := range src {
		out[key] = copySetting(item)
	}
	return out
}

func copySetting(value any) any {
	switch v := value.(type) {
	case map[string]any:
		return copySettingMap(v)
	case map[any]any:
		return copySettingMap(v)
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			out[i] = copySetting(item)
		}
		return out
	default:
		return value
	}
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
