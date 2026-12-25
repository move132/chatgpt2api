package config

import (
	"cmp"
	"errors"
	"fmt"
	"gopkg.in/yaml.v3"
	"maps"
	"net/netip"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
)

const defaultImageModelName, SensitiveWordMatchFuzzy, SensitiveWordMatchExact = "gpt-image-2.6", "fuzzy", "exact"

var (
	imageAliases = map[string]string{"image_retention_days": "retention_days", "image_poll_timeout_secs": "poll_timeout_secs", "image_poll_interval_secs": "poll_interval_secs", "image_poll_initial_wait_secs": "poll_initial_wait_secs", "image_account_concurrency": "account_concurrency", "image_account_retries": "account_retries", "image_scheduling_mode": "scheduling_mode", "image_account_daily_limit": "account_daily_limit", "image_cleanup_webdav": "cleanup_webdav", "image_codex_model": "codex_model", "image_codex_image_model": "codex_image_model", "image_min_free_mb": "min_free_mb"}
	accAliases   = map[string]string{"refresh_account_interval_minute": "refresh_interval_minute", "auto_remove_invalid_accounts": "auto_remove_invalid", "remove_conversation_after_result": "remove_conversation_after_result"}
)

type (
	M        = map[string]any
	F        = []func()
	wordPair struct{ lower, raw string }
	Config   struct {
		APIKey                           string `yaml:"api-key"`
		BaseURL                          string `yaml:"base_url"`
		Proxy, path                      string
		SystemPrompt                     string `yaml:"global_system_prompt"`
		DefaultModel                     string `yaml:"default_upstream_model_name"`
		ThinkingEffort                   string `yaml:"default_thinking_effort"`
		ImageModelName                   string `yaml:"image_model_name"`
		Telegram                         TelegramSettings
		SensitiveWordsEnabled            bool             `yaml:"sensitive_words_enabled"`
		SensitiveWords                   []string         `yaml:"sensitive_words"`
		SensitiveWordMatchMode           string           `yaml:"sensitive_word_match_mode"`
		AIReview                         AIReviewSettings `yaml:"ai_review"`
		Account                          AccountSettings
		Image                            ImageSettings
		ProxyRuntime                     ProxyRuntime  `yaml:"proxy_runtime"`
		Cache                            CacheSettings `yaml:"chat_completion_cache"`
		MaxUploadMB                      int64         `yaml:"max_upload_mb"`
		DatabaseURL, Port, Bind, Version string        `yaml:"-"`
		raw                              M
		exactWords                       map[string]string
		fuzzyWords                       []wordPair
		mu                               sync.RWMutex
	}
	TelegramSettings struct {
		BotToken string `yaml:"bot_token"`
		ChatID   string `yaml:"chat_id"`
	}
	AIReviewSettings struct {
		Enabled              bool
		BaseURL              string `yaml:"base_url"`
		APIKey               string `yaml:"api_key"`
		Model, Prompt, Scope string
		ReviewImages         bool `yaml:"review_images"`
		FailOpen             bool `yaml:"fail_open"`
	}
	AccountSettings struct {
		RefreshIntervalMinute int  `yaml:"refresh_interval_minute"`
		AutoRemoveInvalid     bool `yaml:"auto_remove_invalid"`
		RemoveConversation    bool `yaml:"remove_conversation_after_result"`
	}
	ImageSettings struct {
		RetentionDays          int     `yaml:"retention_days"`
		PollTimeoutSeconds     int     `yaml:"poll_timeout_secs"`
		PollIntervalSeconds    float64 `yaml:"poll_interval_secs"`
		PollInitialWaitSeconds float64 `yaml:"poll_initial_wait_secs"`
		AccountConcurrency     int     `yaml:"account_concurrency"`
		AccountRetries         int     `yaml:"account_retries"`
		SchedulingMode         string  `yaml:"scheduling_mode"`
		AccountDailyLimit      int     `yaml:"account_daily_limit"`
		CleanupWebDAV          bool    `yaml:"cleanup_webdav"`
		CodexModel             string  `yaml:"codex_model"`
		CodexImageModel        string  `yaml:"codex_image_model"`
		MinFreeMB              int     `yaml:"min_free_mb"`
		Storage                ImageStorage
	}
	ImageStorage struct {
		Enabled        bool
		Mode           string
		WebDAVURL      string `yaml:"webdav_url"`
		WebDAVUsername string `yaml:"webdav_username"`
		WebDAVPassword string `yaml:"webdav_password"`
		WebDAVRootPath string `yaml:"webdav_root_path"`
		PublicBaseURL  string `yaml:"public_base_url"`
	}
	ProxyRuntime struct {
		Enabled          bool
		EgressMode       string `yaml:"egress_mode"`
		ProxyURL         string `yaml:"proxy_url"`
		ResourceProxyURL string `yaml:"resource_proxy_url"`
		Clearance        ClearanceSettings
	}
	ClearanceSettings struct {
		Mode            string
		CFCookies       string `yaml:"cf_cookies"`
		CFClearance     string `yaml:"cf_clearance"`
		UserAgent       string `yaml:"user_agent"`
		FlareSolverrURL string `yaml:"flaresolverr_url"`
		TimeoutSeconds  int    `yaml:"timeout_sec"`
		RefreshInterval int    `yaml:"refresh_interval"`
	}
	CacheSettings struct {
		Enabled                bool
		TTLSeconds             int  `yaml:"ttl_seconds"`
		MaxEntries             int  `yaml:"max_entries"`
		StreamCache            bool `yaml:"stream_cache"`
		NormalizeMessages      bool `yaml:"normalize_messages"`
		DropAdjacentDuplicates bool `yaml:"drop_adjacent_duplicates"`
		DropAssistantHistory   bool `yaml:"drop_assistant_history"`
	}
	RuntimeSettings struct {
		BaseURL, Proxy, SystemPrompt, DefaultModel, ThinkingEffort, ImageModelName string
		Account                                                                    AccountSettings
		Image                                                                      ImageSettings
		ProxyRuntime                                                               ProxyRuntime
		Cache                                                                      CacheSettings
		MaxUploadMB                                                                int64
	}
)

func RunF(fns F)                                              { Each(fns, func(fn func()) { fn() }) }
func Steps(fns ...func())                                     { RunF(fns) }
func AltF(ok bool, t, f F)                                    { Alt(ok, func() { RunF(t) }, func() { RunF(f) }) }
func ErrStr(e error) string {
	if e != nil {
		return e.Error()
	}
	return ""
}
func Set[T any](ok bool, dst *T, v T)                         { Do(ok, func() { *dst = v }) }
func SetIf[K comparable, V any](m map[K]V, k K, v V, ok bool) { Do(ok, func() { m[k] = v }) }
func Iff[T any](ok bool, a, b T) T {
	if ok {
		return a
	}
	return b
}
func Lazy[T any](ok bool, fn func() T, fb T) T {
	if ok {
		return fn()
	}
	return fb
}
func Lazy1[A any](ok bool, t, f func() A) A                       { return Iff(ok, t, f)() }
func Lazy2[A, B any](ok bool, t, f func() (A, B)) (A, B)          { return Iff(ok, t, f)() }
func Lazy3[A, B, C any](ok bool, t, f func() (A, B, C)) (A, B, C) { return Iff(ok, t, f)() }
func Alt(ok bool, a, b func())                                    { Iff(ok, a, b)() }
func Do(ok bool, fns ...func())                                   { Alt(ok, func() { RunF(fns) }, func() {}) }
func Each[T any](in []T, fn func(T)) {
	for _, x := range in {
		fn(x)
	}
}
func EachI[T any](in []T, fn func(int, T)) {
	for i, x := range in {
		fn(i, x)
	}
}
func EachM[K comparable, V any](m map[K]V, fn func(K, V)) {
	for k, v := range m {
		fn(k, v)
	}
}
func Run(err *error, fns ...func()) {
	Each(fns, func(fn func()) { Do(*err == nil, fn) })
}
func MapTo[A, B any](in []A, fn func(A) B) []B {
	out := make([]B, 0, len(in))
	for _, x := range in {
		out = append(out, fn(x))
	}
	return out
}
func (c CacheSettings) EnabledFor(s bool) bool {
	return c.Enabled && c.TTLSeconds > 0 && (!s || c.StreamCache)
}
func readCfg[T any](c *Config, fn func() T) T { c.mu.RLock(); defer c.mu.RUnlock(); return fn() }
func (c *Config) Public() M                   { return readCfg(c, c.publicLocked) }
func (c *Config) AIReviewSettings() AIReviewSettings {
	return readCfg(c, func() AIReviewSettings { return c.AIReview })
}
func (c *Config) TelegramSettings() TelegramSettings {
	return readCfg(c, func() TelegramSettings { return c.Telegram })
}
func (c *Config) Snapshot() RuntimeSettings {
	return readCfg(c, func() RuntimeSettings {
		return RuntimeSettings{c.BaseURL, c.Proxy, c.SystemPrompt, c.DefaultModel, c.ThinkingEffort, c.ImageModelName, c.Account, c.Image, c.ProxyRuntime, c.Cache, c.MaxUploadMB}
	})
}
func NormalizeSensitiveWordMatchMode(m string) string {
	return Iff(strings.EqualFold(strings.TrimSpace(m), SensitiveWordMatchExact), SensitiveWordMatchExact, SensitiveWordMatchFuzzy)
}
func validateBind(v string) error {
	_, err := netip.ParseAddr(v)
	e1 := Iff(strings.ContainsAny(v, ":/[]"), fmt.Errorf("BIND_ADDR 只填写监听地址（IP 或主机名），不要包含端口或方括号；端口请用 PORT 配置：%q", v), nil)
	e2 := Iff(strings.ContainsAny(v, " \t\r\n%"), fmt.Errorf("BIND_ADDR 不是合法的监听地址：%q", v), nil)
	return Iff(err != nil, cmp.Or(e1, e2), nil)
}
func Load(path string) (cfg *Config, err error) {
	var _v3, _v4, _v5 = false, error(nil), ""
	var data, rerr, b, v, berr = ([]byte)(nil), error(nil), "", ([]byte)(nil), error(nil)
	Steps(func() { data, rerr = os.ReadFile(path) }, func() { Set(rerr != nil && !errors.Is(rerr, os.ErrNotExist), &err, rerr) }, func() { b = strings.TrimSpace(os.Getenv("BIND_ADDR")); v, berr = os.ReadFile("VERSION") })
	Run(&err, func() { cfg, err = decodeSettings(data, true) }, func() {
		cfg.path, cfg.DatabaseURL = path, cmp.Or(os.Getenv("DATABASE_URL"), "sqlite:///"+filepath.Join("data", "chatgpt2api.db"))
	}, func() { cfg.APIKey = cmp.Or(os.Getenv("CHATGPT2API_AUTH_KEY"), cfg.APIKey) }, func() { cfg.Port = cmp.Or(os.Getenv("PORT"), cfg.Port); cfg.Bind = b }, func() { Set(berr == nil, &cfg.Version, cmp.Or(strings.TrimSpace(string(v)), cfg.Version)) }, func() { Do(b != "", func() { err = validateBind(b) }) }, func() { _v3 = cfg.APIKey == "" }, func() { _v5 = "请先在 config.yaml 或 CHATGPT2API_AUTH_KEY 中设置管理员密钥" }, func() { _v4 = errors.New(_v5); err = Iff(_v3, _v4, nil) })
	return cfg, err
}
func decodeSettings(data []byte, applyEnv bool) (*Config, error) {
	var err, hasMax, r, _v2, _v3 = error(nil), false, (*AIReviewSettings)(nil), (*string)(nil), (*string)(nil)
	cfg := &Config{DefaultModel: "auto", ThinkingEffort: "auto", MaxUploadMB: 50, Port: "3000", Version: "0.0.0", raw: M{}, AIReview: AIReviewSettings{Scope: "image", FailOpen: true}, Account: AccountSettings{RefreshIntervalMinute: 5}, Image: ImageSettings{RetentionDays: 30, PollTimeoutSeconds: 300, PollIntervalSeconds: 5, PollInitialWaitSeconds: 10, AccountConcurrency: 3, AccountRetries: 2, SchedulingMode: "static", CodexModel: "gpt-6-luna", CodexImageModel: defaultImageModelName, MinFreeMB: 500, Storage: ImageStorage{Mode: "local", WebDAVRootPath: "chatgpt2api/images"}}, Cache: CacheSettings{Enabled: true, TTLSeconds: 60, MaxEntries: 256, StreamCache: true, NormalizeMessages: true, DropAdjacentDuplicates: true}}
	err = errors.Join(yaml.Unmarshal(data, cfg), yaml.Unmarshal(data, &cfg.raw))
	return Lazy2(err != nil, func() (*Config, error) { return nil, err }, func() (*Config, error) {
		Steps(func() { Set(cfg.raw == nil, &cfg.raw, M{}) }, func() { cfg.BaseURL = firstSetting(cfg.raw["base_url"], cfg.BaseURL) }, func() { _, hasMax = cfg.raw["max_upload_mb"] })
		Do(cfg.MaxUploadMB <= 0, func() { cfg.MaxUploadMB = 50; SetIf(cfg.raw, "max_upload_mb", any(50), hasMax) })
		cfg.Account.RefreshIntervalMinute = Iff(cfg.Account.RefreshIntervalMinute <= 0, 5, cfg.Account.RefreshIntervalMinute)
		cfg.Image.RetentionDays, cfg.ImageModelName = max(0, cfg.Image.RetentionDays), cmp.Or(cfg.ImageModelName, defaultImageModelName)
		switch strings.ToLower(strings.TrimSpace(cfg.Image.SchedulingMode)) {
		case "", "static":
			cfg.Image.SchedulingMode = "static"
		case "dynamic":
			cfg.Image.SchedulingMode = "dynamic"
		default:
			return nil, errors.New("图片调度模式只支持 static 或 dynamic")
		}
		image, _ := cfg.raw["image"].(M)
		if value, ok := image["account_daily_limit"].(float64); cfg.Image.AccountDailyLimit < 0 || (ok && value != float64(cfg.Image.AccountDailyLimit)) {
			return nil, errors.New("单账号每日生图软上限应为非负整数")
		}
		cfg.Telegram = TelegramSettings{BotToken: firstSetting(cfg.Telegram.BotToken, cfg.raw["bot_token"], cfg.raw["telegram_bot_token"]), ChatID: firstSetting(cfg.Telegram.ChatID, cfg.raw["chat_id"], cfg.raw["telegram_chat_id"])}
		Steps(func() { _v2 = &cfg.Telegram.BotToken }, func() { Set(applyEnv, _v2, cmp.Or(os.Getenv("TELEGRAM_BOT_TOKEN"), cfg.Telegram.BotToken)) }, func() { _v3 = &cfg.Telegram.ChatID }, func() { Set(applyEnv, _v3, cmp.Or(os.Getenv("TELEGRAM_CHAT_ID"), cfg.Telegram.ChatID)) }, func() { cfg.prepareSensitiveWords(); r = &cfg.AIReview; r.BaseURL = strings.TrimSpace(r.BaseURL) }, func() { r.Model = strings.TrimSpace(r.Model); r.APIKey = strings.TrimSpace(r.APIKey) }, func() { r.Prompt = strings.TrimSpace(r.Prompt) }, func() { r.Scope = Iff(strings.EqualFold(r.Scope, "all"), "all", "image") })
		return cfg, nil
	})
}
func (c *Config) prepareSensitiveWords() {
	var words, hasKey, _v2 = ([]string)(nil), false, (func())(nil)
	Steps(func() { words = make([]string, 0, len(c.SensitiveWords)) }, func() { c.exactWords = make(map[string]string, len(c.SensitiveWords)) }, func() { c.fuzzyWords = make([]wordPair, 0, len(c.SensitiveWords)) })
	for _, w := range c.SensitiveWords {
		var k, _v0, _v1 = "", false, (func())(nil)
		Steps(func() { w = strings.TrimSpace(w); k = strings.ToLower(w); _v0 = w != "" && c.exactWords[k] == "" }, func() { _v1 = func() { c.exactWords[k], words = w, append(words, w) } }, func() { Do(_v0, _v1, func() { c.fuzzyWords = append(c.fuzzyWords, wordPair{k, w}) }) })
	}
	Steps(func() { c.SensitiveWords = words }, func() { c.SensitiveWordMatchMode = NormalizeSensitiveWordMatchMode(c.SensitiveWordMatchMode) }, func() { _, hasKey = c.raw["sensitive_words_enabled"] }, func() { _v2 = func() { c.SensitiveWordsEnabled = c.SensitiveWordsEnabled || len(words) > 0 } }, func() { Alt(c.raw == nil, _v2, func() { Set(!hasKey, &c.SensitiveWordsEnabled, len(words) > 0) }) })
}
func MatchSensitiveWord(prompt string, words []string, mode ...string) string {
	p, exact := strings.ToLower(strings.TrimSpace(prompt)), len(mode) > 0 && NormalizeSensitiveWordMatchMode(mode[0]) == SensitiveWordMatchExact
	for _, w := range words {
		w = strings.TrimSpace(w)
		low := strings.ToLower(w)
		if p != "" && w != "" && (low == p || (!exact && strings.Contains(p, low))) {
			return w
		}
	}
	return ""
}
func (c *Config) MatchSensitiveWord(prompt string) string {
	c.mu.RLock()
	on, mode, exact, fuzzy := c.SensitiveWordsEnabled, c.SensitiveWordMatchMode, c.exactWords, c.fuzzyWords
	c.mu.RUnlock()
	p := strings.ToLower(strings.TrimSpace(prompt))
	if !on || p == "" {
		return ""
	}
	if mode == SensitiveWordMatchExact {
		return exact[p]
	}
	for _, it := range fuzzy {
		if strings.Contains(p, it.lower) {
			return it.raw
		}
	}
	return ""
}
func formatScalar(v any) string {
	f, isF := v.(float64)
	return Lazy(v != nil, func() string {
		return Lazy(isF, func() string { return strconv.FormatFloat(f, 'f', -1, 64) }, strings.TrimSpace(fmt.Sprint(v)))
	}, "")
}
func firstSetting(values ...any) string {
	for _, v := range values {
		t := formatScalar(v)
		if t != "" {
			return t
		}
	}
	return ""
}
func section(v any) M { m, _ := v.(M); out := make(M, len(m)); maps.Copy(out, m); return out }
func applySecret(dst M, key, cur string) {
	Steps(func() { dst[key] = Iff(dst["clear_"+key] == true, "", firstSetting(dst[key], cur)) }, func() { delete(dst, "clear_"+key); delete(dst, "has_"+key) })
}
func (c *Config) Update(values M) (res M, err error) {
	var data, cur, tmp, f, prev, tok, hasChat, _v0, _v1, _v2, _v3, _v4, _v5, _v6, _v7, _v8 = ([]byte)(nil), (*Config)(nil), (*os.File)(nil), M(nil), M(nil), "", false, false, "", any(nil), any(nil), any(nil), any(nil), any(nil), any(nil), ([]string)(nil)
	c.mu.Lock()
	defer c.mu.Unlock()
	raw, image, account, tg := section(c.raw), section(c.raw["image"]), section(c.raw["account"]), false
	raw["image"], raw["account"] = image, account
	for k, v := range values {
		m, isMap := v.(M)
		if imageAliases[k] != "" {
			image[imageAliases[k]] = v
		} else if accAliases[k] != "" {
			account[accAliases[k]] = v
		} else if k == "ai_review" && isMap {
			rev := M{"enabled": c.AIReview.Enabled, "base_url": c.AIReview.BaseURL, "model": c.AIReview.Model, "prompt": c.AIReview.Prompt, "scope": c.AIReview.Scope, "review_images": c.AIReview.ReviewImages, "fail_open": c.AIReview.FailOpen}
			Steps(func() { maps.Copy(rev, m); applySecret(rev, "api_key", c.AIReview.APIKey); raw[k] = rev })
		} else if k == "image_storage" && isMap {
			st := section(image["storage"])
			Steps(func() { maps.Copy(st, m); applySecret(st, "webdav_password", c.Image.Storage.WebDAVPassword) }, func() { image["storage"] = st })
		} else if k == "proxy_runtime" && isMap {
			var rt, prevCl, cl, ok = M(nil), M(nil), M(nil), false
			Steps(func() { rt, prevCl = section(c.raw[k]), section(section(c.raw[k])["clearance"]) }, func() { maps.Copy(rt, copySetting(m).(M)); cl, ok = rt["clearance"].(M) })
			AltF(ok, F{func() { maps.Copy(prevCl, cl) }, func() { applySecret(prevCl, "cf_cookies", c.ProxyRuntime.Clearance.CFCookies) }, func() { applySecret(prevCl, "cf_clearance", c.ProxyRuntime.Clearance.CFClearance) }, func() { rt["clearance"] = prevCl }}, F{func() { SetIf(rt, "clearance", any(prevCl), len(prevCl) > 0 && m["clearance"] == nil) }})
			raw[k] = rt
		} else if k == "telegram" || k == "bot_token" || k == "telegram_bot_token" || k == "chat_id" || k == "telegram_chat_id" {
			tg = true
		} else if k == "sensitive_word_match_mode" {
			raw[k] = NormalizeSensitiveWordMatchMode(formatScalar(v))
		} else if k != "api-key" {
			raw[k] = v
		}
	}
	Steps(func() { f, prev = section(values["telegram"]), section(raw["telegram"]) }, func() { _v0 = f["clear_bot_token"] == true; _v2 = f["bot_token"]; _v3 = values["bot_token"] }, func() { _v4 = values["telegram_bot_token"]; _v5 = prev["bot_token"]; _v6 = raw["bot_token"] }, func() { _v7 = raw["telegram_bot_token"] }, func() { _v1 = firstSetting(_v2, _v3, _v4, _v5, _v6, _v7, c.Telegram.BotToken) }, func() { tok = Iff(_v0, "", _v1); _, hasChat = f["chat_id"] })
	Do(tg, func() {
		raw["telegram"] = TelegramSettings{BotToken: tok, ChatID: Iff(hasChat, formatScalar(f["chat_id"]), firstSetting(values["chat_id"], values["telegram_chat_id"], prev["chat_id"], raw["chat_id"], raw["telegram_chat_id"], c.Telegram.ChatID))}
	}, func() { _v8 = []string{"bot_token", "telegram_bot_token", "chat_id", "telegram_chat_id"} }, func() { Each(_v8, func(k string) { delete(raw, k) }) })
	Run(&err, func() { data, err = yaml.Marshal(raw) }, func() { cur, err = decodeSettings(data, false) }, func() { err = os.MkdirAll(filepath.Dir(c.path), 0755) }, func() { tmp, err = os.CreateTemp(filepath.Dir(c.path), ".cfg-*.yaml") }, func() { _, we := tmp.Write(data); err = errors.Join(we, tmp.Chmod(0600), tmp.Close()) }, func() { err = os.Rename(tmp.Name(), c.path) })
	Do(tmp != nil && err != nil, func() { _ = os.Remove(tmp.Name()) })
	return Lazy2(err != nil, func() (M, error) { return nil, err }, func() (M, error) {
		Steps(func() { c.raw = cur.raw; c.Proxy = cur.Proxy; c.BaseURL = cur.BaseURL }, func() { c.SystemPrompt = cur.SystemPrompt; c.DefaultModel = cur.DefaultModel }, func() { c.ThinkingEffort = cur.ThinkingEffort; c.ImageModelName = cur.ImageModelName }, func() { c.Account = cur.Account; c.Image = cur.Image; c.ProxyRuntime = cur.ProxyRuntime }, func() { c.Cache = cur.Cache; c.Telegram = cur.Telegram; c.AIReview = cur.AIReview }, func() { c.MaxUploadMB = cur.MaxUploadMB; c.SensitiveWords = cur.SensitiveWords }, func() { c.exactWords = cur.exactWords; c.fuzzyWords = cur.fuzzyWords }, func() { c.SensitiveWordsEnabled = cur.SensitiveWordsEnabled }, func() { c.SensitiveWordMatchMode = cur.SensitiveWordMatchMode })
		return c.publicLocked(), nil
	})
}
func (c *Config) publicLocked() M {
	var out, st, rt, cl, _v1, _v2 = M(nil), ImageStorage{}, M(nil), M(nil), (func())(nil), (func())(nil)
	out, st = make(M, len(c.raw)+16), c.Image.Storage
	for k, v := range c.raw {
		if (k) == ("api-key") || (k) == ("image") || (k) == ("account") || (k) == ("bot_token") || (k) == ("telegram_bot_token") || (k) == ("chat_id") || (k) == ("telegram_chat_id") || (k) == ("telegram") || (k) == ("ai_review") || (k) == ("sensitive_words") {
		} else {
			out[k] = copySetting(v)
		}
	}
	maps.Copy(out, M{"image_model_name": c.ImageModelName, "image_retention_days": c.Image.RetentionDays, "image_min_free_mb": c.Image.MinFreeMB, "image_poll_timeout_secs": c.Image.PollTimeoutSeconds, "image_poll_interval_secs": c.Image.PollIntervalSeconds, "image_poll_initial_wait_secs": c.Image.PollInitialWaitSeconds, "image_account_concurrency": c.Image.AccountConcurrency, "image_account_retries": c.Image.AccountRetries, "image_scheduling_mode": c.Image.SchedulingMode, "image_account_daily_limit": c.Image.AccountDailyLimit, "image_cleanup_webdav": c.Image.CleanupWebDAV, "image_codex_model": c.Image.CodexModel, "image_codex_image_model": c.Image.CodexImageModel, "refresh_account_interval_minute": c.Account.RefreshIntervalMinute, "auto_remove_invalid_accounts": c.Account.AutoRemoveInvalid, "remove_conversation_after_result": c.Account.RemoveConversation, "image_storage": M{"enabled": st.Enabled, "mode": st.Mode, "webdav_url": st.WebDAVURL, "webdav_username": st.WebDAVUsername, "has_webdav_password": st.WebDAVPassword != "", "webdav_root_path": st.WebDAVRootPath, "public_base_url": st.PublicBaseURL}, "sensitive_words_enabled": c.SensitiveWordsEnabled, "sensitive_words": append([]string{}, c.SensitiveWords...), "sensitive_word_match_mode": NormalizeSensitiveWordMatchMode(c.SensitiveWordMatchMode), "telegram": M{"chat_id": c.Telegram.ChatID, "has_bot_token": c.Telegram.BotToken != ""}, "ai_review": M{"enabled": c.AIReview.Enabled, "base_url": c.AIReview.BaseURL, "has_api_key": c.AIReview.APIKey != "", "model": c.AIReview.Model, "prompt": c.AIReview.Prompt, "scope": c.AIReview.Scope, "review_images": c.AIReview.ReviewImages, "fail_open": c.AIReview.FailOpen}})
	Steps(func() { rt, _ = out["proxy_runtime"].(M); cl, _ = rt["clearance"].(M) }, func() { _v1 = func() { cl["has_cf_cookies"] = formatScalar(cl["cf_cookies"]) != "" } }, func() { _v2 = func() { cl["has_cf_clearance"] = formatScalar(cl["cf_clearance"]) != "" } }, func() { Do(cl != nil, _v1, _v2, func() { delete(cl, "cf_cookies"); delete(cl, "cf_clearance") }) })
	return out
}
func copyMap[K comparable](src map[K]any) map[K]any {
	out := make(map[K]any, len(src))
	EachM(src, func(k K, v any) { out[k] = copySetting(v) })
	return out
}
func copySetting(value any) any {
	switch v := value.(type) {
	case M:
		return copyMap(v)
	case map[any]any:
		return copyMap(v)
	case []any:
		return MapTo(v, copySetting)
	}
	return value
}
