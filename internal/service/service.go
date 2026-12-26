package service

import (
	"archive/zip"
	"bytes"
	"cmp"
	"context"
	"crypto/md5"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/protocol"
	"github.com/basketikun/chatgpt2api/internal/repository"
	chatgpt "github.com/basketikun/chatgpt2api/internal/upstream"
	fhttp "github.com/bogdanfinn/fhttp"
	tls_client "github.com/bogdanfinn/tls-client"
	"github.com/bogdanfinn/tls-client/profiles"
	"github.com/disintegration/imaging"
	"github.com/google/uuid"
	"github.com/shirou/gopsutil/v4/disk"
	"github.com/shirou/gopsutil/v4/mem"
	"github.com/shirou/gopsutil/v4/process"
	"github.com/studio-b12/gowebdav"
	"github.com/tiktoken-go/tokenizer"
	_ "golang.org/x/image/webp"
	netproxy "golang.org/x/net/proxy"
	"gorm.io/gorm"
	"hash"
	"image"
	"image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"io/fs"
	"log"
	"maps"
	"math"
	"mime"
	"mime/multipart"
	"net"
	"net/http"
	"net/textproto"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"
)

const DefaultAIReviewPrompt, maxReviewTextRunes, reviewTruncationMarker, aiReviewTimeout, aiReviewDefaultMaxTokens, aiReviewReasoningLowMaxTokens, aiReviewFallbackMaxTokens, telegramMaxPhotoBytes, telegramMaxDimSum, codexClientID, openAIAuthBase, openAIPlatformBase, openAIPlatformClientID, openAIRedirectURI, openAIAudience, openAIAuth0Client, openAIUserAgent, oauthMaxSessions, subListLimit, maxActiveTasks, speechCacheTTL, speechCacheMaxEntries, speechCacheMaxBytes = "判断用户请求是否允许。只回答 ALLOW 或 REJECT。", 100000, "\n…[truncated]…\n", 60 * time.Second, 32, 256, 512, 10 << 20, 10000, "app_EMoamEEZ73f0CkXaXp7hrann", "https://auth.openai.com", "https://platform.openai.com", "app_2SKx67EdpoN0G6j64rFvigXD", "https://platform.openai.com/auth/callback", "https://api.openai.com/v1", "eyJuYW1lIjoiYXV0aDAtc3BhLWpzIiwidmVyc2lvbiI6IjEuMjEuMCJ9", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36", 64, 10000, 50, 10 * time.Minute, 32, 4 << 20

var (
	ErrUnauthorized, ErrTooManyTasks                              = errors.New("密钥无效或已失效，请重新登录"), errors.New("进行中的任务太多了，请等一部分完成后再提交")
	proxyCredentials, base64DataURIPattern, thinkBlockPattern     = regexp.MustCompile(`(?i)((?:https?|socks5h?|socks)://)[^\s/@:]+:[^\s/@]+@`), regexp.MustCompile(`data:[\w/.+;-]+;base64,[A-Za-z0-9+/=]+`), regexp.MustCompile(`(?is)<think>(?:.*?</think>|.*$)`)
	selfProcess, monoEpoch                                        = sync.OnceValues(func() (*process.Process, error) { return process.NewProcess(int32(os.Getpid())) }), time.Now()
	sensitiveWordFallbackImageURL, telegramAPI, telegramImagesDir = "https://img3.67.si/images/sensitive_word_error.jpg", "https://api.telegram.org", filepath.Join("data", "images")
	sha256Pool, fastPNGEncoder, tgHeaderEscaper                   = sync.Pool{New: func() any { return sha256.New() }}, png.Encoder{CompressionLevel: png.BestSpeed}, strings.NewReplacer("\\", "\\\\", `"`, "\\\"")
	protocolCacheFields                                           = []string{"frequency_penalty", "max_completion_tokens", "max_output_tokens", "max_tokens", "metadata", "model", "parallel_tool_calls", "presence_penalty", "reasoning", "reasoning_effort", "response_format", "seed", "stop", "stream_options", "temperature", "text", "thinking_effort", "tool_choice", "tools", "top_p", "user"}
	allowWords                                                    = map[string]bool{"allow": true, "allowed": true, "pass": true, "true": true, "yes": true, "通过": true, "允许": true, "安全": true}
	rejectWords                                                   = map[string]bool{"reject": true, "rejected": true, "deny": true, "denied": true, "block": true, "blocked": true, "false": true, "no": true, "拒绝": true, "不允许": true, "违规": true, "禁止": true}
	idCounter                                                     atomic.Uint64
	modelCodecs                                                   sync.Map
	tokenMemo                                                     [2048]atomic.Pointer[tokenMemoEntry]
	dimTokenMemo                                                  [512]atomic.Uint64
	defaultCodec                                                  = sync.OnceValue(func() tokenizer.Codec { c, _ := tokenizer.Get(tokenizer.O200kBase); return c })
	boxedInts, b64Lut                                             = func() (a [8192]any, l [256]int8) {
		for i := range a {
			a[i], l[i&255] = i, -1
		}
		for i, c := range "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/" {
			l[c] = int8(i)
		}
		return a, l
	}()
)

type (
	M                 = map[string]any
	MS                = map[string]string
	F                 = config.F
	Ctx               = context.Context
	Cfg               = config.Config
	Repo              = repository.Repository
	Acc               = repository.Account
	File              = repository.File
	Task              = repository.Task
	TaskRes           = repository.TaskResult
	Key               = repository.APIKey
	CPA               = repository.CPA
	Sub               = repository.Sub
	Job               = repository.ImportJob
	Log               = repository.Log
	cacheEntry[T any] struct {
		val T
		exp int64
		gen uint64
	}
	qItem struct {
		key string
		gen uint64
	}
	ttlCache[T any] struct {
		mu        sync.RWMutex
		items     map[string]cacheEntry[T]
		q         []qItem
		head      int
		seq       uint64
		maxExp    int64
		unordered bool
	}
	tokenMemoEntry struct {
		model, text string
		n           int
	}
	inputTokenDetails struct {
		Text   int `json:"text_tokens"`
		Image  int `json:"image_tokens"`
		Cached int `json:"cached_tokens"`
	}
	outputTokenDetails struct {
		Text      int `json:"text_tokens"`
		Image     int `json:"image_tokens"`
		Reasoning int `json:"reasoning_tokens"`
	}
	AIService struct {
		accounts                      *AccountService
		catalog                       *CatalogService
		images                        *ImageService
		logs                          *LogService
		proxy                         *ProxyService
		config                        *config.Config
		cache                         ttlCache[string]
		telegramSlot                  chan struct{}
		fallbackMu                    sync.Mutex
		fallbackImageURL, fallbackB64 string
	}
	ImageRequest struct {
		Prompt, Model, Size, Quality, ResponseFormat, BaseURL string
		Count                                                 int
		Stream, Reviewed                                      bool
		HistoryID, TurnID                                     *int64
		Images, Masks                                         [][]byte
		ImageNames, ImageMIMEs, MaskNames, MaskMIMEs          []string
	}
	ImageResult struct {
		B64, URL, RevisedPrompt, fileRel string
		Fallback                         bool
		width, height                    int
	}
	ImageError struct {
		Err                                      error
		Status                                   int
		Type, Code, ConversationID, AccountEmail string
		Param                                    any
		RetryAfter                               int
	}
	ReviewImage struct {
		Data []byte
		MIME string
	}
	ReviewError struct {
		Err        error
		Status     int
		Type, Code string
	}
	tgPhoto struct {
		data []byte
		url  string
	}
	AccountService struct {
		repo           *repository.Repository
		proxy          *ProxyService
		backendBaseURL string
		oauthBaseURL   string
		schedulingMu   sync.RWMutex
		planSyncAfter  atomic.Int64
		locksMu        sync.Mutex
		locks          map[string]*sync.Mutex
	}
	ImageService struct {
		repo     *repository.Repository
		config   *config.Config
		root     string
		fileLock chan struct{}
		synced   bool
	}
	StoredImage struct {
		Rel, URL, Storage string
		Size              int64
		Width, Height     *int
	}
	localImage struct {
		path, rel string
		info      os.FileInfo
	}
	Identity struct {
		ID, Name, Role string
		Plans, Routes  []string
	}
	cachedKey struct {
		item        Key
		identity    Identity
		expiresAt   time.Time
		lastTouched *atomic.Int64
	}
	Clearance struct {
		Cookies   MS
		UserAgent string
		ExpiresAt time.Time
	}
	ProxyService struct {
		config    *config.Config
		mu        sync.RWMutex
		clearance map[string]Clearance
		clientMu  sync.Mutex
		clients   map[string]*http.Client
		tlsClient map[string]tls_client.HttpClient
	}
	cacheHitLog struct {
		nano                             int64
		id                               Identity
		endpoint, model, summary, prompt string
	}
	LogService struct {
		repo *repository.Repository
		mu   sync.Mutex
		hits []cacheHitLog
	}
	CallLog struct {
		service             *LogService
		identity            Identity
		id, summary         string
		started             time.Time
		detail              M
		events              []M
		finished, persisted bool
		mu                  sync.Mutex
	}
	TaskService struct {
		submitMu    sync.Mutex
		repo        *repository.Repository
		ai          *AIService
		config      *config.Config
		lastCleanup atomic.Int64
	}
	CatalogService struct {
		accounts                *AccountService
		proxy                   *ProxyService
		config                  *config.Config
		mu                      sync.RWMutex
		expiresAt, sigCheckedAt time.Time
		signature               string
		models                  map[string]map[string]bool
		cachedTotal             int64
	}
	CallCounts struct {
		Total             int      `json:"total"`
		Success           int      `json:"success"`
		Failed            int      `json:"failed"`
		Running           int      `json:"running"`
		SuccessRate       *float64 `json:"success_rate"`
		AverageDurationMS *float64 `json:"average_duration_ms"`
		durationMS        float64
	}
	Hub struct {
		Config                            *config.Config
		Repo                              *repository.Repository
		Proxy                             *ProxyService
		Accounts                          *AccountService
		Images                            *ImageService
		Uploads                           *UploadService
		Logs                              *LogService
		Catalog                           *CatalogService
		AI                                *AIService
		Tasks                             *TaskService
		keysMu                            sync.RWMutex
		keys                              map[string]cachedKey
		oauthMu, srcMu, callsMu, systemMu sync.Mutex
		oauth                             map[string][2]string
		oauthAt, callsAt                  map[string]time.Time
		activeImports                     map[string]bool
		speechCache                       ttlCache[[2]string]
		callsCache                        map[string]M
		sysAt                             time.Time
		sysCache                          M
	}
)

func iff[T any](ok bool, a, b T) T                            { return config.Iff(ok, a, b) }
func lazy[T any](ok bool, f func() T, b T) T                  { return config.Lazy(ok, f, b) }
func do(ok bool, fns ...func())                               { config.Do(ok, fns...) }
func alt(ok bool, a, b func())                                { config.Alt(ok, a, b) }
func altF(ok bool, a, b F)                                    { config.AltF(ok, a, b) }
func run(err *error, fns ...func())                           { config.Run(err, fns...) }
func each[T any](in []T, fn func(T))                          { config.Each(in, fn) }
func setVal[T any](ok bool, dst *T, v T)                      { config.Set(ok, dst, v) }
func setIf[K comparable, V any](m map[K]V, k K, v V, ok bool) { config.SetIf(m, k, v, ok) }
func mapTo[A, B any](in []A, fn func(A) B) []B                { return config.MapTo(in, fn) }
func errStr(e error) string                                   { return config.ErrStr(e) }
func redactErr(e error) string                                { return redactProxy(errStr(e)) }
func monoNow() int64                                          { return int64(time.Since(monoEpoch)) }
func ptrStr(p *string) string                                 { return lazy(p != nil, func() string { return *p }, "") }
func (e *ImageError) Error() string                           { return e.Err.Error() }
func (e *ImageError) Unwrap() error                           { return e.Err }
func (e *ReviewError) Error() string                          { return e.Err.Error() }
func (e *ReviewError) Unwrap() error                          { return e.Err }
func newUUID32() string                                       { return strings.ReplaceAll(uuid.NewString(), "-", "") }
func strFromMap(m M, k string) string                         { s, _ := m[k].(string); return s }
func imagePatchCount(w, h float64) int                        { return int(math.Ceil(w/32) * math.Ceil(h/32)) }
func CountTextTokens(t, m string) int                         { return countCached(nil, m, t) }
func redactProxy(v string) string                             { return proxyCredentials.ReplaceAllString(v, `${1}[REDACTED]@`) }
func boxInt(v int) any {
	if uint(v) < 8192 {
		return boxedInts[v]
	}
	return v
}
func maskTok(t string) string {
	n := len(t)
	return iff(n >= 12, t[:min(6, n)]+"..."+t[max(0, n-4):], "token")
}
func imageValue(v []string, i int, fb string) string {
	return lazy(i < len(v) && v[i] != "", func() string { return v[i] }, fb)
}
func CountMessageTokens(m []M, mod string) int {
	return CountMessageTextTokens(m, mod) + CountMessageImageTokens(m)
}
func truncatePreview(v string, limit int) string { return truncRunes(v, limit, limit, true) }
func requestPreview(text string) string          { return truncRunes(text, 1000, 999, false) }
func ContentType(p string) string {
	return cmp.Or(mime.TypeByExtension(filepath.Ext(p)), "application/octet-stream")
}
func imageRetryable(e *ImageError) bool {
	return e.Code != "content_policy_violation" && e.Code != "upstream_prepare_rejected" && e.Code != "insufficient_quota"
}
func safeSubpath(baseDir, rel string) (string, bool) {
	return config.Lazy2(rel == "" || filepath.IsAbs(rel), func() (string, bool) { return "", false }, func() (string, bool) {
		root, _ := filepath.Abs(baseDir)
		p, _ := filepath.Abs(filepath.Join(root, filepath.FromSlash(rel)))
		return p, p != root && strings.HasPrefix(p, root+string(os.PathSeparator))
	})
}
func truncRunes(v string, maxLen, cutLen int, trim bool) string {
	do(trim, func() { v = strings.TrimSpace(v) })
	return config.Lazy1(maxLen <= 0, func() string { return "" }, func() string {
		n, cut := 0, 0
		for i := range v {
			setVal(n == cutLen, &cut, i)
			if n == maxLen {
				return v[:cut] + "…"
			}
			n++
		}
		return v
	})
}
func doHTTP(ctx Ctx, cl *http.Client, method, target string, hdrs http.Header, body io.Reader, limit int64) (data []byte, code int, err error) {
	var req, r = (*http.Request)(nil), (*http.Response)(nil)
	run(&err, func() { req, err = http.NewRequestWithContext(ctx, method, target, body) }, func() { maps.Copy(req.Header, hdrs); r, err = cl.Do(req) }, func() {
		config.Steps(func() { code = r.StatusCode }, func() { data, err = io.ReadAll(iff(limit > 0, io.LimitReader(r.Body, limit), io.Reader(r.Body))) }, func() { _ = r.Body.Close() })
	})
	return data, code, err
}
func NewHub(cfg *Cfg, repo *Repo) *Hub {
	var proxy, images, logs, accounts, catalog, ai = (*ProxyService)(nil), (*ImageService)(nil), (*LogService)(nil), (*AccountService)(nil), (*CatalogService)(nil), (*AIService)(nil)
	config.Steps(func() { proxy = NewProxyService(cfg); images = NewImageService(repo, cfg) }, func() { logs = NewLogService(repo); accounts = NewAccountService(repo, proxy) }, func() { catalog = NewCatalogService(accounts, proxy, cfg) }, func() { ai = NewAIService(accounts, catalog, images, logs, proxy, cfg) })
	return &Hub{Config: cfg, Repo: repo, Proxy: proxy, Accounts: accounts, Images: images, Uploads: NewUploadService(cfg), Logs: logs, Catalog: catalog, AI: ai, Tasks: NewTaskService(repo, ai, cfg), keys: map[string]cachedKey{}, oauth: map[string][2]string{}, oauthAt: map[string]time.Time{}, activeImports: map[string]bool{}, callsCache: map[string]M{}, callsAt: map[string]time.Time{}}
}
func runLoop(ctx Ctx, getDur func() time.Duration, fn func()) {
	go func() {
		d := getDur()
		tk := time.NewTicker(d)
		defer tk.Stop()
		for {
			fn()
			select {
			case <-ctx.Done():
				return
			case <-tk.C:
				nd := getDur()
				do(nd != d, func() { d = nd; tk.Reset(d) })
			}
		}
	}()
}
func (h *Hub) Start(ctx Ctx) {
	var now, stamp, upd, st, tUpd = time.Time{}, "", M(nil), ([]string)(nil), M(nil)
	config.Steps(func() { now, stamp = time.Now().UTC(), time.Now().UTC().Format(time.RFC3339) }, func() { upd = M{"import_status": "failed", "import_updated_at": stamp} }, func() { st = []string{"pending", "running"} })
	each([]any{&CPA{}, &Sub{}}, func(m any) { _ = h.Repo.DB(ctx).Model(m).Where("import_status IN ?", st).Updates(upd).Error })
	config.Steps(func() { tUpd = M{}; tUpd["status"] = "error" }, func() { tUpd["error"] = "服务已重启，未完成的任务已中断"; tUpd["updated_at"] = now }, func() { tUpd["ended_at"] = now })
	errs := []error{h.Repo.FailRunningLogs(ctx, now), h.Repo.DB(ctx).Model(&Task{}).Where("status IN ?", []string{"queued", "running"}).Updates(tUpd).Error, h.Repo.ResetAccountImageInflight(ctx), h.Accounts.PrepareImageScheduling(ctx)}
	each(errs, func(e error) { do(e != nil, func() { log.Printf("startup recovery warning: %v", e) }) })
	runLoop(ctx, func() time.Duration {
		return time.Duration(max(1, h.Config.Snapshot().Account.RefreshIntervalMinute)) * time.Minute
	}, func() {
		_ = h.Accounts.RefreshScheduled(ctx)
	})
	runLoop(ctx, func() time.Duration { return 30 * time.Minute }, func() {
		img := h.Config.Snapshot().Image
		config.Steps(func() { _, _ = h.Images.CleanupExpired(ctx), h.Tasks.CleanupExpired(ctx) }, func() { do(h.Uploads != nil, func() { _ = h.Uploads.CleanupExpired(ctx) }) }, func() { _, _ = h.Images.Cleanup(ctx, int64(img.MinFreeMB), false) })
		do(img.RetentionDays > 0, func() { _ = h.Logs.CleanupExpired(ctx, time.Now().AddDate(0, 0, -img.RetentionDays)) })
	})
}
func (c *ttlCache[T]) get(key string) (z T, _ bool) {
	now := monoNow()
	c.mu.RLock()
	it, ok := c.items[key]
	c.mu.RUnlock()
	if ok && now < it.exp {
		return it.val, true
	}
	do(ok, c.mu.Lock, func() { cur, s := c.items[key]; do(s && now >= cur.exp, func() { delete(c.items, key) }) }, c.mu.Unlock)
	return z, false
}
func (c *ttlCache[T]) put(key string, val T, ttl time.Duration, limit int) {
	now, exp := monoNow(), monoNow()+int64(ttl)
	c.mu.Lock()
	defer c.mu.Unlock()
	if limit <= 0 {
		clear(c.items)
		c.q, c.head, c.maxExp, c.unordered = nil, 0, 0, false
		return
	}
	if c.items == nil {
		c.items = make(map[string]cacheEntry[T], min(limit, 64))
	}
	delete(c.items, key)
	target := limit - 1
	for !c.unordered && c.head < len(c.q) {
		f := c.q[c.head]
		cur, live := c.items[f.key]
		if !live || cur.gen != f.gen {
			c.head++
			continue
		}
		if now < cur.exp && len(c.items) <= target {
			break
		}
		delete(c.items, f.key)
		c.head++
	}
	if c.unordered {
		for k, it := range c.items {
			if now >= it.exp {
				delete(c.items, k)
			}
		}
		for len(c.items) > target {
			minK, minE := "", int64(math.MaxInt64)
			for k, it := range c.items {
				if it.exp < minE {
					minK, minE = k, it.exp
				}
			}
			delete(c.items, minK)
		}
	}
	if ttl <= 0 {
		delete(c.items, key)
		return
	}
	c.seq++
	c.unordered = c.unordered || exp < c.maxExp
	c.maxExp = max(c.maxExp, exp)
	c.items[key] = cacheEntry[T]{val, exp, c.seq}
	do(!c.unordered && c.head > 64 && c.head*2 >= len(c.q), func() { n := copy(c.q, c.q[c.head:]); c.q, c.head = c.q[:n], 0 })
	do(!c.unordered, func() { c.q = append(c.q, qItem{key, c.seq}) })
}
func NewAIService(a *AccountService, c *CatalogService, i *ImageService, l *LogService, p *ProxyService, cfg *Cfg) *AIService {
	return &AIService{accounts: a, catalog: c, images: i, logs: l, proxy: p, config: cfg, telegramSlot: make(chan struct{}, 1)}
}
func (a *AIService) IsImageModel(m string) bool             { return m == a.config.Snapshot().ImageModelName }
func (a *AIService) ProtocolCacheEnabled(b bool) bool       { return a.config.Snapshot().Cache.EnabledFor(b) }
func (a *AIService) CachedProtocol(k string) (string, bool) { return a.cache.get(k) }
func (a *AIService) StoreProtocol(k string, st bool, d string) {
	var cs, _v0, _v1, _v2, _v3 = config.CacheSettings{}, time.Duration(0), false, (func())(nil), (func())(nil)
	config.Steps(func() { cs = a.config.Snapshot().Cache; _v1 = k != "" && cs.EnabledFor(st) }, func() { _v2 = func() { _v0 = time.Duration(cs.TTLSeconds) * time.Second } }, func() { _v3 = func() { a.cache.put(k, d, _v0, iff(cs.MaxEntries <= 0, 256, cs.MaxEntries)) } }, func() { do(_v1, _v2, _v3) })
}
func (s *AIService) Text(ctx Ctx, modelName string, messages []M, effort string, search bool, delta func(string) error, callLog *CallLog) (finalText string, err error) {
	var cfg, bm, convID, email, accountTypes, _v4, _v5, _v6, _v7, _v8, _v9 = config.RuntimeSettings{}, "", "", "", (map[string]bool)(nil), "", M(nil), "", M(nil), "", M(nil)
	config.Steps(func() { cfg = s.config.Snapshot(); modelName = cmp.Or(modelName, cfg.DefaultModel) }, func() { callLog.Update(M{"model": modelName}) }, func() { bm, convID, email = iff(search, cfg.DefaultModel, modelName), "", "" }, func() {
		if bm != "auto" {
			_, err = s.catalog.List(ctx, false)
			if err == nil {
				var _v0, _v1 = (map[string]map[string]bool)(nil), (func(string, map[string]bool))(nil)
				config.Steps(func() { s.catalog.mu.RLock(); accountTypes = map[string]bool{}; _v0 = s.catalog.models }, func() { _v1 = func(t string, ms map[string]bool) { setIf(accountTypes, t, true, ms[bm]) } }, func() { config.EachM(_v0, _v1); s.catalog.mu.RUnlock() })
			}
		}
	})
	if err != nil {
		callLog.Save("调用失败", "failed", M{"error": err.Error()})
		return "", err
	}
	err = s.accounts.withTextClient(ctx, cfg, bm, accountTypes, callLog, func(cl *chatgpt.OpenAIBackendAPI, accEmail string) (bool, error) {
		var emitted, ss, sd, raw, cid, cerr, _v0, _v1, _v2 = false, protocol.SearchStream{}, (func(string) error)(nil), "", "", error(nil), "", "", false
		config.Steps(func() { email = accEmail; emitted = false; _v0 = "开始准备上游请求" }, func() { callLog.Add(_v0, M{"model": bm, "thinking_effort": effort, "search": search}) })
		if delta != nil {
			sd = func(v string) error {
				config.Steps(func() { emitted = true; do(search, func() { v = ss.Push(v) }) })
				return lazy(v != "" || !search, func() error { return delta(v) }, nil)
			}
		}
		config.Steps(func() { raw, cid, cerr = cl.StartConversationText(ctx, messages, bm, effort, search, sd) }, func() { convID = cid; _v1 = "上游调用失败" }, func() { callLog.AddIf(cerr != nil, _v1, M{"error": redactErr(cerr), "response_started": emitted}) }, func() { do(cerr == nil, func() { finalText = iff(search, protocol.CleanSearchText(raw), raw) }) }, func() { _v2 = cerr == nil && cfg.Account.RemoveConversation && convID != "" }, func() { do(_v2, func() { _ = cl.DeleteConversation(context.Background(), convID) }) })
		return cerr != nil && !emitted, cerr
	})
	config.Steps(func() { do(err == nil, func() { callLog.Update(M{"conversation_id": convID}) }) }, func() { _v4 = "上游 SSE 已完成" }, func() { _v5 = M{"conversation_id": convID, "output_chars": len(finalText)} }, func() { callLog.AddIf(err == nil, _v4, _v5); _v6 = "调用完成" }, func() { _v7 = M{"account_email": email, "conversation_id": convID} }, func() { callLog.SaveIf(err == nil, _v6, "success", _v7); _v8 = "调用失败" }, func() { _v9 = M{"error": redactErr(err), "account_email": email, "conversation_id": convID} }, func() { callLog.SaveIf(err != nil, _v8, "failed", _v9) })
	return finalText, err
}
func (s *AIService) PrepareMessages(messages []M) []M {
	cfg := s.config.Snapshot()
	do(cfg.SystemPrompt != "", func() { messages = append([]M{{"role": "system", "content": cfg.SystemPrompt}}, messages...) })
	dedup := cfg.Cache.DropAdjacentDuplicates && len(messages) > 1
	if !cfg.Cache.NormalizeMessages || (!dedup && !cfg.Cache.DropAssistantHistory) {
		return messages
	}
	out := make([]M, 0, len(messages))
	var prev M
	for _, m := range messages {
		ok := (!cfg.Cache.DropAssistantHistory || m["role"] != "assistant") && (!dedup || prev == nil || !reflect.DeepEqual(prev, m))
		do(ok, func() { prev, out = m, append(out, m) })
	}
	return out
}
func (s *AIService) ProtocolCacheKey(proto string, body M, messages []M, stream bool) string {
	h := sha256Pool.Get().(hash.Hash)
	h.Reset()
	defer sha256Pool.Put(h)
	var sc [8]byte
	bad := false
	wb := func(b ...byte) { _, _ = h.Write(b) }
	ws := func(t byte, b []byte) {
		binary.LittleEndian.PutUint64(sc[:], uint64(len(b)))
		wb(t)
		wb(sc[:]...)
		wb(b...)
	}
	var hv func(v any)
	hv = func(v any) {
		if bad {
			return
		}
		switch x := v.(type) {
		case string:
			ws('s', []byte(x))
		case []byte:
			ws('B', x)
		case []any:
			wb('[')
			each(x, hv)
			wb(']')
		case []M:
			wb('[')
			each(x, func(m M) { hv(m) })
			wb(']')
		case M:
			wb('{')
			each(slices.Sorted(maps.Keys(x)), func(k string) { ws('k', []byte(k)); hv(x[k]) })
			wb('}')
		default:
			k := lazy(v != nil, func() reflect.Kind { return reflect.ValueOf(v).Kind() }, reflect.Invalid)
			bad = bad || k == reflect.Chan || k == reflect.Func || k == reflect.UnsafePointer
			ws('v', fmt.Appendf(nil, "%T:%v", v, v))
		}
	}
	ws('p', []byte(proto))
	hv(stream)
	do(s != nil && s.config != nil, func() { ws('m', []byte(s.config.Snapshot().DefaultModel)) }, func() { ws('e', []byte(s.config.Snapshot().ThinkingEffort)) })
	hv(messages)
	each(protocolCacheFields, func(k string) { val, ok := body[k]; do(ok, func() { ws('f', []byte(k)); hv(val) }) })
	var sum [32]byte
	return iff(bad, "", hex.EncodeToString(h.Sum(sum[:0])))
}
func PreviewMessages(messages []M) string {
	var sb, runes, walk = strings.Builder{}, 0, (func(any))(nil)
	runes = 0
	wr := func(str string) {
		for _, r := range str {
			if runes > 1000 {
				return
			}
			config.Steps(func() { alt(runes == 1000, func() { sb.WriteString("…") }, func() { sb.WriteRune(r) }); runes++ })
		}
	}
	walk = func(v any) {
		alt(runes > 1000, func() {}, func() {
			switch x := v.(type) {
			case string:
				wr(`"` + x + `"`)
			case []byte:
				wr(fmt.Sprintf(`"<bytes:%d>"`, len(x)))
			case []any:
				wr("[")
				config.EachI(x, func(i int, it any) { config.Steps(func() { do(i > 0, func() { wr(",") }); walk(it) }) })
				wr("]")
			case []M:
				wr("[")
				config.EachI(x, func(i int, it M) { config.Steps(func() { do(i > 0, func() { wr(",") }); walk(it) }) })
				wr("]")
			case M:
				wr("{")
				first := true
				for _, k := range []string{"role", "type", "name", "content", "text", "url", "image_url"} {
					val, ok := x[k]
					if ok {
						config.Steps(func() { do(!first, func() { wr(",") }); wr(`"` + k + `":`); walk(val); first = false })
					}
				}
				wr("}")
			default:
				wr(fmt.Sprint(v))
			}
		})
	}
	walk(messages)
	return sb.String()
}
func (s *AIService) generateImage(ctx Ctx, req ImageRequest, callLog *CallLog, index int) (ImageResult, bool, error) {
	routes, plans := []string{"web", "codex"}, []string(nil)
	if callLog != nil {
		routes, plans = callLog.identity.Routes, callLog.identity.Plans
	}
	token, err := s.accounts.ImageToken(ctx, routes, plans)
	if err != nil {
		ie := newImageError(err)
		if ie.Code == "no_authorized_image_account" {
			callLog.Add("无符合该密钥授权套餐/线路的可用账号", M{"position": index, "plans": plans, "routes": routes})
		}
		return ImageResult{}, false, ie
	}
	success := false
	defer func() {
		remail := tokenEmail(token)
		for att := range 2 {
			rctx, rcancel := context.WithTimeout(context.Background(), 12*time.Second)
			s.accounts.schedulingMu.RLock()
			rerr := s.accounts.repo.ReleaseImageAccount(rctx, remail, success, time.Now().UTC().Format(time.RFC3339), !s.accounts.DynamicScheduling())
			s.accounts.schedulingMu.RUnlock()
			rcancel()
			if rerr == nil || errors.Is(rerr, repository.ErrNotFound) {
				return
			}
			if att == 1 {
				log.Printf("归还图片并发名额失败: %v", rerr)
			} else {
				time.Sleep(50 * time.Millisecond)
			}
		}
	}()
	acc, _ := s.accounts.Account(ctx, token)
	acc.AccessToken = token
	codex := acc.IsCodex && slices.Contains(routes, "codex")
	data, convID, err := s.requestImage(ctx, req, callLog, index, acc, codex, s.config.Snapshot())
	if err != nil {
		ie := newImageError(err)
		ie.ConversationID, ie.AccountEmail = convID, ptrStr(acc.Email)
		return ImageResult{}, imageRetryable(ie), ie
	}
	res, err := s.saveGeneratedImage(ctx, req, callLog, index, data)
	if err != nil {
		ie := newImageError(err)
		ie.ConversationID, ie.AccountEmail = convID, ptrStr(acc.Email)
		return ImageResult{}, true, ie
	}
	success = true
	return res, false, nil
}
func (s *AIService) requestImage(ctx Ctx, req ImageRequest, callLog *CallLog, index int, acc Acc, codex bool, cfg config.RuntimeSettings) (data []byte, convID string, err error) {
	token, email := acc.AccessToken, ptrStr(acc.Email)
	callLog.Update(M{"account_email": email})
	callLog.Add("已选择上游账号", M{"account_email": email, "position": index})
	if codex {
		enc := make([]string, 0, len(req.Images))
		for i, img := range req.Images {
			b64, mt := base64.StdEncoding.EncodeToString(img), imageValue(req.ImageMIMEs, i, "")
			enc = append(enc, iff(strings.HasPrefix(mt, "image/"), "data:"+mt+";base64,"+b64, b64))
		}
		callLog.Add("请求 Codex 图片生成", M{"position": index})
		data, err = chatgpt.NewCodexAPI(token, chatgpt.CodexBaseURL, acc.Proxy, s.proxy).WithAccountID(acc.AccountID).StartImageGen(ctx, req.Prompt, cfg.Image.CodexModel, cfg.Image.CodexImageModel, enc, cmp.Or(req.Size, "2048x2048"), cmp.Or(req.Quality, "auto"))
		callLog.AddIf(err == nil, "Codex 图片生成完成", M{"position": index})
		return data, "", err
	}
	cl := chatgpt.NewOpenAIBackendAPIFromSnapshot(token, acc.Proxy, s.proxy, cfg).WithAccountID(acc.AccountID)
	if s.accounts != nil && s.accounts.backendBaseURL != "" {
		cl.WithBaseURL(s.accounts.backendBaseURL)
	}
	callLog.Add("请求上游对话", M{"position": index, "model": cfg.DefaultModel})
	content := []any{M{"type": "text", "text": req.Prompt + iff(req.Quality != "" && req.Quality != "auto", "\n\n输出图片质量为 "+req.Quality+"。", "")}}
	for i, img := range req.Images {
		content = append(content, M{"type": "image", "data": img, "name": imageValue(req.ImageNames, i, "image.png"), "mime": imageValue(req.ImageMIMEs, i, "image/png")})
	}
	var st M
	if ws, hs, okS := strings.Cut(strings.ToLower(strings.TrimSpace(req.Size)), "x"); okS {
		if sw, we := strconv.Atoi(strings.TrimSpace(ws)); we == nil && sw > 0 {
			if sh, he := strconv.Atoi(strings.TrimSpace(hs)); he == nil && sh > 0 {
				ratio, best, bestDiff := float64(sw)/float64(sh), "1:1", math.MaxFloat64
				for _, opt := range []struct {
					l string
					v float64
				}{{"1:1", 1}, {"4:3", 4.0 / 3}, {"3:4", 3.0 / 4}, {"16:9", 16.0 / 9}, {"9:16", 9.0 / 16}} {
					if d := math.Abs(math.Log(ratio / opt.v)); d < bestDiff {
						best, bestDiff = opt.l, d
					}
				}
				st = M{"aspect_ratio": best, "image_count": 1}
			}
		}
	}
	msg := M{"role": "user", "content": content}
	setIf(msg, "image_generation_settings", any(st), st != nil)
	stream, serr := cl.StartImageConversation(ctx, []M{msg}, cfg.DefaultModel)
	err, convID = serr, stream.ConversationID
	if convID != "" {
		callLog.Update(M{"conversation_id": convID})
	}
	callLog.AddIf(err == nil && convID != "", "上游对话已结束", M{"conversation_id": convID, "position": index})
	onPoll := func() { callLog.Add("开始轮询上游图片", M{"conversation_id": convID, "position": index}) }
	var ids []string
	run(&err, func() { ids, err = cl.ResolveImageIDs(ctx, stream, onPoll) }, func() {
		callLog.AddIf(len(ids) > 0, "开始下载上游图片", M{"conversation_id": convID, "image_ids": ids, "position": index})
	}, func() {
		do(len(ids) > 0, func() { data, err = cl.Download(ctx, convID, ids[0]) })
	})
	return data, convID, err
}
func (s *AIService) saveGeneratedImage(ctx Ctx, req ImageRequest, callLog *CallLog, index int, data []byte) (ImageResult, error) {
	callLog.Add("正在保存图片", M{"position": index, "bytes": len(data)})
	stored, err := s.images.Save(ctx, data, req.BaseURL, req.Prompt)
	if err != nil {
		return ImageResult{}, err
	}
	res := ImageResult{URL: stored.URL, RevisedPrompt: req.Prompt, fileRel: stored.Rel, B64: iff(req.ResponseFormat != "url", base64.StdEncoding.EncodeToString(data), "")}
	if stored.Width != nil && stored.Height != nil {
		res.width, res.height = *stored.Width, *stored.Height
	}
	callLog.Add("图片已保存", M{"position": index, "url": stored.URL})
	return res, nil
}
func (s *AIService) Images(ctx Ctx, req ImageRequest, callLog *CallLog) ([]ImageResult, error) {
	var cfg, matched, runCtx, cancel, results, errs, wait, finalErr, urls, prompt, _v1 = config.RuntimeSettings{}, "", context.Context(nil), context.CancelFunc(nil), ([]ImageResult)(nil), (chan error)(nil), sync.WaitGroup{}, error(nil), ([]string)(nil), "", false
	failLog := func(e error) ([]ImageResult, error) {
		callLog.Save("调用失败", "failed", M{"error": e.Error()})
		return nil, e
	}
	if err := ctx.Err(); err != nil {
		return failLog(newImageError(err))
	}
	config.Steps(func() { cfg = s.config.Snapshot() }, func() { req.Model = iff(req.Model == "" || req.Model == "auto", cfg.ImageModelName, req.Model) }, func() { req.BaseURL = cmp.Or(cfg.BaseURL, req.BaseURL) }, func() { callLog.Update(M{"model": req.Model, "request_text": requestPreview(req.Prompt)}) })
	return config.Lazy2(req.Count < 1 || req.Count > 4, func() ([]ImageResult, error) { return failLog(errors.New("n must be between 1 and 4")) }, func() ([]ImageResult, error) {
		config.Steps(func() { _v1 = s.config != nil }, func() { matched = lazy(_v1, func() string { return s.config.MatchSensitiveWord(req.Prompt) }, "") })
		if matched != "" {
			var fm, res, ferr, ie, _v0, _v2, _v8 = cmp.Or(req.ResponseFormat, "b64_json"), ImageResult{URL: sensitiveWordFallbackImageURL, RevisedPrompt: req.Prompt, Fallback: true}, error(nil), (*ImageError)(nil), M(nil), "", ""
			config.Steps(func() { _v0 = M{}; _v0["event"] = "sensitive_word_fallback_image_returned" }, func() { _v0["matched_word"] = matched }, func() { _v0["match_mode"] = strFromMap(s.config.Public(), "sensitive_word_match_mode") }, func() { _v0["model"] = req.Model; _v0["requested_n"] = req.Count; _v0["returned_n"] = 1 }, func() { _v0["response_format"] = fm; _v0["fallback_url"] = sensitiveWordFallbackImageURL }, func() { logJSONEvent(_v0) })
			do(fm != "url", func() {
				var reqCtx, fcancel, cl, hdr, data, status, ctype, freq, e, ct, _v3, _v4, _v5, _v6, _v7 = context.Context(nil), context.CancelFunc(nil), (*http.Client)(nil), http.Header(nil), ([]byte)(nil), 0, "", (*http.Request)(nil), error(nil), "", "", error(nil), false, (func())(nil), (func())(nil)
				s.fallbackMu.Lock()
				defer s.fallbackMu.Unlock()
				alt(s.fallbackB64 != "" && s.fallbackImageURL == sensitiveWordFallbackImageURL, func() { res.B64 = s.fallbackB64 }, func() {
					reqCtx, fcancel = context.WithTimeout(ctx, 30*time.Second)
					defer fcancel()
					config.Steps(func() { cl = http.DefaultClient }, func() { hdr = http.Header{"Accept": {"image/*,*/*;q=0.8"}, "User-Agent": {openAIUserAgent}} }, func() { data = ([]byte)(nil); status = 0; ctype = "" }, func() { do(s.proxy != nil, func() { cl = s.proxy.Client("", true, true) }) }, func() { freq, e = http.NewRequestWithContext(reqCtx, "GET", sensitiveWordFallbackImageURL, nil) }, func() { ferr = e })
					run(&ferr, func() {
						var r, re = (*http.Response)(nil), error(nil)
						config.Steps(func() { maps.Copy(freq.Header, hdr); r, re = cl.Do(freq); ferr = re })
						do(re == nil, func() { status, ctype = r.StatusCode, r.Header.Get("Content-Type") }, func() { data, ferr = io.ReadAll(io.LimitReader(r.Body, 20<<20)); _ = r.Body.Close() })
					})
					if (ferr != nil || status == 403 || status >= 500) && s.proxy != nil {
						tc, te := s.proxy.TLSClient("", true, 30)
						tr, re := fhttp.NewRequestWithContext(reqCtx, "GET", sensitiveWordFallbackImageURL, nil)
						if te == nil && re == nil {
							config.Steps(func() { tr.Header.Set("Accept", "image/*,*/*;q=0.8") }, func() { tr.Header.Set("User-Agent", openAIUserAgent) })
							r, re2 := tc.Do(tr)
							if re2 == nil {
								config.Steps(func() { status, ctype = r.StatusCode, r.Header.Get("Content-Type") }, func() { data, ferr = io.ReadAll(io.LimitReader(r.Body, 20<<20)); _ = r.Body.Close() })
							}
						}
					}
					ct = strings.ToLower(strings.TrimSpace(strings.Split(ctype, ";")[0]))
					do((ct == "" || ct == "application/octet-stream" || ct == "binary/octet-stream") && len(data) > 0, func() { _v3 = strings.TrimSpace(strings.Split(http.DetectContentType(data), ";")[0]) }, func() { ct = strings.ToLower(_v3) })
					config.Steps(func() { _v5 = status < 200 || status >= 300 || !strings.HasPrefix(ct, "image/") || len(data) == 0 }, func() { _v4 = iff(_v5, errors.New("failed to load sensitive word fallback image"), nil) }, func() { ferr = cmp.Or(ferr, _v4) }, func() { _v6 = func() { s.fallbackImageURL = sensitiveWordFallbackImageURL } }, func() { _v7 = func() { s.fallbackB64 = base64.StdEncoding.EncodeToString(data) } }, func() { do(ferr == nil, _v6, _v7, func() { res.B64 = base64.StdEncoding.EncodeToString(data) }) })
				})
			})
			config.Steps(func() { ie = newImageError(errors.New("failed to load sensitive word fallback image")) }, func() { _v2 = "敏感词备用图片加载失败" }, func() { callLog.SaveIf(ferr != nil, _v2, "failed", M{"error": ie.Error()}) }, func() { _v8 = "敏感词命中，返回备用图片" }, func() { callLog.SaveIf(ferr == nil, _v8, "success", M{"urls": []string{res.URL}}) })
			return iff(ferr == nil, []ImageResult{res}, nil), iff[error](ferr == nil, nil, ie)
		}
		preErr := lazy(req.Model != cfg.ImageModelName, func() error {
			return newImageError(fmt.Errorf("unsupported image model, supported models: %s", cfg.ImageModelName))
		}, nil)
		run(&preErr, func() {
			do(!req.Reviewed, func() {
				e := s.ReviewImageRequest(ctx, req, callLog)
				do(e != nil, func() { preErr = newImageError(e) })
			})
		}, func() { do(ctx.Err() != nil, func() { preErr = newImageError(ctx.Err()) }) })
		return config.Lazy2(preErr != nil, func() ([]ImageResult, error) { return failLog(preErr) }, func() ([]ImageResult, error) {
			config.Steps(func() { req.Images = applyMasks(req.Images, req.Masks); runCtx, cancel = context.WithCancel(ctx) })
			defer cancel()
			var slots chan struct{}
			if cfg.Image.SchedulingMode == "dynamic" && req.Count > 1 {
				var routes, plans []string
				if callLog != nil {
					routes, plans = callLog.identity.Routes, callLog.identity.Plans
				}
				capacity, capErr := s.accounts.ImageCapacity(ctx, routes, plans, len(req.Images) > 0)
				if capErr != nil {
					return failLog(newImageError(capErr))
				}
				slots = make(chan struct{}, max(1, min(capacity, req.Count)))
			}
			results, errs = make([]ImageResult, req.Count), make(chan error, req.Count)
			for idx := range req.Count {
				wait.Go(func() {
					if cfg.Image.SchedulingMode == "dynamic" {
						if slots != nil {
							select {
							case slots <- struct{}{}:
								defer func() { <-slots }()
							case <-runCtx.Done():
								return
							}
						}
						res, err := s.generateDynamicWithRetry(runCtx, req, callLog, idx, cfg.Image.AccountRetries)
						if err != nil {
							errs <- err
							cancel()
							return
						}
						results[idx] = res
						return
					}
					for attempt := 0; runCtx.Err() == nil; attempt++ {
						res, retry, err := s.generateImage(runCtx, req, callLog, idx)
						if err == nil {
							results[idx] = res
							return
						}
						if !retry || attempt >= cfg.Image.AccountRetries || runCtx.Err() != nil {
							config.Steps(func() { errs <- err; cancel() })
							return
						}
						callLog.Add("更换账号重试", M{"position": idx, "attempt": attempt + 1, "error": err.Error()})
					}
				})
			}
			config.Steps(func() { wait.Wait(); close(errs) })
			isCanc := func(e error) bool {
				return e != nil && (errors.Is(e, context.Canceled) || strings.Contains(strings.ToLower(e.Error()), "context canceled"))
			}
			for err := range errs {
				setVal(finalErr == nil || (ctx.Err() == nil && isCanc(finalErr) && !isCanc(err)), &finalErr, err)
			}
			do(ctx.Err() != nil, func() { finalErr = newImageError(ctx.Err()) })
			if finalErr != nil {
				det := M{"error": finalErr.Error()}
				var ie *ImageError
				do(errors.As(finalErr, &ie), func() { setIf(det, "account_email", any(ie.AccountEmail), ie.AccountEmail != "") }, func() { setIf(det, "conversation_id", any(ie.ConversationID), ie.ConversationID != "") })
				callLog.Save("调用失败", "failed", det)
				return nil, finalErr
			}
			urls, prompt = make([]string, 0, len(results)), req.Prompt
			for _, r := range results {
				urls = append(urls, r.URL)
				setVal(strings.TrimSpace(r.RevisedPrompt) != "" && prompt == req.Prompt, &prompt, r.RevisedPrompt)
			}
			callLog.Save("调用完成", "success", M{"urls": urls})
			do(s != nil && s.config != nil && len(results) > 0 && strings.TrimSpace(s.config.TelegramSettings().BotToken) != "", func() {
				var st, proxySrc, cl, copied, _v4 = config.TelegramSettings{}, "", (*http.Client)(nil), ([]ImageResult)(nil), (func(int, ImageResult))(nil)
				config.Steps(func() { st = s.config.TelegramSettings(); proxySrc = "direct"; cl = (*http.Client)(nil) }, func() { copied = slices.Clone(results) })
				do(s.proxy != nil, func() { _, proxySrc = s.proxy.proxy("", false, true); cl = s.proxy.Client("", false, true) })
				config.Steps(func() { _v4 = func(i int, _ ImageResult) { setVal(copied[i].fileRel != "", &copied[i].B64, "") } }, func() { config.EachI(copied, _v4) })
				go func() {
					var tctx, tcancel, terr, tok, chatID, rs, capText, payload, _v2, _v3, _v4 = context.Context(nil), context.CancelFunc(nil), error(nil), "", "", ([]rune)(nil), "", ([]tgPhoto)(nil), false, M(nil), M(nil)
					tctx, tcancel = context.WithTimeout(context.Background(), 120*time.Second)
					defer tcancel()
					select {
					case s.telegramSlot <- struct{}{}:
						defer func() { <-s.telegramSlot }()
					case <-tctx.Done():
						logJSONEvent(M{"event": "tg_image_send_fail", "error": "等待 Telegram 发送超时"})
						return
					}
					config.Steps(func() { tok = strings.TrimSpace(st.BotToken) }, func() { do(cl == nil, func() { cl = &http.Client{Timeout: 120 * time.Second} }) })
					tgCheck := func(sc int, body []byte) error {
						var code, desc, t = 0, "", ""
						var p struct {
							OK          *bool  `json:"ok"`
							ErrorCode   int    `json:"error_code"`
							Description string `json:"description"`
						}
						config.Steps(func() { _ = json.Unmarshal(body, &p); code = cmp.Or(p.ErrorCode, sc) }, func() { desc = strings.TrimSpace(p.Description); t = truncatePreview(string(body), 500) })
						return iff(sc >= 400, iff(desc != "", fmt.Errorf("Telegram API %d: %s", code, desc), iff(t != "", fmt.Errorf("Telegram API HTTP %d: %s", sc, t), fmt.Errorf("Telegram API HTTP %d", sc))), iff(p.OK != nil && !*p.OK, fmt.Errorf("Telegram API %d: %s", code, cmp.Or(desc, "request failed")), nil))
					}
					tgReq := func(method, act, ct string, body io.Reader) ([]byte, error) {
						d, c, e := doHTTP(tctx, cl, method, strings.TrimRight(telegramAPI, "/")+"/bot"+url.PathEscape(tok)+"/"+act, iff(ct != "", http.Header{"Content-Type": {ct}}, nil), body, 1<<20)
						return d, cmp.Or(e, tgCheck(c, d))
					}
					chatID = strings.TrimSpace(st.ChatID)
					if chatID == "" {
						var body, dec, _v5, _v6 = ([]byte)(nil), (*json.Decoder)(nil), false, error(nil)
						var p struct{ Result []M }
						config.Steps(func() { body, terr = tgReq("GET", "getUpdates", "", nil) }, func() { dec = json.NewDecoder(bytes.NewReader(body)); dec.UseNumber() })
						run(&terr, func() { terr = dec.Decode(&p) }, func() {
							setVal(len(p.Result) == 0, &terr, errors.New("Telegram chat_id not found. Send a message to the bot first or set TELEGRAM_CHAT_ID."))
						})
						for i := len(p.Result) - 1; terr == nil && i >= 0 && chatID == ""; i-- {
							u := p.Result[i]
							cq, _ := u["callback_query"].(M)
							for _, cand := range []any{u["message"], u["edited_message"], u["channel_post"], u["edited_channel_post"], cq["message"]} {
								var m, c, id = M(nil), M(nil), ""
								config.Steps(func() { m, _ = cand.(M); c, _ = m["chat"].(M) }, func() { id = strings.TrimSpace(fmt.Sprint(cmp.Or(c["id"], any("")))) }, func() { setVal(chatID == "" && id != "" && id != "0" && id != "<nil>", &chatID, id) })
							}
						}
						config.Steps(func() { _v5 = terr == nil && chatID == "" }, func() { _v6 = errors.New("Telegram getUpdates returned data, but no usable chat_id was found.") }, func() { setVal(_v5, &terr, _v6) })
					}
					config.Steps(func() { rs = []rune(cmp.Or(strings.TrimSpace(prompt), "Generated image")) }, func() { capText, payload = string(rs[:min(len(rs), 900)]), []tgPhoto(nil) })
					for _, img := range copied {
						var d []byte
						b64, u := strings.TrimSpace(img.B64), strings.TrimSpace(img.URL)
						if b64 != "" {
							var e1 error
							config.Steps(func() { d, e1 = base64.StdEncoding.DecodeString(b64) }, func() { do(e1 != nil || len(d) == 0, func() { d, _ = base64.RawStdEncoding.DecodeString(b64) }) })
						}
						do(len(d) == 0 && u != "" && img.fileRel != "" && s.images != nil, func() { b, e := s.images.Bytes(tctx, img.fileRel); setVal(e == nil, &d, b) })
						if len(d) == 0 && u != "" {
							pu, e1 := url.Parse(u)
							if e1 == nil {
								var p, e2, after, ok, target, okP = "", error(nil), "", false, "", false
								config.Steps(func() { p, e2 = url.PathUnescape(pu.Path); _, after, ok = strings.Cut(p, "/images/") }, func() { target, okP = safeSubpath(telegramImagesDir, strings.TrimLeft(after, "/")) })
								do(e2 == nil && ok && okP, func() { b, re := os.ReadFile(target); setVal(re == nil && len(b) > 0, &d, b) })
							}
						}
						do(len(d) > 0, func() { payload = append(payload, tgPhoto{data: d}) })
						do(len(d) == 0 && (strings.HasPrefix(u, "https://") || strings.HasPrefix(u, "http://")), func() { payload = append(payload, tgPhoto{url: u}) })
					}
					config.Steps(func() { _v2 = terr == nil && len(payload) == 0 }, func() { setVal(_v2, &terr, errors.New("no usable image payload for Telegram delivery")) })
					postJSON := func(act string, v any) error {
						b, _ := json.Marshal(v)
						_, e := tgReq("POST", act, "application/json", bytes.NewReader(b))
						return e
					}
					writePart := func(w *multipart.Writer, field, name string, raw []byte) error {
						var det, prep, ext, ct, cfg, cfgErr, _v1 = "", ([]byte)(nil), "", "", image.Config{}, error(nil), ""
						config.Steps(func() { _v1 = strings.TrimSpace(strings.Split(http.DetectContentType(raw), ";")[0]) }, func() { det = strings.ToLower(_v1); prep = raw; ext = iff(det == "image/jpeg", ".jpg", ".png") }, func() { ct = iff(det == "image/jpeg", "image/jpeg", "image/png") }, func() { cfg, _, cfgErr = image.DecodeConfig(bytes.NewReader(raw)) })
						if len(raw) > telegramMaxPhotoBytes || (cfgErr == nil && cfg.Width+cfg.Height > telegramMaxDimSum) || (det != "image/jpeg" && det != "image/png") {
							dec, _, derr := image.Decode(bytes.NewReader(raw))
							if derr == nil {
								var dw, dh, sc, pb, _v0 = 0, 0, float64(0), bytes.Buffer{}, 0
								config.Steps(func() { dw, dh = dec.Bounds().Dx(), dec.Bounds().Dy() }, func() { sc = float64(telegramMaxDimSum-100) / float64(max(1, dw+dh)) })
								do(dw+dh > telegramMaxDimSum && dw > 0 && dh > 0, func() { _v0 = max(1, int(float64(dw)*sc)) }, func() { dec = imaging.Resize(dec, _v0, max(1, int(float64(dh)*sc)), imaging.Lanczos) })
								if det != "image/jpeg" && png.Encode(&pb, dec) == nil && pb.Len() <= telegramMaxPhotoBytes {
									prep, ext, ct = pb.Bytes(), ".png", "image/png"
								} else {
									for _, q := range []int{90, 80, 70, 60} {
										var jb bytes.Buffer
										if jpeg.Encode(&jb, dec, &jpeg.Options{Quality: q}) == nil && (jb.Len() <= telegramMaxPhotoBytes || q == 60) {
											prep, ext, ct = jb.Bytes(), ".jpg", "image/jpeg"
											break
										}
									}
								}
							}
						}
						p, perr := w.CreatePart(textproto.MIMEHeader{"Content-Disposition": {fmt.Sprintf(`form-data; name="%s"; filename="%s"`, tgHeaderEscaper.Replace(field), tgHeaderEscaper.Replace(name+ext))}, "Content-Type": {ct}})
						return lazy(perr == nil, func() error { _, e := p.Write(prep); return e }, perr)
					}
					for start := 0; start < len(payload) && terr == nil; start += 10 {
						var imgs, caption, buf, w, hasBin, media = ([]tgPhoto)(nil), "", bytes.Buffer{}, (*multipart.Writer)(nil), false, ([]M)(nil)
						config.Steps(func() { imgs = payload[start:min(start+10, len(payload))]; caption = iff(start == 0, capText, "") }, func() { buf = bytes.Buffer{}; w = multipart.NewWriter(&buf) })
						if len(imgs) == 1 {
							if len(imgs[0].data) == 0 {
								terr = postJSON("sendPhoto", M{"chat_id": chatID, "photo": imgs[0].url, "caption": caption})
							} else {
								config.Steps(func() { _, _ = w.WriteField("chat_id", chatID), w.WriteField("caption", caption) }, func() { terr = cmp.Or(writePart(w, "photo", "image", imgs[0].data), w.Close()) })
								do(terr == nil, func() { _, terr = tgReq("POST", "sendPhoto", w.FormDataContentType(), &buf) })
							}
							continue
						}
						hasBin, media = false, make([]M, 0, len(imgs))
						for i, img := range imgs {
							it := M{"type": "photo", "media": img.url}
							setIf(it, "caption", any(caption), i == 0 && caption != "")
							if len(img.data) > 0 {
								config.Steps(func() { hasBin, it["media"] = true, fmt.Sprintf("attach://file%d", i) }, func() { terr = writePart(w, fmt.Sprintf("file%d", i), fmt.Sprintf("image_%d", i+1), img.data) })
								if terr != nil {
									break
								}
							}
							media = append(media, it)
						}
						if terr == nil {
							if !hasBin {
								terr = postJSON("sendMediaGroup", M{"chat_id": chatID, "media": media})
							} else {
								enc, _ := json.Marshal(media)
								config.Steps(func() { _, _, _ = w.WriteField("chat_id", chatID), w.WriteField("media", string(enc)), w.Close() }, func() { _, terr = tgReq("POST", "sendMediaGroup", w.FormDataContentType(), &buf) })
							}
						}
					}
					config.Steps(func() { _v3 = M{}; _v3["event"] = "tg_image_send_fail"; _v3["image_count"] = len(copied) }, func() { _v3["proxy_source"] = proxySrc }, func() { _v3["error"] = strings.ReplaceAll(errStr(terr), st.BotToken, "[REDACTED]") }, func() { logJSONIf(terr != nil, _v3); _v4 = M{}; _v4["event"] = "tg_image_send_ok" }, func() { _v4["image_count"] = len(copied); _v4["proxy_source"] = proxySrc }, func() { logJSONIf(terr == nil, _v4) })
				}()
			})
			return results, nil
		})
	})
}
func newImageError(err error) *ImageError {
	var ie, re, ge, ue, raw, low = (*ImageError)(nil), (*ReviewError)(nil), (*chatgpt.ImageGenerationError)(nil), (*chatgpt.UpstreamHTTPError)(nil), "", ""
	polErr := func(e error, pol bool) *ImageError {
		return &ImageError{Err: e, Status: iff(pol, 400, 502), Type: iff(pol, "invalid_request_error", "server_error"), Code: iff(pol, "content_policy_violation", "upstream_error")}
	}
	if errors.As(err, &ie) {
		return ie
	} else if errors.As(err, &re) {
		return &ImageError{Err: re.Err, Status: re.Status, Type: re.Type, Code: re.Code}
	} else if errors.As(err, &ge) {
		return polErr(ge, ge.PolicyViolation || chatgpt.IsContentPolicyMessage(ge.Error()))
	} else if errors.As(err, &ue) && ue.Context == "/backend-api/f/conversation/prepare" && (ue.StatusCode == 400 || ue.StatusCode == 422) {
		return &ImageError{Err: err, Status: 422, Type: "invalid_request_error", Code: "upstream_prepare_rejected"}
	}
	raw, low = err.Error(), strings.ToLower(err.Error())
	return config.Lazy1(strings.Contains(low, "图片额度") || (strings.Contains(low, "no available") && strings.Contains(low, "image quota")), func() *ImageError {
		return &ImageError{Err: errors.New("no available image quota"), Status: 429, Type: "insufficient_quota", Code: "insufficient_quota"}
	}, func() *ImageError { return polErr(err, chatgpt.IsContentPolicyMessage(raw)) })
}
func applyMasks(images, masks [][]byte) [][]byte {
	if len(masks) == 0 {
		return images
	}
	toN := func(img image.Image) *image.NRGBA {
		n, ok := img.(*image.NRGBA)
		return lazy(ok && n.Bounds().Min == (image.Point{}), func() *image.NRGBA { return n }, lazy(!ok || n.Bounds().Min != (image.Point{}), func() *image.NRGBA { return imaging.Clone(img) }, nil))
	}
	out := make([][]byte, 0, len(images))
	for idx, data := range images {
		srcImg, e1 := imaging.Decode(bytes.NewReader(data))
		mskImg, e2 := imaging.Decode(bytes.NewReader(masks[min(idx, len(masks)-1)]))
		if e1 != nil || e2 != nil {
			out = append(out, data)
			continue
		}
		w, h := srcImg.Bounds().Dx(), srcImg.Bounds().Dy()
		do(mskImg.Bounds().Dx() != w || mskImg.Bounds().Dy() != h, func() { mskImg = imaging.Resize(mskImg, w, h, imaging.Box) })
		srcN, mskN, dst := toN(srcImg), toN(mskImg), image.NewNRGBA(image.Rect(0, 0, w, h))
		hasTrans := false
		for i := 3; i < len(mskN.Pix); i += 4 {
			if mskN.Pix[i] < 255 {
				hasTrans = true
				break
			}
		}
		sp, mp, dp := srcN.Pix, mskN.Pix, dst.Pix
		for y := range h {
			so, mo, doff := y*srcN.Stride, y*mskN.Stride, y*dst.Stride
			for x := range w {
				si, mi, di := so+x*4, mo+x*4, doff+x*4
				a := iff(hasTrans, mp[mi+3], uint8((19595*uint32(mp[mi])+38470*uint32(mp[mi+1])+7471*uint32(mp[mi+2])+1<<15)>>16))
				dp[di], dp[di+1], dp[di+2], dp[di+3] = sp[si], sp[si+1], sp[si+2], uint8((uint32(sp[si+3])*uint32(a)+127)/255)
			}
		}
		var buf bytes.Buffer
		buf.Grow(len(data))
		out = append(out, iff(fastPNGEncoder.Encode(&buf, dst) == nil, buf.Bytes(), data))
	}
	return out
}
func NewID(prefix string) string {
	var b [48]byte
	out := strconv.AppendUint(append(b[:0], prefix...), uint64(time.Now().UnixNano()), 36)
	return string(strconv.AppendUint(append(out, '_'), idCounter.Add(1), 36))
}
func codecForModel(model string) tokenizer.Codec {
	return config.Lazy1(model == "" || model == "auto" || strings.HasPrefix(model, "gpt-5") || strings.HasPrefix(model, "gpt-6") || strings.HasPrefix(model, "gpt-image"), func() tokenizer.Codec { return defaultCodec() }, func() tokenizer.Codec {
		cached, ok := modelCodecs.Load(model)
		return config.Lazy1(ok, func() tokenizer.Codec { return cached.(tokenizer.Codec) }, func() tokenizer.Codec {
			c, err := tokenizer.ForModel(tokenizer.Model(model))
			config.Steps(func() { do(err != nil || c == nil, func() { c = defaultCodec() }) }, func() { do(c != nil, func() { modelCodecs.Store(model, c) }) })
			return c
		})
	})
}
func countCached(c tokenizer.Codec, model, text string) int {
	if text == "" {
		return 0
	}
	var slot *atomic.Pointer[tokenMemoEntry]
	if len(text) <= 8192 {
		h := uint64(14695981039346656037)
		for i := 0; i < len(model); i++ {
			h = (h ^ uint64(model[i])) * 1099511628211
		}
		h *= 1099511628211
		for i := 0; i < len(text); i++ {
			h = (h ^ uint64(text[i])) * 1099511628211
		}
		slot = &tokenMemo[h&2047]
		if e := slot.Load(); e != nil && e.model == model && e.text == text {
			return e.n
		}
	}
	if c == nil {
		if c = codecForModel(model); c == nil {
			return 0
		}
	}
	n, _ := c.Count(text)
	if slot != nil {
		slot.Store(&tokenMemoEntry{model, text, n})
	}
	return n
}
func CountMessageTextTokens(messages []M, model string) int {
	c := codecForModel(model)
	if c == nil {
		return 3
	}
	total := 3
	for _, m := range messages {
		total += 3
		for k, v := range m {
			if k == "content" {
				total += countCached(c, model, messageText(v))
			} else if s, ok := v.(string); ok && s != "" {
				total += countCached(c, model, s)
			}
			if k == "name" {
				total++
			}
		}
	}
	return total
}
func CountMessageImageTokens(messages []M) int {
	total := 0
	for _, m := range messages {
		parts, _ := m["content"].([]any)
		for _, raw := range parts {
			if p, _ := raw.(M); p != nil {
				if d, ok := p["data"].([]byte); ok {
					total += imageInputTokens(d)
				}
			}
		}
	}
	return total
}
func ImageUsage(req ImageRequest, results []ImageResult) M {
	inText, inImgs, out := CountTextTokens(req.Prompt, req.Model), 0, 0
	for _, d := range req.Images {
		inImgs += imageInputTokens(d)
	}
	fw, fh := parseImageSize(req.Size)
	for _, r := range results {
		w, h := fw, fh
		if r.width > 0 && r.height > 0 {
			w, h = r.width, r.height
		} else if r.B64 != "" {
			got := false
			if len(r.B64) >= 32 && strings.HasPrefix(r.B64, "iVBORw0KGgo") {
				d := func(i int) (uint32, bool) {
					a, b, c, e := b64Lut[r.B64[i]], b64Lut[r.B64[i+1]], b64Lut[r.B64[i+2]], b64Lut[r.B64[i+3]]
					return uint32(a)<<18 | uint32(b)<<12 | uint32(c)<<6 | uint32(e), (a | b | c | e) >= 0
				}
				g0, o0 := d(20)
				g1, o1 := d(24)
				g2, o2 := d(28)
				if bw, bh := int((g0&0xffff)<<16|(g1>>8)&0xffff), int((g1&0xff)<<24|g2&0xffffff); o0 && o1 && o2 && bw > 0 && bh > 0 {
					w, h, got = bw, bh, true
				}
			}
			if !got {
				if bw, bh, ok := imageDimensions(base64.NewDecoder(base64.StdEncoding, strings.NewReader(r.B64))); ok {
					w, h = bw, bh
				}
			}
		}
		out += countGeneratedImageTokens(w, h, req.Quality)
	}
	return TokenUsage(inText, inImgs, 0, out)
}
func CompletionUsage(messages []M, output, model string) M {
	inText, inImgs, outText := CountMessageTextTokens(messages, model), CountMessageImageTokens(messages), CountTextTokens(output, model)
	in := inText + inImgs
	return M{"prompt_tokens": boxInt(in), "completion_tokens": boxInt(outText), "total_tokens": boxInt(in + outText), "prompt_tokens_details": M{"text_tokens": boxInt(inText), "image_tokens": boxInt(inImgs), "cached_tokens": boxInt(0), "audio_tokens": boxInt(0)}, "completion_tokens_details": M{"text_tokens": boxInt(outText), "image_tokens": boxInt(0), "reasoning_tokens": boxInt(0), "audio_tokens": boxInt(0), "accepted_prediction_tokens": boxInt(0), "rejected_prediction_tokens": boxInt(0)}}
}
func TokenUsage(inText, inImgs, outText, outImgs int) M {
	in, out := inText+inImgs, outText+outImgs
	return M{"input_tokens": boxInt(in), "output_tokens": boxInt(out), "total_tokens": boxInt(in + out), "input_tokens_details": inputTokenDetails{Text: inText, Image: inImgs}, "output_tokens_details": outputTokenDetails{Text: outText, Image: outImgs}}
}
func messageText(value any) string {
	if s, ok := value.(string); ok {
		return s
	}
	parts, _ := value.([]any)
	var sb strings.Builder
	for _, raw := range parts {
		p, _ := raw.(M)
		if (p["type"] == "text" || p["type"] == "input_text" || p["type"] == "output_text") && p["text"] != nil {
			sb.WriteString(fmt.Sprint(p["text"]))
		}
	}
	return sb.String()
}
func imageInputTokens(data []byte) int {
	w, h, ok := imageDimensionsBytes(data)
	return iff(ok, countImageInputTokens(w, h), 0)
}
func fastHeaderDims(b []byte) (int, int, bool) {
	if len(b) >= 24 && string(b[:8]) == "\x89PNG\r\n\x1a\n" {
		w, h := int(binary.BigEndian.Uint32(b[16:20])), int(binary.BigEndian.Uint32(b[20:24]))
		return w, h, w > 0 && h > 0
	}
	if len(b) >= 13 && (string(b[:6]) == "GIF87a" || string(b[:6]) == "GIF89a") {
		for i := 13 + iff(b[10]&0x80 != 0, 3*(1<<((b[10]&7)+1)), 0); i < len(b); {
			if b[i] == 0x2C {
				if i+9 <= len(b) {
					w, h := int(binary.LittleEndian.Uint16(b[i+5:i+7])), int(binary.LittleEndian.Uint16(b[i+7:i+9]))
					return w, h, w > 0 && h > 0
				}
				return 0, 0, false
			}
			if b[i] != 0x21 {
				return 0, 0, false
			}
			for i += 2; i < len(b); {
				sz := int(b[i])
				i++
				if sz == 0 {
					break
				}
				i += sz
			}
		}
	}
	return 0, 0, false
}
func imageDimensionsBytes(data []byte) (int, int, bool) {
	if len(data) == 0 {
		return 0, 0, false
	}
	if w, h, ok := fastHeaderDims(data); ok {
		return w, h, true
	}
	return imageDimensions(bytes.NewReader(data))
}
func imageDimensions(r io.Reader) (int, int, bool) {
	var head [6]byte
	n, _ := io.ReadFull(r, head[:])
	comb := io.MultiReader(bytes.NewReader(head[:n]), r)
	if n >= 3 && string(head[:3]) == "GIF" {
		f, err := gif.Decode(comb)
		return lazy(err == nil, func() int { return f.Bounds().Dx() }, 0), lazy(err == nil, func() int { return f.Bounds().Dy() }, 0), err == nil && !f.Bounds().Empty()
	}
	cfg, _, err := image.DecodeConfig(comb)
	return cfg.Width, cfg.Height, err == nil && cfg.Width > 0 && cfg.Height > 0
}
func countImageInputTokens(width, height int) int {
	if width <= 0 || height <= 0 {
		return 0
	}
	var slot *atomic.Uint64
	var tag uint64
	if width <= 65535 && height <= 65535 {
		tag = uint64(width)<<48 | uint64(height)<<32
		slot = &dimTokenMemo[((uint32(width)*2654435761)^uint32(height))&511]
		if v := slot.Load(); v&0xffffffff00000000 == tag {
			return int(v & 0xffff)
		}
	}
	rw, rh := float64(width), float64(height)
	sc := min(1.0, 2048/max(rw, rh))
	rw, rh = rw*sc, rh*sc
	if imagePatchCount(rw, rh) > 1536 {
		sh := math.Sqrt(32 * 32 * 1536 / (rw * rh))
		wu, hu := rw*sh/32, rh*sh/32
		sh *= min(math.Floor(wu)/wu, math.Floor(hu)/hu)
		rw, rh = rw*sh, rh*sh
	}
	n := int(math.Ceil(min(float64(imagePatchCount(max(1, rw), max(1, rh))), 1536) * 1.62))
	if slot != nil {
		slot.Store(tag | uint64(n))
	}
	return n
}
func countGeneratedImageTokens(width, height int, quality string) int {
	mult := iff(quality == "low", 17.0/64, iff(quality == "high" || quality == "hd", 65.0/16, 33.0/32))
	return lazy(width > 0 && height > 0, func() int { return int(math.Ceil(float64(imagePatchCount(float64(width), float64(height))) * mult)) }, 0)
}
func parseImageSize(s string) (int, int) {
	span := func(i int) (int, int, int) {
		for i < len(s) && (s[i] < '0' || s[i] > '9') {
			i++
		}
		j, n := i, 0
		for j < len(s) && s[j] >= '0' && s[j] <= '9' {
			n, j = n*10+int(s[j]-'0'), j+1
		}
		return i, j, n
	}
	for pos := 0; pos < len(s); {
		i, j, w := span(pos)
		if j-i >= 2 && j-i <= 5 {
			k, l, h := span(j)
			if k > j && l-k >= 2 && l-k <= 5 && w > 0 && h > 0 {
				return w, h
			}
		}
		pos = j + 1
	}
	return 1024, 1024
}
func logJSONEvent(payload M) {
	var buf, enc, _v0 = bytes.Buffer{}, (*json.Encoder)(nil), false
	config.Steps(func() { enc = json.NewEncoder(&buf); enc.SetEscapeHTML(false); _v0 = enc.Encode(payload) == nil }, func() { do(_v0, func() { log.Println(strings.TrimRight(buf.String(), "\r\n")) }) })
}
func logJSONIf(ok bool, payload M) { do(ok, func() { logJSONEvent(payload) }) }
func buildAIReviewURL(baseURL string) string {
	t := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	low := strings.ToLower(t)
	return iff(t == "", "", iff(strings.HasSuffix(low, "/chat/completions"), t, iff(strings.HasSuffix(low, "/v1"), t+"/chat/completions", t+"/v1/chat/completions")))
}
func classifyReviewDecision(raw string) (string, string) {
	norm := strings.ToLower(strings.TrimSpace(strings.Trim(strings.TrimSpace(thinkBlockPattern.ReplaceAllString(raw, "")), "*`\"' \t\r\n.。!！:：")))
	return config.Lazy2(norm == "", func() (string, string) { return "", "" }, func() (string, string) {
		tokens := strings.FieldsFunc(norm, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsNumber(r) })
		for i := len(tokens) - 1; i >= 0; i-- {
			if (tokens[i]) == ("allow") || (tokens[i]) == ("通过") || (tokens[i]) == ("允许") {
				return "allow", norm
			} else if (tokens[i]) == ("reject") || (tokens[i]) == ("deny") || (tokens[i]) == ("拒绝") || (tokens[i]) == ("不允许") || (tokens[i]) == ("违规") || (tokens[i]) == ("禁止") {
				return "reject", norm
			}
		}
		return config.Lazy2(len(tokens) > 0 && (allowWords[tokens[0]] || rejectWords[tokens[0]]), func() (string, string) { return iff(allowWords[tokens[0]], "allow", "reject"), norm }, func() (string, string) {
			hasPfx := func(ps ...string) bool {
				return slices.ContainsFunc(ps, func(p string) bool { return strings.HasPrefix(norm, p) })
			}
			return iff(hasPfx("不允许", "拒绝", "违规", "禁止"), "reject", iff(hasPfx("通过", "允许", "安全"), "allow", "")), norm
		})
	})
}
func buildReviewContent(prompt, reviewText string, images []ReviewImage, reviewImages bool) (any, int) {
	var imgParts []M
	for _, img := range images[:iff(reviewImages, min(len(images), 4), 0)] {
		if len(img.Data) == 0 {
			continue
		}
		u, ok := "", false
		cfg, _, err := image.DecodeConfig(bytes.NewReader(img.Data))
		if err == nil && (cfg.Width > 1024 || cfg.Height > 1024 || len(img.Data) > 512<<10) {
			dec, e := imaging.Decode(bytes.NewReader(img.Data))
			if e == nil {
				var buf bytes.Buffer
				do(jpeg.Encode(&buf, imaging.Fit(dec, 1024, 1024, imaging.Lanczos), &jpeg.Options{Quality: 80}) == nil && buf.Len() > 0, func() { u, ok = "data:image/jpeg;base64,"+base64.StdEncoding.EncodeToString(buf.Bytes()), true })
			}
		}
		if !ok && len(img.Data) <= 4<<20 {
			var mt, det, _v0, _v1 = "", "", false, ""
			config.Steps(func() { mt = strings.TrimSpace(strings.Split(img.MIME, ";")[0]) }, func() { det = strings.TrimSpace(strings.Split(http.DetectContentType(img.Data), ";")[0]) }, func() { _v0 = !strings.HasPrefix(strings.ToLower(mt), "image/") }, func() { _v1 = iff(strings.HasPrefix(strings.ToLower(det), "image/"), det, "image/png") }, func() { setVal(_v0, &mt, _v1) }, func() { u, ok = "data:"+mt+";base64,"+base64.StdEncoding.EncodeToString(img.Data), true })
		}
		do(ok, func() { imgParts = append(imgParts, M{"type": "image_url", "image_url": M{"url": u}}) })
	}
	text := prompt + iff(strings.TrimSpace(reviewText) != "", "\n\n用户请求:\n"+reviewText, "")
	return iff[any](len(imgParts) > 0, append([]M{{"type": "text", "text": text + "\n\n请同时审核附带的参考图片与文本内容，只回答 ALLOW 或 REJECT。"}}, imgParts...), fmt.Sprintf("%s\n\n用户请求:\n%s\n\n只回答 ALLOW 或 REJECT。", prompt, reviewText)), len(imgParts)
}
func (s *AIService) TextReviewEnabled() bool {
	return s != nil && s.config != nil && s.config.AIReviewSettings().Enabled && s.config.AIReviewSettings().Scope == "all"
}
func (s *AIService) ReviewImageRequest(ctx Ctx, req ImageRequest, callLog *CallLog) error {
	var imgs []ReviewImage
	for i, d := range req.Images {
		do(len(d) > 0, func() { imgs = append(imgs, ReviewImage{d, imageValue(req.ImageMIMEs, i, "")}) })
	}
	return s.reviewRequest(ctx, "image", req.Prompt, imgs, callLog)
}
func (s *AIService) ReviewTextMessages(ctx Ctx, messages []M, callLog *CallLog) error {
	return lazy(s.TextReviewEnabled(), func() error {
		var parts, imgs = []string(nil), []ReviewImage(nil)
		for _, msg := range messages {
			switch c := msg["content"].(type) {
			case string:
				t := strings.TrimSpace(c)
				do(t != "", func() { parts = append(parts, t) })
			case []any:
				for _, raw := range c {
					p, _ := raw.(M)
					for _, k := range []string{"text", "input_text"} {
						t := strings.TrimSpace(strFromMap(p, k))
						do(t != "", func() { parts = append(parts, t) })
					}
					d, ok := p["data"].([]byte)
					do(ok && len(d) > 0, func() { imgs = append(imgs, ReviewImage{d, strFromMap(p, "mime")}) })
				}
			}
		}
		return s.reviewRequest(ctx, "text", strings.Join(parts, "\n"), imgs, callLog)
	}, nil)
}
func buildAIReviewPayload(ep, model string, content any) (M, string, int) {
	short := strings.ToLower(strings.TrimSpace(model))
	if i := strings.LastIndex(short, "/"); i >= 0 {
		short = short[i+1:]
	}
	hasPrefix := func(p string) bool {
		return short == p || strings.HasPrefix(short, p+"-") || strings.HasPrefix(short, p+".")
	}
	o1 := hasPrefix("o1")
	openAIReasoning := o1 || hasPrefix("o3") || hasPrefix("o4") || hasPrefix("gpt-5") || hasPrefix("gpt-6")
	tokKey := iff(openAIReasoning || strings.Contains(strings.ToLower(ep), "api.groq.com"), "max_completion_tokens", "max_tokens")
	maxTokens, effort := aiReviewDefaultMaxTokens, ""
	switch {
	case strings.HasPrefix(short, "qwen3") && !strings.Contains(short, "thinking") && !strings.Contains(short, "instruct"):
		effort = "none"
	case (openAIReasoning && !o1) || hasPrefix("gpt-oss"):
		effort, maxTokens = "low", aiReviewReasoningLowMaxTokens
	case o1 || strings.HasPrefix(short, "qwq") || strings.Contains(short, "reasoner") || strings.Contains(short, "thinking") || strings.Contains(short, "-r1") || short == "r1":
		maxTokens = aiReviewFallbackMaxTokens
	}
	body := M{"model": model, "messages": []M{{"role": "user", "content": content}}, tokKey: maxTokens}
	if !openAIReasoning {
		body["temperature"] = 0
	}
	if effort != "" {
		body["reasoning_effort"] = effort
	}
	return body, tokKey, maxTokens
}
func (s *AIService) evalAIReview(ctx Ctx, ep, key, model string, content any) (decRaw, kind, norm, preview, stage string, code int, err error) {
	cl := &http.Client{Timeout: aiReviewTimeout}
	do(s != nil && s.proxy != nil, func() { cl = s.proxy.Client("", false, true) })
	return s.evalAIReviewWithClient(ctx, cl, ep, key, model, content)
}
func (s *AIService) evalAIReviewWithClient(ctx Ctx, cl *http.Client, ep, key, model string, content any) (decRaw, kind, norm, preview, stage string, code int, err error) {
	reqCtx, cancel := context.WithTimeout(ctx, aiReviewTimeout)
	defer cancel()
	clean := func(v string) string { return strings.ReplaceAll(v, key, "[REDACTED]") }
	body, tokKey, maxTokens := buildAIReviewPayload(ep, model, content)
	swappedTokKey, retriedLength := false, false
	for attempt := 0; attempt < 4; attempt++ {
		decRaw, kind, norm, preview = "", "", "", ""
		payload, _ := json.Marshal(body)
		raw, statusCode, rerr := doHTTP(reqCtx, cl, "POST", ep, http.Header{"Authorization": {"Bearer " + key}, "Content-Type": {"application/json"}}, bytes.NewReader(payload), 4<<20)
		code = statusCode
		if rerr != nil {
			return "", "", "", "", "req", code, errors.New(clean(redactProxy(rerr.Error())))
		}
		if code < 200 || code >= 300 {
			var f struct{ Error struct{ Message string } }
			_ = json.Unmarshal(raw, &f)
			if code == http.StatusBadRequest {
				lowErr, changed := strings.ToLower(cmp.Or(f.Error.Message, string(raw))), false
				if _, has := body["reasoning_effort"]; has && strings.Contains(lowErr, "reasoning_effort") {
					delete(body, "reasoning_effort")
					if maxTokens < aiReviewFallbackMaxTokens {
						maxTokens = aiReviewFallbackMaxTokens
						body[tokKey] = maxTokens
					}
					changed = true
				}
				if !swappedTokKey {
					if _, has := body["max_tokens"]; has && strings.Contains(lowErr, "max_tokens") {
						delete(body, "max_tokens")
						tokKey = "max_completion_tokens"
						body[tokKey] = maxTokens
						swappedTokKey, changed = true, true
					} else if _, has := body["max_completion_tokens"]; has && strings.Contains(lowErr, "max_completion_tokens") {
						delete(body, "max_completion_tokens")
						tokKey = "max_tokens"
						body[tokKey] = maxTokens
						swappedTokKey, changed = true, true
					}
				}
				if _, has := body["temperature"]; has && strings.Contains(lowErr, "temperature") {
					delete(body, "temperature")
					changed = true
				}
				if changed {
					continue
				}
			}
			return "", "", "", "", "req", code, fmt.Errorf("AI 审核 HTTP %d: %s", code, cmp.Or(truncatePreview(clean(f.Error.Message), 300), http.StatusText(code)))
		}
		preview = truncatePreview(clean(string(raw)), 300)
		var parsed any
		jerr := json.Unmarshal(raw, &parsed)
		if jerr != nil {
			return "", "", "", preview, "json", code, jerr
		}
		root, _ := parsed.(M)
		choices, _ := root["choices"].([]any)
		ok, finishReason := false, ""
		if len(choices) > 0 {
			first, _ := choices[0].(M)
			finishReason = strings.ToLower(strings.TrimSpace(strFromMap(first, "finish_reason")))
			msg, _ := first["message"].(M)
			switch v := msg["content"].(type) {
			case nil:
			case string:
				decRaw, ok = strings.TrimSpace(v), true
			case []any:
				var parts []string
				each(v, func(it any) {
					var p, t = M(nil), ""
					config.Steps(func() { p, _ = it.(M); t = strings.TrimSpace(strFromMap(p, "text")) }, func() { do(t != "", func() { parts = append(parts, t) }) })
				})
				decRaw, ok = strings.Join(parts, "\n"), len(parts) > 0
			default:
				decRaw, ok = strings.TrimSpace(fmt.Sprint(v)), true
			}
		}
		if ok {
			kind, norm = classifyReviewDecision(decRaw)
		}
		if !retriedLength && finishReason == "length" && (!ok || kind == "") && maxTokens < aiReviewFallbackMaxTokens {
			retriedLength = true
			maxTokens = aiReviewFallbackMaxTokens
			body[tokKey] = maxTokens
			continue
		}
		if !ok {
			return "", "", "", preview, "shape", code, errors.New("审核响应缺少 choices[0].message.content")
		}
		return decRaw, kind, norm, preview, iff(kind == "", "ambig", "ok"), code, nil
	}
	return "", "", "", "", "req", code, errors.New("AI 审核请求重试次数超限")
}
func (s *AIService) reviewRequest(ctx Ctx, scope, text string, images []ReviewImage, callLog *CallLog) error {
	if s == nil || s.config == nil {
		return nil
	}
	st := s.config.AIReviewSettings()
	hasText := strings.TrimSpace(text) != ""
	hasImages := st.ReviewImages && len(images) > 0
	if !st.Enabled || (scope == "text" && st.Scope != "all") || (!hasText && !hasImages) {
		return nil
	}
	ep, key, model := buildAIReviewURL(st.BaseURL), strings.TrimSpace(st.APIKey), strings.TrimSpace(st.Model)
	if ep == "" || key == "" || model == "" {
		err := &ReviewError{errors.New("AI 审核配置不完整，请检查 Base URL、API Key 和 Model"), 400, "invalid_request_error", "ai_review_config_incomplete"}
		callLog.Add("AI 审核配置不完整", M{"error": err.Error()})
		return err
	}
	stripped := 0
	cleanStr := base64DataURIPattern.ReplaceAllStringFunc(text, func(string) string { stripped++; return "[image]" })
	rs, half := []rune(cleanStr), (maxReviewTextRunes-len([]rune(reviewTruncationMarker)))/2
	revText := lazy(len(rs) > maxReviewTextRunes, func() string { return string(rs[:half]) + reviewTruncationMarker + string(rs[len(rs)-half:]) }, cleanStr)
	trunc := max(0, iff(len(rs) > maxReviewTextRunes, len(rs)-2*half, 0))
	logJSONIf(stripped > 0 || trunc > 0, M{"event": "ai_review_text_sanitized", "original_text_len": len(text), "review_text_len": len(revText), "base64_blocks_stripped": stripped, "truncated_chars": trunc})
	prompt := cmp.Or(strings.TrimSpace(st.Prompt), DefaultAIReviewPrompt)
	if hasText {
		content, _ := buildReviewContent(prompt, revText, nil, false)
		if err := s.reviewOnce(ctx, st, ep, key, model, content, 0, "text", scope, len(images), callLog); err != nil {
			return err
		}
	}
	if hasImages {
		content, attached := buildReviewContent(prompt, revText, images, true)
		return s.reviewOnce(ctx, st, ep, key, model, content, attached, "image", scope, len(images), callLog)
	}
	return nil
}
func (s *AIService) reviewOnce(ctx Ctx, st config.AIReviewSettings, ep, key, model string, content any, attached int, target, scope string, imageCount int, callLog *CallLog) error {
	onFailure := func(ev M) error {
		ev["target"] = target
		if err := ctx.Err(); err != nil {
			return err
		}
		logJSONEvent(ev)
		callLog.Add("AI 审核异常", M{"target": target, "event": ev["event"], "fail_open": st.FailOpen, "error": ev["error"]})
		if st.FailOpen {
			return nil
		}
		return &ReviewError{errors.New("AI 审核服务暂时不可用，请稍后重试"), 503, "server_error", "ai_review_unavailable"}
	}
	if target == "image" && attached == 0 {
		return onFailure(M{"event": "ai_review_image_preparation_failed", "error": "所有待审核图片均无法处理", "scope": scope, "image_count": imageCount})
	}
	decRaw, kind, norm, preview, stage, code, err := s.evalAIReview(ctx, ep, key, model, content)
	if stage == "ok" {
		if kind == "allow" {
			callLog.Add("AI 审核通过", M{"target": target, "model": model, "attached_images": attached})
			return nil
		}
		logJSONEvent(M{"event": "ai_review_rejected", "scope": scope, "target": target, "model": model, "attached_images": attached, "decision": truncatePreview(norm, 100)})
		callLog.Add("AI 审核未通过", M{"target": target, "model": model, "attached_images": attached})
		return &ReviewError{errors.New("AI 审核未通过，拒绝本次任务"), 400, "invalid_request_error", "content_policy_violation"}
	}
	evs := map[string]M{
		"req":   {"event": "ai_review_request_failed", "status_code": code, "error": errStr(err), "scope": scope, "attached_images": attached},
		"json":  {"event": "ai_review_response_not_json", "status_code": code, "body_preview": preview, "error": errStr(err)},
		"shape": {"event": "ai_review_malformed_response", "error": errStr(err), "status_code": code, "body_preview": preview},
		"ambig": {"event": "ai_review_ambiguous_decision", "decision": truncatePreview(decRaw, 100)},
	}
	return onFailure(evs[stage])
}
func (s *AIService) TestAIReview(ctx Ctx, promptText string) M {
	var started, st, ep, key, model, content, _v0, _v1 = time.Time{}, config.AIReviewSettings{}, "", "", "", any(nil), "", ""
	started = time.Now()
	out := func(ok bool, dec, raw string, err any) M {
		return M{"ok": ok, "decision": dec, "raw": raw, "latency_ms": time.Since(started).Milliseconds(), "error": err}
	}
	return config.Lazy1(s == nil || s.config == nil, func() M { return out(false, "", "", "配置未初始化") }, func() M {
		config.Steps(func() { st = s.config.AIReviewSettings(); ep = buildAIReviewURL(st.BaseURL) }, func() { key = strings.TrimSpace(st.APIKey); model = strings.TrimSpace(st.Model) })
		return config.Lazy1(ep == "" || key == "" || model == "", func() M { return out(false, "", "", "请先填写 Base URL、API Key 和 Model") }, func() M {
			config.Steps(func() { _v0 = cmp.Or(strings.TrimSpace(st.Prompt), DefaultAIReviewPrompt) }, func() { _v1 = cmp.Or(strings.TrimSpace(promptText), "画一只在阳光下打盹的橘猫") }, func() { content, _ = buildReviewContent(_v0, _v1, nil, false) })
			decRaw, kind, _, preview, stage, code, err := s.evalAIReview(ctx, ep, key, model, content)
			if (stage) == ("req") {
				return out(false, "", "", err.Error())
			} else if (stage) == ("json") {
				return out(false, "", preview, fmt.Sprintf("响应不是有效 JSON (HTTP %d)", code))
			} else if (stage) == ("shape") {
				return out(false, "", preview, fmt.Sprintf("响应缺少 choices[0].message.content (HTTP %d)", code))
			} else if (stage) == ("ambig") {
				return out(false, "ambiguous", truncatePreview(decRaw, 120), "模型未返回明确的 ALLOW 或 REJECT 判定")
			}
			return out(true, kind, truncatePreview(decRaw, 120), nil)
		})
	})
}
func NewAccountService(r *Repo, p *ProxyService) *AccountService {
	return &AccountService{repo: r, proxy: p, locks: map[string]*sync.Mutex{}}
}

func (s *AccountService) List(ctx Ctx, page, pageSize int, query, accountType, status string) ([]Acc, int64, []string, error) {
	if s.DynamicScheduling() {
		return s.repo.AccountPageWithLimit(ctx, page, pageSize, query, accountType, status, s.DailyLimit(), time.Now().UTC())
	}
	return s.repo.AccountPage(ctx, page, pageSize, query, accountType, status)
}
func (s *AccountService) Summary(ctx Ctx) (map[string]int64, error) {
	if s.DynamicScheduling() {
		return s.repo.AccountSummaryWithLimit(ctx, s.DailyLimit(), time.Now().UTC())
	}
	return s.repo.AccountSummary(ctx)
}
func (s *AccountService) Account(c Ctx, t string) (Acc, error) {
	return s.repo.AccountByEmail(c, tokenEmail(t))
}
func (s *AccountService) Update(c Ctx, t string, v M) (Acc, error) {
	s.schedulingMu.RLock()
	defer s.schedulingMu.RUnlock()
	if status, ok := v["status"]; ok {
		if err := validateAccountStatus(status, s.DynamicScheduling()); err != nil {
			return Acc{}, err
		}
	}
	if quota, ok := v["quota"].(int); ok {
		if quota < 0 {
			return Acc{}, errors.New("额度不能为负数")
		}
		v["remaining"] = quota
	}
	return s.repo.UpdateAccount(c, tokenEmail(t), v)
}
func (s *AccountService) RefreshQuota(c Ctx, t string) (Acc, error) { return s.remoteInfo(c, t) }

func (s *AccountService) RecordTextError(c Ctx, t string, err error) {
	_, _ = s.repo.UpdateAccount(c, tokenEmail(t), M{"last_error": redactProxy(err.Error())})
}
func (s *AccountService) withTextClient(ctx Ctx, cfg config.RuntimeSettings, model string, accountTypes map[string]bool, callLog *CallLog, fn func(*chatgpt.OpenAIBackendAPI, string) (bool, error)) error {
	if callLog != nil && len(callLog.identity.Plans) > 0 {
		allowed := make(map[string]bool, len(callLog.identity.Plans))
		for _, p := range callLog.identity.Plans {
			allowed[p] = accountTypes == nil || accountTypes[p]
		}
		accountTypes = allowed
	}
	excluded, tried := map[string]bool{}, map[string]bool{}
	var retryToken string
	for {
		tok := retryToken
		retryToken = ""
		retrying := tok != ""
		if !retrying {
			qdb := s.repo.DB(ctx).Where("access_token <> '' AND email IS NOT NULL AND email <> '' AND status NOT IN ?", repository.InactiveStatuses)
			if accountTypes != nil {
				types := []string{}
				for t, ok := range accountTypes {
					if ok {
						types = append(types, t)
					}
				}
				if len(types) == 0 {
					return fmt.Errorf("model %q is not available to any active account", model)
				}
				qdb = qdb.Where("type IN ?", types)
			}
			var exEmails []string
			for t, ex := range excluded {
				if e := tokenEmail(t); ex && e != "" {
					exEmails = append(exEmails, e)
				}
			}
			if len(exEmails) > 0 {
				qdb = qdb.Where("email NOT IN ?", exEmails)
			}
			selItem, qerr := repository.First[Acc](qdb.Order("COALESCE(last_used_at, '') ASC, id ASC"))
			if qerr != nil {
				if errors.Is(qerr, repository.ErrNotFound) {
					return fmt.Errorf("model %q is not available to any active account", model)
				}
				return qerr
			}
			nextTok, rerr := s.RefreshToken(ctx, selItem.AccessToken, false)
			if rerr != nil {
				tok = selItem.AccessToken
			} else {
				tok = nextTok
			}
		}
		tried[tok] = true
		acc, err := s.Account(ctx, tok)
		if err != nil {
			return err
		}
		if acc.Status == "禁用" || acc.Status == "异常" || (accountTypes != nil && !accountTypes[acc.Type]) {
			excluded[tok] = true
			continue
		}
		email := ptrStr(acc.Email)
		if tokenEmail(tok) != "" {
			_ = s.repo.DB(ctx).Model(&Acc{}).Where("email = ?", tokenEmail(tok)).Update("last_used_at", time.Now().UTC().Format(time.RFC3339)).Error
		}
		callLog.Update(M{"account_email": email})
		callLog.Add("已选择上游账号", M{"account_email": email})
		cl := chatgpt.NewOpenAIBackendAPIFromSnapshot(tok, acc.Proxy, s.proxy, cfg).WithAccountID(acc.AccountID)
		if s.backendBaseURL != "" {
			cl.WithBaseURL(s.backendBaseURL)
		}
		canRetry, err := fn(cl, email)
		if err == nil {
			return nil
		}
		s.RecordTextError(ctx, tok, err)
		if !canRetry || !invalidTokenError(err) {
			return err
		}
		if retrying {
			s.MarkInvalidIfTokenMatches(ctx, acc.ID, tok, err.Error())
			excluded[tok] = true
			continue
		}
		refreshed, authFailed, rerr := s.RefreshAfterUnauthorized(ctx, tok)
		if rerr == nil && refreshed != "" && refreshed != tok && !tried[refreshed] {
			retryToken = refreshed
			continue
		}
		if authFailed {
			s.MarkInvalidIfTokenMatches(ctx, acc.ID, tok, err.Error())
		}
		excluded[tok] = true
	}
}
func (s *AccountService) Add(ctx Ctx, items []Acc) (added, skipped, refreshed int, refreshErrors []MS, err error) {
	now := time.Now().UTC().Format(time.RFC3339)
	deduped := make(map[string]Acc, len(items))
	dupSkipped := 0
	var unique []Acc
	var updated int
	if err = func() error {
		s.schedulingMu.RLock()
		defer s.schedulingMu.RUnlock()
		dynamic := s.DynamicScheduling()
		for _, it := range items {
			if err := applyTokenClaims(&it); err != nil {
				return err
			}
			if _, dup := deduped[*it.Email]; dup {
				dupSkipped++
			}
			cur, e := s.repo.AccountByEmail(ctx, *it.Email)
			if e == nil {
				it = mergeImportedAccount(cur, it)
			} else if !errors.Is(e, repository.ErrNotFound) {
				return e
			}
			it.CreatedAt = cmp.Or(it.CreatedAt, now)
			it.Status = cmp.Or(it.Status, "正常")
			if dynamic && it.Status == "限流" {
				it.Status = "正常"
			}
			if err := validateAccountStatus(it.Status, dynamic); err != nil {
				return err
			}
			it.Type = cmp.Or(it.Type, "free")
			deduped[*it.Email] = it
		}
		unique = slices.Collect(maps.Values(deduped))
		save := s.repo.SaveAccounts
		if dynamic {
			save = s.repo.SaveDynamicAccounts
		}
		var saveErr error
		added, updated, saveErr = save(ctx, unique)
		return saveErr
	}(); err != nil {
		return 0, 0, 0, nil, err
	}
	refreshed, refreshErrors = s.Refresh(ctx, mapTo(unique, func(it Acc) string { return it.AccessToken }))
	return added, updated + dupSkipped, refreshed, refreshErrors, nil
}
func (s *AccountService) Delete(ctx Ctx, tokens []string) (int64, error) {
	var emails []string
	each(tokens, func(tok string) { e := tokenEmail(tok); do(e != "", func() { emails = append(emails, e) }) })
	return config.Lazy2(len(emails) == 0, func() (int64, error) { return 0, nil }, func() (int64, error) {
		res := s.repo.DB(ctx).Where("email <> '' AND email IN ?", emails).Delete(&Acc{})
		return res.RowsAffected, res.Error
	})
}
func (s *AccountService) RefreshToken(ctx Ctx, token string, force bool) (string, error) {
	email := tokenEmail(token)
	if email == "" {
		return "", repository.ErrNotFound
	}
	failedToken := ""
	if force {
		failedToken = token
	}
	next, _, err := s.refreshTokenForEmail(ctx, email, failedToken, force, 24*time.Hour)
	if next != "" {
		return next, nil
	}
	return token, err
}
func (s *AccountService) ImageToken(ctx Ctx, routes, plans []string) (string, error) {
	attempted := map[string]bool{}
	for attempts := 0; attempts < 20; {
		sel, acquired, err := s.repo.AcquireImageAccount(ctx, routes, plans, max(1, s.proxy.config.Snapshot().Image.AccountConcurrency), attempted)
		if err != nil {
			return "", err
		}
		if !acquired {
			avail, err := s.repo.ImageAccountAvailable(ctx, routes, plans, attempted)
			if err != nil {
				return "", err
			}
			if !avail {
				if authErr := s.checkImageAuthorization(ctx, repository.ImageSelectFilter{Routes: routes, Plans: plans}); authErr != nil {
					return "", authErr
				}
				return "", fmt.Errorf("当前没有可用图片额度（已尝试 %d 个账号）", len(attempted))
			}
			t := time.NewTimer(time.Second)
			select {
			case <-ctx.Done():
				t.Stop()
				return "", ctx.Err()
			case <-t.C:
			}
			continue
		}
		attempts++
		if sel.Email != nil {
			attempted[*sel.Email] = true
		}
		acc, err := s.refreshAccountInfo(ctx, sel.AccessToken, false)
		if err == nil && acc.Status == "正常" && acc.Quota > 0 && (acc.IsCodex || slices.Contains(routes, "web")) && (len(plans) == 0 || slices.Contains(plans, acc.Type)) {
			return acc.AccessToken, nil
		}
		rerr := s.repo.ReleaseImageAccountByID(context.WithoutCancel(ctx), sel.ID)
		if rerr != nil || ctx.Err() != nil {
			return "", cmp.Or(rerr, ctx.Err())
		}
	}
	return "", fmt.Errorf("当前没有可用图片额度（已尝试 %d 个账号）", len(attempted))
}
func (s *AccountService) Refresh(ctx Ctx, tokens []string) (int, []MS) {
	var mu, wait = sync.Mutex{}, sync.WaitGroup{}
	refreshed, failures, slots := 0, []MS{}, make(chan struct{}, 8)
	for _, tok := range tokens {
		slots <- struct{}{}
		wait.Go(func() {
			defer func() { <-slots }()
			item, err := s.remoteInfo(ctx, tok)
			mu.Lock()
			defer mu.Unlock()
			do(err != nil, func() { failures = append(failures, MS{"token": maskTok(tok), "error": redactErr(err)}) })
			do(err == nil && item.AccessToken != "", func() { refreshed++ })
		})
	}
	wait.Wait()
	return refreshed, failures
}
func (s *AccountService) RefreshAll(ctx Ctx) (n int, errs []MS, err error) {
	items, err := repository.All[Acc](s.repo.DB(ctx).Where("status NOT IN ?", repository.InactiveStatuses).Order("id"))
	do(err == nil, func() { n, errs = s.Refresh(ctx, mapTo(items, func(it Acc) string { return it.AccessToken })) })
	return n, errs, err
}
func (s *AccountService) remoteInfo(ctx Ctx, token string) (Acc, error) {
	return s.refreshAccountInfo(ctx, token, s.DynamicScheduling())
}
func (s *AccountService) refreshAccountInfo(ctx Ctx, token string, dynamic bool) (Acc, error) {
	var remaining int
	var resetAfter string
	var client *chatgpt.OpenAIBackendAPI
	item, err := s.withAccountBackend(ctx, token, func(active *chatgpt.OpenAIBackendAPI) error {
		client = active
		var qerr error
		remaining, resetAfter, qerr = client.QuotaInfo(ctx)
		return qerr
	})
	if err != nil {
		return Acc{}, err
	}
	if dynamic {
		planType, accountID, planErr := client.AccountPlan(ctx)
		if planErr != nil {
			planErr = fmt.Errorf("套餐查询失败，%w", planErr)
		}
		updated, saveErr := s.repo.RecordAccountHealthCheck(ctx, item.ID, planType, accountID, remaining, resetAfter, planErr)
		return updated, errors.Join(planErr, saveErr)
	}
	s.schedulingMu.RLock()
	defer s.schedulingMu.RUnlock()
	if s.DynamicScheduling() {
		return s.repo.RecordAccountHealthCheck(ctx, item.ID, "", "", remaining, resetAfter, nil)
	}
	return s.repo.RecordStaticQuota(ctx, item.ID, remaining, resetAfter)
}
func oauthErrorDetail(res M, body []byte) string {
	return truncatePreview(cmp.Or(strFromMap(res, "error_description"), strFromMap(res, "error"), strFromMap(res, "message"), string(body)), 300)
}
func parseJWTClaims(token string) (claims M, err error) {
	var _v2 = false
	var parts, payload = ([]string)(nil), ([]byte)(nil)
	config.Steps(func() { parts = strings.Split(token, ".") }, func() { err = iff(len(parts) != 3, errors.New("access_token 声明格式不正确"), nil) })
	run(&err, func() { payload, err = base64.RawURLEncoding.DecodeString(parts[1]) }, func() { _v2 = json.Unmarshal(payload, &claims) != nil }, func() { setVal(_v2, &err, errors.New("access_token 声明解析失败")) })
	return claims, err
}
func tokenClaims(token string) M { c, _ := parseJWTClaims(token); return c }
func tokenEmail(token string) string {
	p, _ := tokenClaims(token)["https://api.openai.com/profile"].(M)
	return strings.TrimSpace(strFromMap(p, "email"))
}
func (s *AccountService) RemoveInvalid(ctx Ctx, t string) {
	email := tokenEmail(t)
	if email == "" {
		return
	}
	item, err := s.repo.AccountByEmail(ctx, email)
	if err != nil {
		return
	}
	s.MarkInvalidIfTokenMatches(ctx, item.ID, t, "")
}
func invalidTokenError(err error) bool {
	var ue *chatgpt.UpstreamHTTPError
	return err != nil && (errors.Is(err, chatgpt.ErrTokenInvalidated) || (errors.As(err, &ue) && ue.StatusCode == 401))
}
func mergeImportedAccount(cur, in Acc) Acc {
	return Acc{ID: cur.ID, AccessToken: in.AccessToken, RefreshToken: cmp.Or(in.RefreshToken, cur.RefreshToken), IDToken: cmp.Or(in.IDToken, cur.IDToken), Email: cmp.Or(in.Email, cur.Email), UserID: cmp.Or(in.UserID, cur.UserID), AccountID: cmp.Or(in.AccountID, cur.AccountID), Type: cmp.Or(in.Type, cur.Type), IsCodex: in.IsCodex, Status: cmp.Or(in.Status, cur.Status), Quota: cmp.Or(in.Quota, cur.Quota), Proxy: cmp.Or(in.Proxy, cur.Proxy), Remaining: cmp.Or(in.Remaining, cur.Remaining), ResetAfter: cmp.Or(in.ResetAfter, cur.ResetAfter), Success: cmp.Or(in.Success, cur.Success), Fail: cmp.Or(in.Fail, cur.Fail), LastUsedAt: cmp.Or(in.LastUsedAt, cur.LastUsedAt), LastRefreshAt: cmp.Or(in.LastRefreshAt, cur.LastRefreshAt), LastError: cmp.Or(in.LastError, cur.LastError), CreatedAt: cmp.Or(in.CreatedAt, cur.CreatedAt), ImageInflight: cmp.Or(in.ImageInflight, cur.ImageInflight)}
}
func applyTokenClaims(item *Acc) error {
	return applyTokenClaimsWithDefaultPlan(item, "free")
}
func (h *Hub) OAuthStart(email string) MS {
	rs := func(sz int) string {
		b := make([]byte, sz)
		_, _ = rand.Read(b)
		return base64.RawURLEncoding.EncodeToString(b)
	}
	verifier, id := rs(64), newUUID32()
	sum, state := sha256.Sum256([]byte(verifier)), id+"."+rs(16)
	params := url.Values{"issuer": {openAIAuthBase}, "client_id": {openAIPlatformClientID}, "audience": {openAIAudience}, "redirect_uri": {openAIRedirectURI}, "device_id": {uuid.NewString()}, "screen_hint": {"login_or_signup"}, "max_age": {"0"}, "scope": {"openid profile email offline_access"}, "response_type": {"code"}, "response_mode": {"query"}, "state": {state}, "nonce": {rs(32)}, "code_challenge": {base64.RawURLEncoding.EncodeToString(sum[:])}, "code_challenge_method": {"S256"}, "auth0Client": {openAIAuth0Client}}
	config.Steps(func() { do(email != "", func() { params.Set("login_hint", email) }); h.oauthMu.Lock() }, func() { h.oauth[id], h.oauthAt[id] = [2]string{verifier, state}, time.Now(); h.purgeOAuth() }, func() { h.oauthMu.Unlock() })
	return MS{"session_id": id, "authorize_url": openAIAuthBase + "/api/accounts/authorize?" + params.Encode(), "expires_in": "600", "redirect_uri_prefix": openAIRedirectURI}
}
func (h *Hub) OAuthFinish(ctx Ctx, sessionID, callback string) (out MS, err error) {
	var code, state, sess, body, status, ok = "", "", [2]string{}, ([]byte)(nil), 0, false
	code, state = callback, ""
	if strings.HasPrefix(callback, "http://") || strings.HasPrefix(callback, "https://") {
		u, uerr := url.Parse(callback)
		err = uerr
		if uerr == nil {
			var q, d = url.Values(nil), ""
			config.Steps(func() { q = u.Query(); code, state = q.Get("code"), q.Get("state") }, func() { d = cmp.Or(q.Get("error_description"), q.Get("error")) }, func() { setVal(code == "" && d != "", &err, errors.New(d)) })
		}
	}
	run(&err, func() { sid, _, _ := strings.Cut(state, "."); sessionID = cmp.Or(sid, sessionID) }, func() { h.oauthMu.Lock(); h.purgeOAuth(); sess, ok = h.oauth[sessionID]; h.oauthMu.Unlock() }, func() {
		setVal(code == "" || !ok || (state != "" && state != sess[1]), &err, errors.New(iff(code == "", "缺少 code 或 callback URL", iff(!ok, "OAuth 会话已过期或不存在，请重新生成", "state 不匹配，请重新生成后重试"))))
	}, func() {
		pay, _ := json.Marshal(MS{"client_id": openAIPlatformClientID, "code_verifier": sess[0], "grant_type": "authorization_code", "code": code, "redirect_uri": openAIRedirectURI})
		hdr := http.Header{"Content-Type": {"application/json"}, "User-Agent": {openAIUserAgent}, "Origin": {openAIPlatformBase}, "Referer": {openAIPlatformBase + "/"}}
		body, status, err = doHTTP(ctx, h.Proxy.Client("", false, false), "POST", openAIAuthBase+"/api/accounts/oauth/token", hdr, bytes.NewReader(pay), 1<<20)
	}, func() {
		var res, acc, ref, idTok = M(nil), "", "", ""
		config.Steps(func() { _ = json.Unmarshal(body, &res); acc = strFromMap(res, "access_token") }, func() { ref = strFromMap(res, "refresh_token"); idTok = strFromMap(res, "id_token") })
		if status != 200 || acc == "" || ref == "" {
			err = iff(status == 200 && acc != "", errors.New("OpenAI 没有返回 refresh_token"), fmt.Errorf("OpenAI 拒绝换 Token (HTTP %d): %s", status, oauthErrorDetail(res, body)))
			return
		}
		config.Steps(func() { h.oauthMu.Lock(); delete(h.oauth, sessionID); delete(h.oauthAt, sessionID) }, func() { h.oauthMu.Unlock() }, func() { out = MS{"access_token": acc, "refresh_token": ref, "id_token": idTok} })
	})
	return out, err
}
func (h *Hub) purgeOAuth() {
	now := time.Now()
	for id := range h.oauth {
		do(now.Sub(h.oauthAt[id]) > 10*time.Minute, func() { delete(h.oauth, id); delete(h.oauthAt, id) })
	}
	for len(h.oauth) > oauthMaxSessions {
		var oldID string
		for id := range h.oauth {
			setVal(oldID == "" || h.oauthAt[id].Before(h.oauthAt[oldID]), &oldID, id)
		}
		config.Steps(func() { delete(h.oauth, oldID); delete(h.oauthAt, oldID) })
	}
}
func (h *Hub) doSourceJSON(ctx Ctx, method, endpoint string, headers http.Header, reqBody io.Reader, errPrefix string, dst any) error {
	body, code, err := doHTTP(ctx, h.Proxy.Client("", false, false), method, endpoint, headers, reqBody, 0)
	return config.Lazy1(err != nil, func() error { return errors.New(redactProxy(err.Error())) }, func() error {
		return lazy(code >= 200 && code < 300, func() error { return json.Unmarshal(body, dst) }, iff(errPrefix == "", fmt.Errorf("HTTP %d", code), fmt.Errorf("%s: HTTP %d %s", errPrefix, code, body[:min(len(body), 200)])))
	})
}
func unwrapData(m M) M { d, ok := m["data"].(M); return iff(ok, d, m) }
func (h *Hub) CPAFiles(ctx Ctx, pool CPA) ([]MS, error) {
	var p struct{ Files []M }
	err := h.doSourceJSON(ctx, "GET", strings.TrimSuffix(pool.BaseURL, "/")+"/v0/management/auth-files", http.Header{"Authorization": {"Bearer " + pool.SecretKey}, "Accept": {"application/json"}}, nil, "", &p)
	items := make([]MS, 0, len(p.Files))
	for _, f := range p.Files {
		nm := strFromMap(f, "name")
		if nm != "" {
			items = append(items, MS{"name": nm, "email": cmp.Or(strFromMap(f, "email"), strFromMap(f, "account"))})
		}
	}
	return items, err
}
func (h *Hub) startImportJob(ctx Ctx, lockKey string, total int, save func(Ctx, Job) error, work func(Ctx, *Job, func()) int) (Job, error) {
	var busy, rel, now, job, err = false, (func())(nil), "", Job{}, error(nil)
	config.Steps(func() { h.srcMu.Lock(); busy = h.activeImports[lockKey] }, func() { setIf(h.activeImports, lockKey, true, !busy); h.srcMu.Unlock() })
	return config.Lazy2(busy, func() (Job, error) { return Job{}, errors.New("import is already running") }, func() (Job, error) {
		config.Steps(func() { rel = func() { h.srcMu.Lock(); delete(h.activeImports, lockKey); h.srcMu.Unlock() } }, func() { now = time.Now().UTC().Format(time.RFC3339); job = Job{}; job.ID = newUUID32() }, func() { job.Status = "pending"; job.CreatedAt = now; job.UpdatedAt = now; job.Total = total }, func() { job.Errors = []M{}; err = save(ctx, job) })
		return config.Lazy2(err != nil, func() (Job, error) { rel(); return Job{}, err }, func() (Job, error) {
			go func() {
				defer rel()
				bg := context.Background()
				config.Steps(func() { job.Status = "running"; _ = save(bg, job) })
				flush := func() {
					config.Steps(func() { job.Failed, job.UpdatedAt = len(job.Errors), time.Now().UTC().Format(time.RFC3339) }, func() { _ = save(bg, job) })
				}
				config.Steps(func() { job.Status = iff(work(bg, &job, flush) == 0, "failed", "completed"); flush() })
			}()
			return job, nil
		})
	})
}
func (h *Hub) addImportedTokens(ctx Ctx, tokens []string, job *Job) int {
	accounts := make([]Acc, 0, len(tokens))
	for _, tok := range tokens {
		acc := Acc{AccessToken: tok}
		err := applyTokenClaims(&acc)
		alt(err != nil, func() { job.Errors = append(job.Errors, M{"name": maskTok(tok), "error": err.Error()}) }, func() { accounts = append(accounts, acc) })
	}
	return config.Lazy1(len(accounts) == 0, func() int { return 0 }, func() int {
		added, skipped, refreshed, _, err := h.Accounts.Add(ctx, accounts)
		alt(err != nil, func() { job.Errors = append(job.Errors, M{"name": "batch", "error": err.Error()}) }, func() {
			config.Steps(func() { job.Added = job.Added + added; job.Skipped = job.Skipped + skipped }, func() { job.Refreshed = job.Refreshed + refreshed })
		})
		return iff(err != nil, 0, len(accounts))
	})
}
func saveImportJob[T any](h *Hub, id string, wrap func(Job) T) func(Ctx, Job) error {
	return func(c context.Context, j Job) error {
		j.Normalize()
		var zero T
		return h.Repo.DB(c).Model(&zero).Where("id = ?", id).Select(repository.JobColumns).Updates(wrap(j)).Error
	}
}
func (h *Hub) ImportCPA(ctx Ctx, pool CPA, names []string) (Job, error) {
	return config.Lazy2(len(names) == 0, func() (Job, error) { return Job{}, errors.New("selected files is required") }, func() (Job, error) {
		return h.startImportJob(ctx, "cpa:"+pool.ID, len(names), saveImportJob(h, pool.ID, func(j Job) CPA { return CPA{ImportJob: j} }), func(bg context.Context, job *Job, flush func()) int {
			var wg, hdr, ep, tokens, lastFlush = sync.WaitGroup{}, http.Header(nil), "", ([]string)(nil), time.Time{}
			type res struct {
				name, token string
				err         error
			}
			ch, sem := make(chan res, len(names)), make(chan struct{}, min(16, len(names)))
			config.Steps(func() { hdr = http.Header{"Authorization": {"Bearer " + pool.SecretKey}} }, func() { ep = strings.TrimSuffix(pool.BaseURL, "/") + "/v0/management/auth-files/download?" })
			for _, name := range names {
				wg.Go(func() {
					var p, err, tok = M(nil), error(nil), ""
					sem <- struct{}{}
					defer func() { <-sem }()
					config.Steps(func() { err = h.doSourceJSON(bg, "GET", ep+url.Values{"name": {name}}.Encode(), hdr, nil, "", &p) }, func() { tok = strFromMap(p, "access_token") })
					ch <- res{name, tok, cmp.Or(err, iff(tok == "", errors.New("missing access_token"), nil))}
				})
			}
			config.Steps(func() { go func() { wg.Wait(); close(ch) }(); lastFlush = time.Now() })
			for it := range ch {
				alt(it.err != nil, func() { job.Errors = append(job.Errors, M{"name": it.name, "error": it.err.Error()}) }, func() { tokens = append(tokens, it.token) })
				job.Completed++
				do(time.Since(lastFlush) >= 250*time.Millisecond || job.Completed == len(names), flush, func() { lastFlush = time.Now() })
			}
			return h.addImportedTokens(bg, tokens, job)
		})
	})
}
func (h *Hub) SubGroups(ctx Ctx, sub Sub) (all []M, err error) {
	hdr, err := h.subHeaders(ctx, sub)
	params := url.Values{"page_size": {strconv.Itoa(subListLimit)}}
	for page := 1; err == nil; page++ {
		var items, total, e = ([]M)(nil), 0, error(nil)
		config.Steps(func() { params.Set("page", strconv.Itoa(page)) }, func() { items, total, e = h.subPage(ctx, hdr, sub.BaseURL, "/api/v1/admin/groups", params) }, func() { err = e })
		if err != nil {
			return nil, err
		}
		all = append(all, items...)
		if len(all) >= total || len(items) == 0 {
			return all, iff(len(all) >= total, nil, fmt.Errorf("sub2api list returned %d/%d items", len(all), total))
		}
	}
	return nil, err
}
func (h *Hub) SubAccounts(ctx Ctx, sub Sub, page, size int, search string) (items []M, total int, err error) {
	var hdr http.Header
	params := url.Values{"platform": {"openai"}, "type": {"oauth"}, "page": {strconv.Itoa(page)}, "page_size": {strconv.Itoa(size)}, "search": {search}}
	do(sub.GroupID != "", func() { params.Set("group", sub.GroupID) })
	run(&err, func() { hdr, err = h.subHeaders(ctx, sub) }, func() { items, total, err = h.subPage(ctx, hdr, sub.BaseURL, "/api/v1/admin/accounts", params) })
	return items, total, err
}
func (h *Hub) ImportSub(ctx Ctx, sub Sub, ids []string, all bool, search string) (job Job, err error) {
	total := len(ids)
	config.Steps(func() { do(all, func() { _, total, err = h.SubAccounts(ctx, sub, 1, 1, search) }) }, func() { err = cmp.Or(err, iff(total == 0, errors.New("account ids is required"), nil)) })
	return config.Lazy2(err != nil, func() (Job, error) { return Job{}, err }, func() (Job, error) {
		return h.startImportJob(ctx, "sub:"+sub.ID, total, saveImportJob(h, sub.ID, func(j Job) Sub { return Sub{ImportJob: j} }), func(bg context.Context, job *Job, flush func()) int {
			imported := 0
			for page := 1; ; page++ {
				var batch, perr, tokens, impErrs, err, _v1, _v4 = ([]string)(nil), error(nil), ([]string)(nil), ([]M)(nil), error(nil), (func())(nil), (func())(nil)
				if all {
					items, _, e := h.SubAccounts(bg, sub, page, 100, search)
					perr = e
					do(e != nil, func() {
						job.Errors = append(job.Errors, M{"name": fmt.Sprintf("第 %d 页", page), "error": e.Error()})
					})
					each(items, func(it M) { do(it["id"] != nil, func() { batch = append(batch, fmt.Sprint(it["id"])) }) })
				} else if start := (page - 1) * 100; start < len(ids) {
					batch = ids[start:min(start+100, len(ids))]
				}
				if perr != nil || len(batch) == 0 {
					break
				}
				var hdr, p, accounts, ok = http.Header(nil), M(nil), ([]M)(nil), false
				ep := strings.TrimSuffix(sub.BaseURL, "/") + "/api/v1/admin/accounts/data?" + url.Values{"ids": {strings.Join(batch, ",")}, "timezone": {"Asia/Shanghai"}}.Encode()
				config.Steps(func() { _v1 = func() { hdr, err = h.subHeaders(bg, sub) } }, func() { run(&err, _v1, func() { err = h.doSourceJSON(bg, "GET", ep, hdr, nil, "", &p) }) }, func() { accounts, ok = mapItems(unwrapData(p)["accounts"]) }, func() { err = cmp.Or(err, iff(!ok, errors.New("invalid export payload"), nil)) })
				if err == nil {
					sa := func(v any) string { return iff(v == nil, "", fmt.Sprint(v)) }
					for _, it := range accounts {
						creds, _ := it["credentials"].(M)
						tok, nm := cmp.Or(strFromMap(creds, "access_token"), strFromMap(creds, "accessToken"), strFromMap(creds, "token")), cmp.Or(sa(it["id"]), sa(creds["chatgpt_account_id"]), sa(it["name"]), "unknown")
						alt(tok != "", func() { tokens = append(tokens, tok) }, func() { impErrs = append(impErrs, M{"name": nm, "error": "missing access_token"}) })
					}
					do(len(accounts) < len(batch), func() {
						impErrs = append(impErrs, M{"name": strings.Join(batch, ","), "error": fmt.Sprintf("exported %d/%d accounts", len(accounts), len(batch))})
					})
				}
				alt(err != nil, func() {
					each(batch, func(id string) { job.Errors = append(job.Errors, M{"name": id, "error": err.Error()}) })
				}, func() { job.Errors = append(job.Errors, impErrs...) })
				config.Steps(func() { _v4 = func() { imported = imported + h.addImportedTokens(bg, tokens, job) } }, func() { config.Steps(_v4, func() { job.Completed = job.Completed + len(batch); flush() }) })
			}
			return imported
		})
	})
}
func (h *Hub) subPage(ctx Ctx, hdr http.Header, baseURL, path string, params url.Values) ([]M, int, error) {
	var p M
	err := h.doSourceJSON(ctx, "GET", strings.TrimSuffix(baseURL, "/")+path+"?"+params.Encode(), hdr, nil, "sub2api "+iff(strings.Contains(path, "/groups"), "groups", "list")+" failed", &p)
	return config.Lazy3(err != nil, func() ([]M, int, error) { return nil, 0, err }, func() ([]M, int, error) {
		p = unwrapData(p)
		for _, k := range []string{"items", "data", "list"} {
			items, ok := mapItems(p[k])
			if ok {
				var f, isF, s, n = float64(0), false, "", 0
				config.Steps(func() { f, isF = p["total"].(float64); s, _ = p["total"].(string); n, _ = strconv.Atoi(s) })
				return items, cmp.Or(iff(isF, int(f), n), len(items)), nil
			}
		}
		return []M{}, 0, nil
	})
}
func (h *Hub) subHeaders(ctx Ctx, sub Sub) (http.Header, error) {
	var hdr, raw, body, err, tok, _v0, _v1, _v2 = http.Header(nil), ([]byte)(nil), M(nil), error(nil), "", "", http.Header(nil), (*bytes.Reader)(nil)
	hdr = http.Header{"Accept": {"application/json"}}
	return config.Lazy2(sub.APIKey != "", func() (http.Header, error) { hdr.Set("x-api-key", sub.APIKey); return hdr, nil }, func() (http.Header, error) {
		config.Steps(func() { raw, _ = json.Marshal(MS{"email": sub.Email, "password": sub.Password}) }, func() { _v0 = strings.TrimSuffix(sub.BaseURL, "/") + "/api/v1/auth/login" }, func() { _v1 = http.Header{"Content-Type": {"application/json"}}; _v2 = bytes.NewReader(raw) }, func() { err = h.doSourceJSON(ctx, "POST", _v0, _v1, _v2, "sub2api login failed", &body) }, func() { tok = strFromMap(unwrapData(body), "access_token") }, func() { hdr.Set("Authorization", "Bearer "+tok) })
		return iff(err == nil, hdr, nil), cmp.Or(err, iff(tok == "", errors.New("sub2api login did not return access_token"), nil))
	})
}
func mapItems(value any) ([]M, bool) {
	var raw, ok, out = ([]any)(nil), false, ([]M)(nil)
	config.Steps(func() { raw, ok = value.([]any); out = make([]M, 0, len(raw)) }, func() { each(raw, func(it any) { m, okM := it.(M); do(okM, func() { out = append(out, m) }) }) })
	return out, ok
}
const maxPlanColumnLength = 1024

var (
	planIdentifierPattern = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]{0,63}$`)
	defaultPlanOptions    = []string{"free", "plus", "team", "pro", "self_serve_business_prolite"}
)

func NormalizePlans(plans []string) ([]string, error) {
	if len(plans) == 0 {
		return nil, errors.New("请至少选择一个订阅等级")
	}
	result := make([]string, 0, len(plans))
	seen := make(map[string]bool, len(plans))
	for _, raw := range plans {
		value := strings.ToLower(strings.TrimSpace(raw))
		if !planIdentifierPattern.MatchString(value) {
			return nil, fmt.Errorf("订阅等级格式不正确: %q", raw)
		}
		if seen[value] {
			continue
		}
		seen[value] = true
		result = append(result, value)
	}
	if len(result) == 0 {
		return nil, errors.New("请至少选择一个订阅等级")
	}
	if len(strings.Join(result, ",")) > maxPlanColumnLength {
		return nil, errors.New("订阅等级配置过长")
	}
	return result, nil
}
func NormalizeRoutes(routes []string) ([]string, error) {
	if len(routes) == 0 {
		return nil, errors.New("请至少选择一条线路")
	}
	result := make([]string, 0, len(routes))
	seen := make(map[string]bool, len(routes))
	for _, raw := range routes {
		value := strings.ToLower(strings.TrimSpace(raw))
		if value != "web" && value != "codex" {
			return nil, fmt.Errorf("不支持的线路: %q", raw)
		}
		if seen[value] {
			continue
		}
		seen[value] = true
		result = append(result, value)
	}
	return result, nil
}
func SplitPlans(raw string) []string {
	parts := strings.Split(raw, ",")
	result := make([]string, 0, len(parts))
	seen := make(map[string]bool, len(parts))
	for _, part := range parts {
		value := strings.ToLower(strings.TrimSpace(part))
		if value == "" || seen[value] {
			continue
		}
		seen[value] = true
		result = append(result, value)
	}
	return result
}
func SplitRoutes(raw string) []string { return SplitPlans(raw) }
func (h *Hub) AvailablePlans(ctx Ctx, keys []Key) ([]string, error) {
	accountTypes, err := h.Repo.AccountTypes(ctx)
	if err != nil {
		return nil, err
	}
	result := make([]string, 0, len(defaultPlanOptions)+len(accountTypes))
	seen := make(map[string]bool, len(defaultPlanOptions)+len(accountTypes))
	add := func(raw string) {
		value := strings.ToLower(strings.TrimSpace(raw))
		if !planIdentifierPattern.MatchString(value) || seen[value] {
			return
		}
		seen[value] = true
		result = append(result, value)
	}
	for _, plan := range defaultPlanOptions {
		add(plan)
	}
	for _, accountType := range accountTypes {
		add(accountType)
	}
	for _, item := range keys {
		for _, plan := range SplitPlans(item.Plan) {
			add(plan)
		}
	}
	return result, nil
}
func (h *Hub) Authenticate(ctx context.Context, authorization string, touch bool) (Identity, error) {
	scheme, key, ok := strings.Cut(authorization, " ")
	if key = strings.TrimSpace(key); !ok || !strings.EqualFold(scheme, "bearer") || key == "" {
		return Identity{}, ErrUnauthorized
	}
	if subtle.ConstantTimeCompare([]byte(key), []byte(h.Config.APIKey)) == 1 {
		return Identity{ID: "admin", Name: "管理员", Role: "admin", Routes: []string{"web"}}, nil
	}
	now, fresh := time.Now(), false
	h.keysMu.RLock()
	ck, hit := h.keys[key]
	h.keysMu.RUnlock()
	if !hit || !now.Before(ck.expiresAt) {
		item, err := repository.First[Key](h.Repo.DB(ctx).Where("key = ? AND enabled = ?", key, true))
		if err != nil {
			return Identity{}, iff(errors.Is(err, repository.ErrNotFound), ErrUnauthorized, err)
		}
		var ts atomic.Int64
		do(ck.lastTouched != nil, func() { ts.Store(ck.lastTouched.Load()) })
		ck, fresh = cachedKey{item, Identity{item.ID, item.Name, item.Role, SplitPlans(item.Plan), SplitRoutes(item.Route)}, now.Add(30 * time.Second), &ts}, true
		h.keysMu.Lock()
		h.keys[key] = ck
		h.keysMu.Unlock()
	}
	var err error
	if touch {
		nowSec, prev := now.Unix(), ck.lastTouched.Load()
		do((fresh || nowSec-prev >= 30) && ck.lastTouched.CompareAndSwap(prev, nowSec), func() {
			err = h.Repo.DB(ctx).Model(&Key{}).Where("id = ?", ck.item.ID).Update("last_used_at", now.UTC()).Error
		})
	}
	return ck.identity, err
}
func (h *Hub) checkUniqueKey(ctx Ctx, key, excludeID string) (err error) {
	var n, _v0, _v1, _v2, _v3, _v4, _v5, _v6, _v7, db = int64(0), false, error(nil), "", "", "", error(nil), error(nil), error(nil), (*gorm.DB)(nil)
	config.Steps(func() { _v0 = key == "" || key == h.Config.APIKey; _v3 = "请输入新的专用密钥" }, func() { _v4 = "这个密钥和管理员密钥冲突了，请换一个新的密钥" }, func() { _v2 = iff(key == "", _v3, _v4); _v1 = errors.New(_v2); err = iff(_v0, _v1, nil) })
	config.Steps(func() { db = h.Repo.DB(ctx).Model(&Key{}).Where("key = ?", key) }, func() { do(excludeID != "", func() { db = db.Where("id <> ?", excludeID) }) })
	run(&err, func() { _v5 = db.Count(&n).Error }, func() { _v7 = errors.New("这个专用密钥已经存在，请换一个新的密钥") }, func() { _v6 = iff(n > 0, _v7, nil); err = cmp.Or(_v5, _v6) })
	return err
}
func (h *Hub) availableName(ctx Ctx, name, excludeID string) (string, error) {
	has := func(nm string) (bool, error) {
		var n, err, db, _v0 = int64(0), error(nil), (*gorm.DB)(nil), (func())(nil)
		config.Steps(func() { db = h.Repo.DB(ctx).Model(&Key{}).Where("name = ? AND role = ?", nm, "user") }, func() { _v0 = func() { do(excludeID != "", func() { db = db.Where("id <> ?", excludeID) }) } }, func() { config.Steps(_v0, func() { err = db.Count(&n).Error }) })
		return n > 0, err
	}
	if name != "" {
		ex, err := has(name)
		return name, cmp.Or(err, iff(ex, errors.New("这个名称已经在使用中了，换一个更容易区分的名称吧"), nil))
	}
	for cand, suffix := "普通用户", 2; ; suffix++ {
		ex, err := has(cand)
		if err != nil || !ex {
			return cand, err
		}
		cand = "普通用户 " + strconv.Itoa(suffix)
	}
}
func (h *Hub) CreateUserKey(ctx Ctx, name, key string, plan, route []string) (item Key, err error) {
	var normPlans, normRoutes []string
	run(&err, func() { err = h.checkUniqueKey(ctx, key, "") }, func() { normPlans, err = NormalizePlans(plan) }, func() { normRoutes, err = NormalizeRoutes(route) }, func() { name, err = h.availableName(ctx, name, "") }, func() {
		item = Key{ID: newUUID32(), Name: name, Role: "user", Key: key, Plan: strings.Join(normPlans, ","), Route: strings.Join(normRoutes, ","), Enabled: true, CreatedAt: time.Now().UTC()}
	}, func() { err = h.Repo.DB(ctx).Save(&item).Error })
	return item, err
}
func (h *Hub) UpdateUserKey(ctx Ctx, id string, name *string, enabled *bool, key *string, plan, route []string) (item Key, err error) {
	run(&err, func() { item, err = repository.First[Key](h.Repo.DB(ctx).Where("id = ?", id)) }, func() { err = iff(item.Role != "user", repository.ErrNotFound, nil) }, func() { do(name != nil, func() { item.Name, err = h.availableName(ctx, *name, id) }) }, func() { do(key != nil, func() { err = h.checkUniqueKey(ctx, *key, id); item.Key = *key }) }, func() { do(enabled != nil, func() { item.Enabled = *enabled }) }, func() {
		if plan != nil {
			var normPlans []string
			normPlans, err = NormalizePlans(plan)
			if err == nil {
				item.Plan = strings.Join(normPlans, ",")
			}
		}
	}, func() {
		if route != nil {
			var normRoutes []string
			normRoutes, err = NormalizeRoutes(route)
			if err == nil {
				item.Route = strings.Join(normRoutes, ",")
			}
		}
	}, func() { err = h.Repo.DB(ctx).Save(&item).Error; h.keysMu.Lock(); clear(h.keys); h.keysMu.Unlock() })
	return item, err
}
func (h *Hub) DeleteUserKey(ctx Ctx, id string) error {
	item, err := repository.First[Key](h.Repo.DB(ctx).Where("id = ?", id))
	err = cmp.Or(err, iff(item.Role != "user", repository.ErrNotFound, nil))
	run(&err, func() {
		config.Steps(func() { err = h.Repo.DB(ctx).Delete(&Key{}, "id = ?", id).Error; h.keysMu.Lock(); clear(h.keys) }, func() { h.keysMu.Unlock() })
	})
	return err
}
func (h *Hub) Speech(ctx Ctx, model, input, voiceName, format string, callLog *CallLog) ([]byte, string, error) {
	var voice, err, key, hit, ok, data, ct, started, _v2, _v3 = "", error(nil), "", [2]string{}, false, ([]byte)(nil), "", time.Time{}, "", M(nil)
	voice, err = chatgpt.ResolveSpeechVoice(voiceName)
	return config.Lazy3(err != nil, func() ([]byte, string, error) { return nil, "", err }, func() ([]byte, string, error) {
		config.Steps(func() { key = model + "\x00" + input + "\x00" + voice + "\x00" + format }, func() { hit, ok = h.speechCache.get(key) })
		if ok {
			callLog.Add("命中语音缓存", nil)
			return []byte(hit[0]), hit[1], nil
		}
		started = time.Now()
		err = h.Accounts.withTextClient(ctx, h.Config.Snapshot(), "auto", nil, callLog, func(c *chatgpt.OpenAIBackendAPI, _ string) (bool, error) {
			var e error
			data, ct, e = c.Speak(ctx, input, voice, format)
			return true, e
		})
		config.Steps(func() { _v2 = "上游返回音频" }, func() { _v3 = M{"elapsed_ms": time.Since(started).Milliseconds(), "bytes": len(data)} }, func() { callLog.AddIf(err == nil, _v2, _v3) })
		do(err == nil && len(data) > 0 && len(data) <= speechCacheMaxBytes, func() { h.speechCache.put(key, [2]string{string(data), ct}, speechCacheTTL, speechCacheMaxEntries) })
		return data, ct, err
	})
}
func (h *Hub) Transcribe(ctx Ctx, data []byte, filename, contentType string, callLog *CallLog) (text string, _ error) {
	return text, h.Accounts.withTextClient(ctx, h.Config.Snapshot(), "auto", nil, callLog, func(c *chatgpt.OpenAIBackendAPI, _ string) (bool, error) {
		var e error
		text, e = c.Transcribe(ctx, data, filename, contentType)
		return true, e
	})
}
func (c *CallCounts) addRaw(s repository.CallSample) {
	c.Total++
	if (s.Status) == ("success") {
		c.Success, c.durationMS = c.Success+1, c.durationMS+s.DurationMS
	} else if (s.Status) == ("failed") {
		c.Failed, c.durationMS = c.Failed+1, c.durationMS+s.DurationMS
	} else if (s.Status) == ("running") {
		c.Running++
	}
}
func (c *CallCounts) finalize() {
	comp := c.Success + c.Failed
	do(comp > 0, func() {
		r, a := float64(c.Success)*100/float64(comp), c.durationMS/float64(comp)
		c.SuccessRate, c.AverageDurationMS = &r, &a
	})
}
func (h *Hub) OverviewCalls(ctx Ctx, period string) (M, error) {
	var cached, ok, window, step, now, start, samples, err, summary, res = M(nil), false, time.Duration(0), time.Duration(0), time.Time{}, time.Time{}, ([]repository.CallSample)(nil), error(nil), CallCounts{}, M(nil)
	h.callsMu.Lock()
	defer h.callsMu.Unlock()
	cached, ok = h.callsCache[period]
	return config.Lazy2(ok && time.Since(h.callsAt[period]) < 30*time.Second, func() (M, error) { return cached, nil }, func() (M, error) {
		config.Steps(func() { window = iff(period == "7d", 7*24*time.Hour, 24*time.Hour) }, func() { step = iff(period == "7d", 6*time.Hour, time.Hour); now = time.Now() }, func() { start = now.Add(-window) })
		type bucket struct {
			Time time.Time `json:"time"`
			CallCounts
		}
		type modRow struct {
			Model string `json:"model"`
			CallCounts
		}
		trend := make([]bucket, int(window/step))
		for i := range trend {
			trend[i].Time = start.Add(time.Duration(i) * step)
		}
		samples, err = h.Repo.CallSamples(ctx, start, now)
		return config.Lazy2(err != nil, func() (M, error) { return nil, err }, func() (M, error) {
			models := map[string]*modRow{}
			for _, sm := range samples {
				if !sm.Time.Before(start) && sm.Time.Before(now) {
					config.Steps(func() { summary.addRaw(sm) }, func() { trend[min(max(0, int(sm.Time.Sub(start)/step)), len(trend)-1)].addRaw(sm) }, func() { do(models[sm.Model] == nil, func() { models[sm.Model] = &modRow{Model: sm.Model} }) }, func() { models[sm.Model].addRaw(sm) })
				}
			}
			summary.finalize()
			for i := range trend {
				trend[i].finalize()
			}
			modList := make([]modRow, 0, len(models))
			for _, mc := range models {
				config.Steps(func() { mc.finalize(); modList = append(modList, *mc) })
			}
			sort.Slice(modList, func(i, j int) bool {
				return modList[i].Total > modList[j].Total || (modList[i].Total == modList[j].Total && modList[i].Model < modList[j].Model)
			})
			config.Steps(func() { res = M{}; res["sampled_at"] = now; res["start"] = start; res["end"] = now }, func() { res["summary"] = summary; res["trend"] = trend; res["models"] = modList }, func() { h.callsCache[period], h.callsAt[period] = res, now })
			return res, nil
		})
	})
}
func (h *Hub) OverviewSystem(ctx Ctx) M {
	h.systemMu.Lock()
	defer h.systemMu.Unlock()
	if h.sysCache != nil && time.Since(h.sysAt) < 5*time.Second {
		return h.sysCache
	}
	errs := MS{}
	var memVal, diskVal any
	self, err := selfProcess()
	if err != nil {
		errs["process"] = "本进程数据读取失败: " + err.Error()
	}
	if vm, merr := mem.VirtualMemoryWithContext(ctx); merr != nil {
		errs["memory"] = "内存数据读取失败: " + merr.Error()
	} else if vm != nil {
		var proc uint64
		var procPct float64
		if self != nil {
			if info, perr := self.MemoryInfoWithContext(ctx); perr != nil {
				errs["process"] = "本进程内存读取失败: " + perr.Error()
			} else if info != nil {
				proc = info.RSS
				if vm.Total > 0 {
					procPct = float64(info.RSS) / float64(vm.Total) * 100
				}
			}
		}
		memVal = M{"total": vm.Total, "used": vm.Used, "available": vm.Available, "percent": vm.UsedPercent, "process": proc, "process_percent": procPct}
	}
	if wd, werr := os.Getwd(); werr != nil {
		errs["disk"] = "运行目录读取失败: " + werr.Error()
	} else if u, derr := disk.UsageWithContext(ctx, wd); derr != nil {
		errs["disk"] = "磁盘数据读取失败: " + derr.Error()
	} else if u != nil {
		diskVal = M{"path": u.Path, "total": u.Total, "used": u.Used, "free": u.Free, "percent": u.UsedPercent}
	}
	for m, d := range errs {
		log.Printf("system metrics %s: %s", m, d)
	}
	h.sysAt = time.Now()
	h.sysCache = M{"sampled_at": h.sysAt, "memory": memVal, "disk": diskVal, "errors": errs}
	return h.sysCache
}
func NewImageService(r *Repo, cfg *Cfg) *ImageService {
	return &ImageService{repo: r, config: cfg, root: filepath.Join("data", "images"), fileLock: make(chan struct{}, 1)}
}
func (s *ImageService) withLock(ctx Ctx, fn func() error) error {
	select {
	case s.fileLock <- struct{}{}:
		defer func() { <-s.fileLock }()
		return fn()
	case <-ctx.Done():
		return ctx.Err()
	}
}
func storageMode(a, b bool) string { return iff(a && b, "both", iff(b, "webdav", "local")) }

func webdavClient(ctx Ctx, st config.ImageStorage) *gowebdav.Client {
	c := gowebdav.NewClient(st.WebDAVURL, st.WebDAVUsername, st.WebDAVPassword)
	config.Steps(func() { c.SetInterceptor(func(_ string, req *http.Request) { *req = *req.WithContext(ctx) }) }, func() { c.SetTimeout(120 * time.Second) })
	return c
}
func (s *ImageService) getFile(c Ctx, rel string) (File, error) {
	return repository.First[File](s.repo.DB(c).Where("path = ?", rel))
}
func (s *ImageService) imageFiles(c Ctx) ([]File, error) {
	return repository.All[File](s.repo.DB(c).Where("kind = ?", "image").Order("created_at DESC"))
}
func (s *ImageService) deleteFile(c Ctx, rel string) error {
	return s.repo.DB(c).Where("path = ?", rel).Delete(&File{}).Error
}
func (s *ImageService) Save(ctx Ctx, data []byte, baseURL string, prompts ...string) (out StoredImage, err error) {
	prompt := ""
	if len(prompts) > 0 {
		prompt = strings.TrimSpace(prompts[0])
	}
	var sum, now, rel, st, local, webdav, lp, remote, cleanup, _v0, _v1, _v2, _v3, _v4 = [16]byte{}, time.Time{}, "", config.ImageStorage{}, false, false, "", "", (func())(nil), "", "", "", "", ""
	config.Steps(func() { sum, now = md5.Sum(data), time.Now(); _v1 = now.Format("2006"); _v2 = now.Format("01") }, func() { _v3 = now.Format("02") }, func() { _v4 = strconv.FormatInt(now.Unix(), 10) + "_" + hex.EncodeToString(sum[:]) + ".png" }, func() { _v0 = filepath.Join(_v1, _v2, _v3, _v4); rel = filepath.ToSlash(_v0) }, func() { st = s.config.Snapshot().Image.Storage; local = st.Mode != "webdav" }, func() { webdav = st.Enabled && (st.Mode == "webdav" || st.Mode == "both") }, func() { cleanup = func() { do(lp != "", func() { _ = os.Remove(lp) }) }; err = ctx.Err() })
	run(&err, func() { do(local, func() { lp, err = s.path(rel) }) }, func() {
		do(local, func() { err = errors.Join(os.MkdirAll(filepath.Dir(lp), 0755), os.WriteFile(lp, data, 0644)) })
	}, func() {
		do(webdav, func() {
			cl, rp := webdavClient(ctx, st), filepath.ToSlash(filepath.Join(st.WebDAVRootPath, rel))
			remote, err = strings.TrimSuffix(st.WebDAVURL, "/")+"/"+rp, cmp.Or(cl.MkdirAll(filepath.ToSlash(filepath.Dir(rp)), 0755), cl.Write(rp, data, 0644))
			do(err != nil, cleanup)
		})
	}, func() {
		var width, height, w, h, ok, mode, item = (*int)(nil), (*int)(nil), 0, 0, false, "", File{}
		config.Steps(func() { w, h, ok = imageDimensionsBytes(data); do(ok, func() { width, height = &w, &h }) }, func() { mode = storageMode(local, webdav); item = File{}; item.Path = rel; item.Kind = "image" }, func() { item.Name = filepath.Base(rel); item.Date = now.Format("2006-01-02") }, func() { item.Size = int64(len(data)); item.ContentType = "image/png"; item.Storage = mode }, func() { item.Local = local; item.WebDAV = webdav; item.RemoteURL = remote; item.Prompt = prompt; item.Width = width }, func() { item.Height = height; item.CreatedAt = now.UTC().Format(time.RFC3339) }, func() { err = s.withLock(ctx, func() error { return s.repo.SaveFile(ctx, item) }) }, func() { do(err != nil, cleanup) })
		out = StoredImage{Rel: rel, URL: strings.TrimSuffix(cmp.Or(st.PublicBaseURL, strings.TrimRight(baseURL, "/")+"/images"), "/") + "/" + rel, Storage: mode, Size: int64(len(data)), Width: width, Height: height}
	})
	return out, err
}
func (s *ImageService) Bytes(ctx Ctx, rel string) (data []byte, err error) {
	p, err := s.path(rel)
	return config.Lazy2(err != nil, func() ([]byte, error) { return nil, err }, func() ([]byte, error) {
		data, err = os.ReadFile(p)
		return config.Lazy2(err == nil, func() ([]byte, error) { return data, nil }, func() ([]byte, error) {
			item, ferr := s.getFile(ctx, rel)
			st := s.config.Snapshot().Image.Storage
			return lazy(ferr == nil && item.WebDAV, func() []byte {
				b, e := webdavClient(ctx, st).Read(filepath.ToSlash(filepath.Join(st.WebDAVRootPath, rel)))
				err = e
				return b
			}, nil), iff(ferr != nil || !item.WebDAV, repository.ErrNotFound, err)
		})
	})
}
func (s *ImageService) Thumbnail(ctx Ctx, rel string) (target string, err error) {
	var srcPath, localErr, ti, te, si, se, src, d = "", error(nil), os.FileInfo(nil), error(nil), os.FileInfo(nil), error(nil), image.Image(nil), ([]byte)(nil)
	target, err = s.thumbnailPath(rel)
	return config.Lazy2(err != nil, func() (string, error) { return "", err }, func() (string, error) {
		config.Steps(func() { srcPath, localErr = s.LocalPath(rel); ti, te = os.Stat(target); si, se = os.Stat(srcPath) })
		return config.Lazy2(te == nil && (localErr != nil || (se == nil && !ti.ModTime().Before(si.ModTime()))), func() (string, error) { return target, nil }, func() (string, error) {
			altF(localErr == nil, F{func() { src, err = imaging.Open(srcPath) }}, F{func() { d, err = s.Bytes(ctx, rel) }, func() { do(err == nil, func() { src, err = imaging.Decode(bytes.NewReader(d)) }) }})
			run(&err, func() { err = os.MkdirAll(filepath.Dir(target), 0755) }, func() { err = imaging.Save(imaging.Thumbnail(src, 320, 320, imaging.Lanczos), target) })
			return target, err
		})
	})
}
func (s *ImageService) LocalPath(rel string) (string, error) {
	p, err := s.path(rel)
	info, serr := os.Stat(p)
	return p, cmp.Or(err, iff(serr != nil || info.IsDir(), repository.ErrNotFound, nil))
}
func (s *ImageService) reconcileLocked(ctx Ctx) (out []File, err error) {
	var items, local, indexed, localSet, _v1 = ([]File)(nil), ([]localImage)(nil), (map[string]File)(nil), (map[string]bool)(nil), (func())(nil)
	config.Steps(func() { _v1 = func() { items, err = s.imageFiles(ctx) } }, func() { run(&err, _v1, func() { local, err = s.localImages() }) }, func() { indexed, localSet = make(map[string]File, len(items)), make(map[string]bool, len(local)) }, func() { each(items, func(it File) { setIf(indexed, it.Path, it, isImagePath(it.Path)) }) })
	for _, f := range local {
		localSet[f.rel] = true
		_, ok := indexed[f.rel]
		do(err == nil && !ok, func() {
			it := localFile(f.rel, f.path, f.info)
			config.Steps(func() { err = s.repo.SaveFile(ctx, it); indexed[f.rel] = it })
		})
	}
	for rel, it := range indexed {
		var hasLocal, mode, _v0 = false, "", false
		if err != nil {
			break
		}
		hasLocal = localSet[rel]
		if !hasLocal && !it.WebDAV {
			err = s.deleteFile(ctx, rel)
			continue
		}
		config.Steps(func() { mode = storageMode(hasLocal, it.WebDAV); _v0 = it.Local != hasLocal || it.Storage != mode }, func() { do(_v0, func() { it.Local, it.Storage = hasLocal, mode; err = s.repo.UpdateFileStorage(ctx, it) }) }, func() { out = append(out, it) })
	}
	setVal(err == nil, &s.synced, true)
	return iff(err == nil, out, nil), err
}
func (s *ImageService) List(ctx context.Context, baseURL, query, startDate, endDate string) ([]M, error) {
	var items []File
	if err := s.withLock(ctx, func() (err error) { items, err = iff(!s.synced, s.reconcileLocked, s.imageFiles)(ctx); return err }); err != nil {
		return nil, err
	}
	legacy := slices.ContainsFunc(items, func(it File) bool { return len(it.CreatedAt) < 11 || it.CreatedAt[10] != 'T' })
	do(legacy || (len(items) > 1 && items[0].CreatedAt < items[len(items)-1].CreatedAt), func() {
		sort.Slice(items, func(i, j int) bool {
			ti, tj := lazy(legacy, func() time.Time { return fileTime(items[i].CreatedAt) }, time.Time{}), lazy(legacy, func() time.Time { return fileTime(items[j].CreatedAt) }, time.Time{})
			return iff(legacy && !ti.Equal(tj), ti.After(tj), items[i].CreatedAt > items[j].CreatedAt)
		})
	})
	cfg := s.config.Snapshot()
	apiBase, pub := strings.TrimSuffix(cmp.Or(cfg.BaseURL, baseURL), "/"), strings.TrimSuffix(cfg.Image.Storage.PublicBaseURL, "/")
	needle := strings.ToLower(strings.TrimSpace(query))
	out := make([]M, 0, len(items))
	for _, it := range items {
		if !isImagePath(it.Path) || (startDate != "" && it.Date < startDate) || (endDate != "" && it.Date > endDate) {
			continue
		}
		if needle != "" && !strings.Contains(strings.ToLower(it.Name), needle) && !strings.Contains(strings.ToLower(it.Prompt), needle) {
			continue
		}
		out = append(out, M{"rel": it.Path, "path": it.Path, "kind": it.Kind, "name": it.Name, "date": it.Date, "size": it.Size, "content_type": it.ContentType, "storage": it.Storage, "local": it.Local, "webdav": it.WebDAV, "remote_url": it.RemoteURL, "prompt": it.Prompt, "width": it.Width, "height": it.Height, "created_at": it.CreatedAt, "url": iff(pub != "", pub+"/"+it.Path, apiBase+"/images/"+it.Path), "thumbnail_url": apiBase + "/image-thumbnails/" + it.Path})
	}
	return out, nil
}
func (s *ImageService) removeThumb(rel string) {
	t, e := s.thumbnailPath(rel)
	do(e == nil, func() { _ = os.Remove(t) })
}
func (s *ImageService) Delete(ctx Ctx, rel string) (bool, error) {
	return s.deleteImage(ctx, rel, time.Time{})
}
func (s *ImageService) deleteImage(ctx Ctx, rel string, cutoff time.Time) (removed bool, err error) {
	p, err := s.path(rel)
	if err != nil {
		return false, err
	}
	err = s.withLock(ctx, func() error {
		item, ferr := s.getFile(ctx, rel)
		if ferr != nil && !errors.Is(ferr, repository.ErrNotFound) {
			return ferr
		}
		if cutoff.IsZero() {
			removed = os.Remove(p) == nil
		} else if !item.WebDAV || !imageCreatedBefore(item, cutoff) {
			return nil
		}
		if item.WebDAV {
			settings := s.config.Snapshot().Image
			keepLocal := false
			remote := filepath.ToSlash(filepath.Join(settings.Storage.WebDAVRootPath, rel))
			if !cutoff.IsZero() {
				if !settings.CleanupWebDAV || settings.RetentionDays <= 0 || settings.Storage.WebDAVURL == "" || !imageCreatedBefore(item, time.Now().AddDate(0, 0, -settings.RetentionDays)) {
					return nil
				}
				if item.RemoteURL != "" && item.RemoteURL != strings.TrimSuffix(settings.Storage.WebDAVURL, "/")+"/"+remote {
					return nil
				}
				if _, serr := os.Stat(p); serr == nil {
					keepLocal = true
				} else if !os.IsNotExist(serr) {
					return serr
				}
			}
			if werr := webdavClient(ctx, settings.Storage).Remove(remote); werr != nil {
				return werr
			}
			removed = true
			if keepLocal {
				item.Local, item.WebDAV, item.Storage, item.RemoteURL = true, false, "local", ""
				return s.repo.UpdateFileStorage(ctx, item)
			}
		}
		if err := s.deleteFile(ctx, rel); err != nil {
			return err
		}
		s.removeThumb(rel)
		return nil
	})
	return removed, err
}
func (s *ImageService) DeleteMatching(ctx Ctx, paths []string, query, startDate, endDate string, all bool) (removed int, err error) {
	do(all, func() {
		items, e := s.List(ctx, "", query, startDate, endDate)
		err, paths = e, mapTo(items, func(it M) string { return it["path"].(string) })
	})
	each(paths, func(p string) { run(&err, func() { ok, e := s.Delete(ctx, p); err = e; do(ok, func() { removed++ }) }) })
	return removed, err
}
func (s *ImageService) Zip(ctx Ctx, paths []string, output io.Writer) error {
	var buf bytes.Buffer
	zw, added, names := zip.NewWriter(&buf), 0, map[string]int{}
	for _, p := range paths {
		data, err := s.Bytes(ctx, p)
		if err == nil {
			var name, ext, e, werr, _v0 = "", "", io.Writer(nil), error(nil), false
			config.Steps(func() { name = filepath.Base(p); names[name]++; ext = filepath.Ext(name); _v0 = names[name] > 1 }, func() { setVal(_v0, &name, strings.TrimSuffix(name, ext)+"_"+strconv.Itoa(names[name])+ext) }, func() { e, werr = zw.Create(name) }, func() { do(werr == nil, func() { config.Steps(func() { _, _ = e.Write(data); added++ }) }) })
		}
	}
	err := cmp.Or(iff(added == 0, repository.ErrNotFound, nil), zw.Close())
	return lazy(err == nil, func() error { _, e := output.Write(buf.Bytes()); return e }, err)
}
func (s *ImageService) Sync(ctx Ctx) (res map[string]int, err error) {
	st := s.config.Snapshot().Image.Storage
	return config.Lazy2(!st.Enabled || st.Mode == "local", func() (map[string]int, error) { return nil, errors.New("WebDAV 图片存储未启用") }, func() (map[string]int, error) {
		return res, s.withLock(ctx, func() (err error) {
			var items, local, indexed, up, skip, fail, cl, _v0 = ([]File)(nil), ([]localImage)(nil), (map[string]File)(nil), 0, 0, 0, (*gowebdav.Client)(nil), (func())(nil)
			config.Steps(func() { _v0 = func() { items, err = s.reconcileLocked(ctx) } }, func() { run(&err, _v0, func() { local, err = s.localImages() }) })
			return config.Lazy1(err != nil, func() error { return err }, func() error {
				config.Steps(func() { indexed = make(map[string]File, len(items)) }, func() { each(items, func(it File) { indexed[it.Path] = it }) }, func() { up, skip, fail, cl = 0, 0, 0, webdavClient(ctx, st) })
				for _, f := range local {
					cur, exists := indexed[f.rel]
					if cur.WebDAV {
						skip++
						continue
					}
					data, rerr := os.ReadFile(f.path)
					if rerr != nil {
						fail++
						continue
					}
					it := localFile(f.rel, f.path, f.info)
					do(exists, func() { it.ID, it.ContentType, it.CreatedAt, it.Prompt = cur.ID, cur.ContentType, cur.CreatedAt, cur.Prompt })
					rp := filepath.ToSlash(filepath.Join(st.WebDAVRootPath, f.rel))
					config.Steps(func() { it.Local = true; it.WebDAV = true; it.Storage = "both" }, func() { it.RemoteURL = strings.TrimSuffix(st.WebDAVURL, "/") + "/" + rp })
					alt(cmp.Or(cl.MkdirAll(filepath.Dir(rp), 0755), cl.Write(rp, data, 0644), s.repo.SaveFile(ctx, it)) != nil, func() { fail++ }, func() { up++ })
				}
				res = map[string]int{"uploaded": up, "skipped": skip, "failed": fail}
				return nil
			})
		})
	})
}
func (s *ImageService) TestWebDAV() M {
	var st, cl, p, err = config.ImageStorage{}, (*gowebdav.Client)(nil), "", error(nil)
	st = s.config.Snapshot().Image.Storage
	return config.Lazy1(st.WebDAVURL == "", func() M { return M{"ok": false, "status": 0, "error": "WebDAV URL is required"} }, func() M {
		config.Steps(func() { cl = webdavClient(context.Background(), st) }, func() { p = filepath.ToSlash(filepath.Join(st.WebDAVRootPath, ".chatgpt2api_webdav_test.txt")) }, func() { err = cmp.Or(cl.Write(p, []byte("chatgpt2api webdav test\n"), 0644), cl.Remove(p)) })
		return M{"ok": err == nil, "status": iff(err == nil, 200, 0), "error": lazy(err != nil, func() any { return err.Error() }, nil)}
	})
}
func (s *ImageService) Stats() (M, error) {
	var total, free, err, count, size = uint64(0), uint64(0), error(nil), int64(0), int64(0)
	config.Steps(func() { _ = os.MkdirAll(s.root, 0755); total, free, err = diskUsage(s.root) })
	_ = filepath.WalkDir(s.root, func(_ string, d fs.DirEntry, e error) error {
		do(e == nil && !d.IsDir() && !strings.HasSuffix(d.Name(), "_thumbnail.png"), func() { info, ie := d.Info(); do(ie == nil, func() { count, size = count+1, size+info.Size() }) })
		return nil
	})
	return M{"disk_total_mb": total >> 20, "disk_used_mb": (total - free) >> 20, "disk_free_mb": free >> 20, "image_count": count, "image_size_mb": size >> 20, "image_size_bytes": size}, err
}
func (s *ImageService) Compress() (res map[string]int64, _ error) {
	ctx := context.Background()
	return res, s.withLock(ctx, func() error {
		local, err := s.localImages()
		return config.Lazy1(err != nil, func() error { return err }, func() error {
			var saved, count int64
			enc := png.Encoder{CompressionLevel: png.BestCompression}
			for _, f := range local {
				var data, rerr, src, derr, buf, tmp = ([]byte)(nil), error(nil), image.Image(nil), error(nil), bytes.Buffer{}, ""
				data, rerr = os.ReadFile(f.path)
				if !strings.EqualFold(filepath.Ext(f.path), ".png") || rerr != nil {
					continue
				}
				config.Steps(func() { src, derr = png.Decode(bytes.NewReader(data)); tmp = f.path + ".tmp" })
				if derr == nil && enc.Encode(&buf, src) == nil && buf.Len() < len(data) && os.WriteFile(tmp, buf.Bytes(), 0644) == nil {
					_ = os.Chtimes(tmp, f.info.ModTime(), f.info.ModTime())
					alt(os.Rename(tmp, f.path) == nil, func() {
						saved, count = saved+int64(len(data)-buf.Len()), count+1
						do(s.repo != nil, func() {
							it, e := s.getFile(ctx, f.rel)
							do(e == nil, func() { it.Size = int64(buf.Len()); _ = s.repo.SaveFile(ctx, it) })
						})
					}, func() { _ = os.Remove(tmp) })
				}
			}
			res = map[string]int64{"compressed": count, "saved_bytes": saved, "saved_mb": saved >> 20}
			return nil
		})
	})
}
func (s *ImageService) dropLocalRecordLocked(ctx Ctx, rel string) {
	if s.repo != nil {
		it, err := s.getFile(ctx, rel)
		if err == nil {
			alt(it.WebDAV, func() { it.Local, it.Storage = false, "webdav"; _ = s.repo.UpdateFileStorage(ctx, it) }, func() { _ = s.deleteFile(ctx, rel) })
		}
	}
}
func (s *ImageService) Cleanup(ctx Ctx, targetMB int64, dryRun bool) (res M, _ error) {
	return res, s.withLock(ctx, func() (err error) {
		var stats, items, free, pngs, removed, freed, curFree = M(nil), ([]localImage)(nil), int64(0), ([]localImage)(nil), 0, int64(0), int64(0)
		run(&err, func() { stats, err = s.Stats() }, func() { items, err = s.localImages() })
		return config.Lazy1(err != nil, func() error { return err }, func() error {
			free, pngs = int64(stats["disk_free_mb"].(uint64)), items[:0]
			each(items, func(it localImage) {
				do(strings.EqualFold(filepath.Ext(it.path), ".png"), func() { pngs = append(pngs, it) })
			})
			sort.Slice(pngs, func(i, j int) bool { return pngs[i].info.ModTime().Before(pngs[j].info.ModTime()) })
			removed, freed = 0, int64(0)
			for _, it := range pngs {
				if free+(freed>>20) >= targetMB {
					break
				}
				if !dryRun {
					s.removeThumb(it.rel)
					if os.Remove(it.path) != nil {
						continue
					}
					s.dropLocalRecordLocked(ctx, it.rel)
				}
				freed, removed = freed+it.info.Size(), removed+1
			}
			config.Steps(func() { do(!dryRun, s.cleanupEmptyDirs); curFree = free + (freed >> 20) })
			res = M{"removed": removed, "freed_mb": freed >> 20, "target_free_mb": targetMB, "current_free_mb": curFree, "done": curFree >= targetMB, "dry_run": dryRun}
			return nil
		})
	})
}
func (s *ImageService) CleanupExpired(ctx Ctx) error {
	if s.config == nil {
		return nil
	}
	settings := s.config.Snapshot().Image
	if settings.RetentionDays <= 0 {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	cutoff := time.Now().Add(-time.Duration(settings.RetentionDays) * 24 * time.Hour)
	err := s.withLock(ctx, func() (err error) {
		var thumbs []string
		run(&err, func() { err = os.MkdirAll(s.root, 0755) }, func() {
			err = filepath.WalkDir(s.root, func(p string, d fs.DirEntry, e error) error {
				if e != nil {
					return e
				}
				if cerr := ctx.Err(); cerr != nil {
					return cerr
				}
				if d.IsDir() {
					return nil
				}
				info, ierr := d.Info()
				if ierr == nil && info.ModTime().Before(cutoff) && os.Remove(p) == nil {
					rel, rerr := filepath.Rel(s.root, p)
					do(rerr == nil && isImagePath(rel), func() { s.dropLocalRecordLocked(ctx, filepath.ToSlash(rel)) })
				} else if strings.HasSuffix(d.Name(), "_thumbnail.png") {
					thumbs = append(thumbs, p)
				}
				return nil
			})
		}, func() {
			for _, p := range thumbs {
				stem := strings.TrimSuffix(p, "_thumbnail.png")
				do(!slices.ContainsFunc([]string{".png", ".jpg", ".jpeg", ".webp"}, func(ext string) bool { _, e := os.Stat(stem + ext); return e == nil }), func() { _ = os.Remove(p) })
			}
			s.cleanupEmptyDirs()
		})
		return err
	})
	if err != nil || !settings.CleanupWebDAV || s.repo == nil {
		return err
	}
	items, err := s.imageFiles(ctx)
	if err != nil {
		return err
	}
	var errs []error
	for _, item := range items {
		if cerr := ctx.Err(); cerr != nil {
			return errors.Join(append(errs, cerr)...)
		}
		if !item.WebDAV || !isImagePath(item.Path) || !imageCreatedBefore(item, cutoff) {
			continue
		}
		if _, derr := s.deleteImage(ctx, item.Path, cutoff); derr != nil {
			errs = append(errs, derr)
		}
	}
	return errors.Join(errs...)
}
func imageCreatedBefore(item File, cutoff time.Time) bool {
	created := fileTime(item.CreatedAt)
	if created.IsZero() {
		created, _ = time.ParseInLocation("2006-01-02", item.Date, time.Local)
	}
	return !created.IsZero() && created.Before(cutoff)
}
func (s *ImageService) path(rel string) (string, error) {
	p, ok := safeSubpath(s.root, rel)
	return p, iff(ok, nil, repository.ErrNotFound)
}
func (s *ImageService) localImages() (items []localImage, err error) {
	run(&err, func() { err = os.MkdirAll(s.root, 0755) }, func() {
		err = filepath.WalkDir(s.root, func(p string, d fs.DirEntry, e error) error {
			rel, _ := filepath.Rel(s.root, p)
			do(e == nil && !d.IsDir() && isImagePath(rel), func() {
				info, ie := d.Info()
				do(ie == nil, func() { items = append(items, localImage{p, filepath.ToSlash(rel), info}) })
			})
			return e
		})
	})
	return items, err
}
func (s *ImageService) thumbnailPath(rel string) (string, error) {
	p, err := s.path(rel)
	return strings.TrimSuffix(p, filepath.Ext(p)) + "_thumbnail.png", err
}
func (s *ImageService) cleanupEmptyDirs() {
	var dirs []string
	_ = filepath.WalkDir(s.root, func(p string, d fs.DirEntry, err error) error {
		do(err == nil && d.IsDir() && p != s.root, func() { dirs = append(dirs, p) })
		return nil
	})
	config.Steps(func() { sort.Slice(dirs, func(i, j int) bool { return len(dirs[i]) > len(dirs[j]) }) }, func() { each(dirs, func(d string) { _ = os.Remove(d) }) })
}
func localFile(rel, path string, info os.FileInfo) File {
	var slash, parts, date, width, height, f, err = "", ([]string)(nil), "", (*int)(nil), (*int)(nil), (*os.File)(nil), error(nil)
	config.Steps(func() { slash = filepath.ToSlash(rel) }, func() { parts, date = strings.Split(slash, "/"), info.ModTime().Format("2006-01-02") }, func() { setVal(len(parts) >= 4, &date, strings.Join(parts[:min(3, len(parts))], "-")) }, func() { f, err = os.Open(path) })
	if err == nil {
		var head, n, w, h, ok = [64]byte{}, 0, 0, 0, false
		config.Steps(func() { n, _ = f.Read(head[:]); w, h, ok = fastHeaderDims(head[:n]) })
		if ok {
			width, height = &w, &h
		} else if _, se := f.Seek(0, io.SeekStart); se == nil {
			cfg, _, de := image.DecodeConfig(f)
			do(de == nil, func() { width, height = &cfg.Width, &cfg.Height })
		}
		_ = f.Close()
	}
	return File{Path: slash, Kind: "image", Name: filepath.Base(rel), Date: date, Size: info.Size(), ContentType: ContentType(slash), Storage: "local", Local: true, Width: width, Height: height, CreatedAt: info.ModTime().UTC().Format(time.RFC3339)}
}
func fileTime(value string) time.Time {
	t, err := time.Parse(time.RFC3339, value)
	do(err != nil, func() { t, _ = time.ParseInLocation("2006-01-02 15:04:05", value, time.Local) })
	return t
}
func isImagePath(path string) bool {
	name := filepath.Base(path)
	return !strings.HasSuffix(name, "_thumbnail.png") && slices.Contains([]string{".png", ".jpg", ".jpeg", ".webp"}, strings.ToLower(filepath.Ext(name)))
}
func NewProxyService(cfg *Cfg) *ProxyService {
	return &ProxyService{config: cfg, clearance: map[string]Clearance{}, clients: map[string]*http.Client{}, tlsClient: map[string]tls_client.HttpClient{}}
}
func (s *ProxyService) Client(accountProxy string, resource, upstream bool) *http.Client {
	var proxyURL, tr, u, err = "", (*http.Transport)(nil), (*url.URL)(nil), error(nil)
	config.Steps(func() { proxyURL, _ = s.proxy(accountProxy, resource, upstream); s.clientMu.Lock() })
	defer s.clientMu.Unlock()
	if c := s.clients[proxyURL]; c != nil {
		return c
	}
	config.Steps(func() { do(len(s.clients) >= 64, func() { clear(s.clients) }) }, func() { tr = http.DefaultTransport.(*http.Transport).Clone() }, func() { u, err = url.Parse(normalizeProxyURL(proxyURL)) })
	if proxyURL != "" && err == nil {
		if u.Scheme == "socks5" || u.Scheme == "socks5h" {
			var auth *netproxy.Auth
			do(u.User != nil, func() { pw, _ := u.User.Password(); auth = &netproxy.Auth{User: u.User.Username(), Password: pw} })
			d, derr := netproxy.SOCKS5("tcp", u.Host, auth, &net.Dialer{Timeout: 30 * time.Second})
			if derr == nil {
				tr.Proxy = nil
				cd, ok := d.(netproxy.ContextDialer)
				alt(ok, func() { tr.DialContext = cd.DialContext }, func() {
					tr.DialContext = func(_ context.Context, nw, a string) (net.Conn, error) { return d.Dial(nw, a) }
				})
			}
		} else {
			tr.Proxy = http.ProxyURL(u)
		}
	}
	c := &http.Client{Transport: tr, Timeout: 300 * time.Second}
	s.clients[proxyURL] = c
	return c
}
func (s *ProxyService) TLSClient(accountProxy string, resource bool, timeoutSeconds ...int) (tls_client.HttpClient, error) {
	var proxyURL, timeout, key, opts = "", 0, "", ([]tls_client.HttpClientOption)(nil)
	config.Steps(func() { proxyURL, _ = s.proxy(accountProxy, resource, true) }, func() { timeout = lazy(len(timeoutSeconds) > 0, func() int { return timeoutSeconds[0] }, 300) }, func() { key = proxyURL + "|" + strconv.Itoa(timeout); s.clientMu.Lock() })
	defer s.clientMu.Unlock()
	if c := s.tlsClient[key]; c != nil {
		return c, nil
	}
	config.Steps(func() { do(len(s.tlsClient) >= 64, func() { clear(s.tlsClient) }) }, func() { opts = []tls_client.HttpClientOption{} }, func() { opts = append(opts, tls_client.WithTimeoutSeconds(timeout)) }, func() { opts = append(opts, tls_client.WithClientProfile(profiles.Chrome_146)) }, func() { opts = append(opts, tls_client.WithRandomTLSExtensionOrder()) })
	do(proxyURL != "", func() { opts = append(opts, tls_client.WithProxyUrl(normalizeProxyURL(proxyURL))) })
	c, err := tls_client.NewHttpClient(tls_client.NewNoopLogger(), opts...)
	setIf(s.tlsClient, key, c, err == nil)
	return c, err
}
func (s *ProxyService) UpstreamClearance(ctx Ctx, targetURL string) (string, MS) {
	var cfg, u, host, b = config.RuntimeSettings{}, (*url.URL)(nil), "", Clearance{}
	cfg = s.config.Snapshot()
	return config.Lazy2(!cfg.ProxyRuntime.Enabled || cfg.ProxyRuntime.Clearance.Mode == "none", func() (string, MS) { return "", nil }, func() (string, MS) {
		config.Steps(func() { u, _ = url.Parse(targetURL); host = "chatgpt.com" }, func() { do(u != nil && u.Hostname() != "", func() { host = u.Hostname() }) }, func() { s.mu.RLock(); b = s.clearance[host]; s.mu.RUnlock() }, func() { do(time.Now().After(b.ExpiresAt), func() { b, _ = s.RefreshClearance(ctx, targetURL) }) })
		return b.UserAgent, b.Cookies
	})
}
func (s *ProxyService) RefreshClearance(ctx Ctx, targetURL string) (Clearance, error) {
	var cfg, st, host, cookies, payload, body, _v0, _v1, _v2, _v3 = config.RuntimeSettings{}, config.ClearanceSettings{}, "", MS(nil), ([]byte)(nil), ([]byte)(nil), M(nil), (*http.Client)(nil), "", http.Header(nil)
	config.Steps(func() { cfg = s.config.Snapshot(); st = cfg.ProxyRuntime.Clearance })
	return config.Lazy2(!cfg.ProxyRuntime.Enabled || st.Mode == "none", func() (Clearance, error) { return Clearance{}, errors.New("clearance is disabled") }, func() (Clearance, error) {
		u, err := url.Parse(targetURL)
		return config.Lazy2(err != nil, func() (Clearance, error) { return Clearance{}, err }, func() (Clearance, error) {
			host, cookies = cmp.Or(u.Hostname(), "chatgpt.com"), MS{}
			save := func(ua string) (Clearance, error) {
				b := Clearance{cookies, ua, time.Now().Add(time.Duration(st.RefreshInterval) * time.Second)}
				config.Steps(func() { s.mu.Lock(); s.clearance[host] = b; s.mu.Unlock() })
				return b, nil
			}
			if st.Mode == "manual" {
				for it := range strings.SplitSeq(st.CFCookies, ";") {
					k, val, ok := strings.Cut(it, "=")
					setIf(cookies, strings.TrimSpace(k), strings.TrimSpace(val), ok)
				}
				setIf(cookies, "cf_clearance", st.CFClearance, st.CFClearance != "")
				return save(st.UserAgent)
			}
			config.Steps(func() { _v0 = M{}; _v0["cmd"] = "request.get"; _v0["url"] = targetURL }, func() { _v0["maxTimeout"] = st.TimeoutSeconds * 1000 }, func() { _v0["proxy"] = MS{"url": cfg.ProxyRuntime.ProxyURL}; payload, _ = json.Marshal(_v0) }, func() { _v1 = s.Client("", false, false); _v2 = st.FlareSolverrURL + "/v1" }, func() { _v3 = http.Header{"Content-Type": {"application/json"}} }, func() { body, _, err = doHTTP(ctx, _v1, "POST", _v2, _v3, bytes.NewReader(payload), 4<<20) })
			return config.Lazy2(err != nil, func() (Clearance, error) { return Clearance{}, errors.New(redactProxy(err.Error())) }, func() (Clearance, error) {
				var res struct {
					Status   string `json:"status"`
					Solution struct {
						UserAgent string                                 `json:"userAgent"`
						Cookies   []struct{ Name, Value, Domain string } `json:"cookies"`
					} `json:"solution"`
				}
				err := json.Unmarshal(body, &res)
				if err != nil || res.Status != "ok" {
					return Clearance{}, cmp.Or(err, errors.New("clearance refresh returned no bundle"))
				}
				for _, it := range res.Solution.Cookies {
					setIf(cookies, it.Name, it.Value, it.Domain == "" || host == strings.TrimPrefix(it.Domain, ".") || strings.HasSuffix(host, it.Domain))
				}
				return save(res.Solution.UserAgent)
			})
		})
	})
}
func (s *ProxyService) Test(ctx Ctx, proxyURL string) M {
	var started, src, cl, req, r, err, code = time.Time{}, "", tls_client.HttpClient(nil), (*fhttp.Request)(nil), (*fhttp.Response)(nil), error(nil), 0
	config.Steps(func() { started, src = time.Now(), "input" }, func() { do(proxyURL == "", func() { proxyURL, src = s.proxy("", false, true) }); code = 0 })
	run(&err, func() { cl, err = s.TLSClient(proxyURL, false) }, func() { req, err = fhttp.NewRequestWithContext(ctx, "GET", "https://chatgpt.com/api/auth/csrf", nil) }, func() { r, err = cl.Do(req) }, func() { code = r.StatusCode; _ = r.Body.Close() })
	return M{"ok": err == nil && code < 500, "status": code, "latency_ms": time.Since(started).Milliseconds(), "error": lazy(err != nil, func() any { return redactProxy(err.Error()) }, nil), "proxy_source": src, "has_proxy": proxyURL != ""}
}
func (s *ProxyService) proxy(accountProxy string, resource, upstream bool) (string, string) {
	return config.Lazy2(accountProxy != "", func() (string, string) { return normalizeProxyURL(accountProxy), "account" }, func() (string, string) {
		cfg := s.config.Snapshot()
		if upstream && cfg.ProxyRuntime.Enabled && cfg.ProxyRuntime.EgressMode == "single_proxy" {
			if resource && cfg.ProxyRuntime.ResourceProxyURL != "" {
				return normalizeProxyURL(cfg.ProxyRuntime.ResourceProxyURL), "runtime_resource"
			}
			if cfg.ProxyRuntime.ProxyURL != "" {
				return normalizeProxyURL(cfg.ProxyRuntime.ProxyURL), "runtime"
			}
		}
		return iff(cfg.Proxy != "", normalizeProxyURL(cfg.Proxy), ""), iff(cfg.Proxy != "", "global", "direct")
	})
}
func normalizeProxyURL(v string) string {
	do(!strings.Contains(v, "://"), func() { v = "http://" + v })
	for _, p := range []string{"socks://", "socks5://"} {
		rest, ok := strings.CutPrefix(v, p)
		if ok {
			return "socks5h://" + rest
		}
	}
	return v
}
func NewLogService(r *Repo) *LogService                { return &LogService{repo: r} }
func (l *CallLog) Add(m string, d M)                   { l.record(m, nil, d) }
func (l *CallLog) AddIf(ok bool, m string, d M)        { do(ok, func() { l.Add(m, d) }) }
func (l *CallLog) Save(suf, st string, d M)            { l.record(suf, &st, d) }
func (l *CallLog) SaveIf(ok bool, suf, st string, d M) { do(ok, func() { l.Save(suf, st, d) }) }
func (s *LogService) List(c Ctx, a, b, st string, p, n int) ([]Log, int64, error) {
	s.Flush(c)
	return s.repo.Logs(c, a, b, st, p, n)
}
func (s *LogService) CleanupExpired(c Ctx, cut time.Time) error {
	s.Flush(c)
	return s.repo.DB(c).Where("time < ?", cut).Delete(&Log{}).Error
}
func (s *LogService) Delete(c Ctx, ids []string) (int64, error) {
	s.Flush(c)
	res := s.repo.DB(c).Where("id IN ?", ids).Delete(&Log{})
	return res.RowsAffected, res.Error
}
func newLogDetail(id Identity, endpoint, model, stamp, status, stage, reqText string, events []M) M {
	d := M{"key_id": id.ID, "key_name": id.Name, "role": id.Role, "endpoint": endpoint, "model": model, "started_at": stamp, "updated_at": stamp, "duration_ms": int64(0), "status": status, "stage": stage, "events": events}
	config.Steps(func() { setIf(d, "ended_at", any(stamp), status != "running") }, func() { setIf(d, "request_text", any(requestPreview(reqText)), reqText != "") })
	return d
}
func (s *LogService) Flush(ctx Ctx) {
	alt(s == nil || s.repo == nil, func() {}, func() {
		s.mu.Lock()
		hits := slices.Clone(s.hits)
		config.Steps(func() { s.hits = s.hits[:0]; s.mu.Unlock() })
		if len(hits) > 0 {
			_ = s.repo.DB(ctx).CreateInBatches(mapTo(hits, func(h cacheHitLog) Log {
				t := time.Unix(0, h.nano).UTC()
				st := t.Format(time.RFC3339)
				ev := []M{{"time": st, "elapsed_ms": int64(0), "message": "调用已接收"}, {"time": st, "elapsed_ms": int64(0), "message": "命中缓存"}}
				return Log{ID: NewID(""), Time: t, Status: "success", Model: h.model, Summary: h.summary + "命中缓存", Detail: newLogDetail(h.id, h.endpoint, h.model, st, "success", "命中缓存", h.prompt, ev)}
			}), 128).Error
		}
	})
}
func (s *LogService) RecordCacheHit(id Identity, endpoint, model, summary, prompt string) {
	if s != nil && s.repo != nil {
		entry := cacheHitLog{time.Now().UnixNano(), id, endpoint, model, summary, prompt}
		s.mu.Lock()
		alt(len(s.hits) < 4096, func() { s.hits = append(s.hits, entry) }, func() { copy(s.hits, s.hits[1:]); s.hits[len(s.hits)-1] = entry })
		s.mu.Unlock()
	}
}
func (s *LogService) NewCallLog(identity Identity, endpoint, model, summary, requestText string, started time.Time) *CallLog {
	var stamp, events, call, item = "", ([]M)(nil), (*CallLog)(nil), Log{}
	config.Steps(func() { do(started.IsZero(), func() { started = time.Now() }) }, func() { stamp = started.UTC().Format(time.RFC3339) }, func() { events = []M{{"time": stamp, "elapsed_ms": int64(0), "message": "调用已接收"}} })
	detail := newLogDetail(identity, endpoint, model, stamp, "running", "调用已接收", requestText, events)
	config.Steps(func() { call = &CallLog{}; call.service = s; call.identity = identity; call.id = newUUID32() }, func() { call.summary = summary; call.started = started; call.detail = detail }, func() { call.events = events; item = Log{}; item.ID = call.id; item.Time = started }, func() { item.Summary = summary + "调用已接收"; item.Detail = detail })
	alt(s != nil && s.repo != nil && writeCallLog(item.ID, true, func(ctx context.Context) error { return s.repo.SaveLog(ctx, item) }), func() { call.persisted = true }, func() { call.id = "" })
	return call
}
func (l *CallLog) record(message string, status *string, detail M) {
	var now, ev, _v0, _v1 = time.Time{}, M(nil), (func())(nil), (func())(nil)
	alt(l == nil, func() {}, func() {
		l.mu.Lock()
		defer l.mu.Unlock()
		alt(l.finished, func() {}, func() {
			config.Steps(func() { now = time.Now(); ev = M{}; ev["time"] = now.UTC().Format(time.RFC3339) }, func() { ev["elapsed_ms"] = now.Sub(l.started).Milliseconds(); ev["message"] = message }, func() { _v0 = func() { l.finished = true; maps.Copy(l.detail, detail) } }, func() { _v1 = func() { l.detail["ended_at"], l.detail["status"] = ev["time"], *status } }, func() { do(status != nil, _v0, _v1) }, func() { setIf(ev, "detail", any(detail), status == nil && len(detail) > 0) }, func() { l.events = append(l.events, ev) })
			l.detail["updated_at"], l.detail["duration_ms"], l.detail["stage"], l.detail["events"] = ev["time"], ev["elapsed_ms"], message, l.events
			if l.id != "" && l.service != nil && l.service.repo != nil {
				writeCallLog(l.id, status != nil, func(ctx context.Context) error {
					return l.service.repo.UpdateLog(ctx, l.id, l.summary+message, l.detail)
				})
			}
		})
	})
}
func writeCallLog(id string, retry bool, write func(Ctx) error) bool {
	for {
		var ctx, cancel, err = context.Context(nil), context.CancelFunc(nil), error(nil)
		config.Steps(func() { ctx, cancel = context.WithTimeout(context.Background(), 2*time.Second); err = write(ctx) }, func() { cancel() })
		if err == nil {
			return true
		}
		if errors.Is(err, repository.ErrNotFound) || !retry {
			do(!errors.Is(err, repository.ErrNotFound), func() { log.Printf("写入调用日志失败 id=%s: %v", id, err) })
			return false
		}
		config.Steps(func() { retry = false; time.Sleep(100 * time.Millisecond) })
	}
}
func (l *CallLog) Update(detail M) {
	if l != nil {
		l.mu.Lock()
		do(!l.finished, func() { maps.Copy(l.detail, detail) }, func() {
			l.detail["updated_at"], l.detail["duration_ms"] = time.Now().UTC().Format(time.RFC3339), time.Since(l.started).Milliseconds()
		})
		l.mu.Unlock()
	}
}
func NewTaskService(r *Repo, ai *AIService, cfg *Cfg) *TaskService {
	return &TaskService{repo: r, ai: ai, config: cfg}
}
func (s *TaskService) List(ctx Ctx, ownerID string, ids []int64, types []string) (items []Task, missing []int64, err error) {
	var now, found, _v0, _v1, _v2 = int64(0), (map[int64]bool)(nil), false, false, (func())(nil)
	config.Steps(func() { now = time.Now().Unix(); _v0 = now-s.lastCleanup.Load() >= 60 }, func() { do(_v0, func() { _v0 = s.lastCleanup.CompareAndSwap(s.lastCleanup.Load(), now) }) }, func() { do(_v0, func() { err = s.CleanupExpired(ctx) }) })
	return config.Lazy3(err != nil, func() ([]Task, []int64, error) { return nil, nil, err }, func() ([]Task, []int64, error) {
		db := s.repo.DB(ctx).Preload("Results", func(d *gorm.DB) *gorm.DB { return d.Order("position") }).Where("owner_id = ?", ownerID)
		config.Steps(func() { _v1 = len(ids) > 0; _v2 = func() { db = db.Where("id IN ?", ids) } }, func() { alt(_v1, _v2, func() { db = db.Limit(500) }) }, func() { do(len(types) > 0, func() { db = db.Where("type IN ?", types) }) }, func() { items, err = repository.All[Task](db.Order("updated_at DESC")) }, func() { found = make(map[int64]bool, len(items)); missing = []int64{} }, func() { each(items, func(it Task) { found[it.ID] = true }) }, func() { each(ids, func(id int64) { do(!found[id], func() { missing = append(missing, id) }) }) })
		return items, missing, err
	})
}
func (s *TaskService) checkCapacity(ctx Ctx, owner string) error {
	active, err := s.repo.CountActiveTasks(ctx, owner)
	return cmp.Or(err, iff(active >= maxActiveTasks, ErrTooManyTasks, nil))
}
func (s *TaskService) newCallLog(identity Identity, kind, model, prompt string) *CallLog {
	if s.ai == nil || s.ai.logs == nil {
		return nil
	}
	ep := MS{"image_generation": "/api/tasks/image-generation", "image_edit": "/api/tasks/image-edit"}[kind]
	return s.ai.logs.NewCallLog(identity, ep, model, kind+" ", prompt, time.Now())
}
func (s *TaskService) SubmitImage(ctx Ctx, identity Identity, req ImageRequest, historyID, turnID *int64, kind string) (item Task, err error) {
	cfg := s.config.Snapshot()
	req.Model = iff(req.Model == "" || req.Model == "auto", cfg.ImageModelName, req.Model)
	req.BaseURL = cmp.Or(cfg.BaseURL, req.BaseURL)
	reviewEnabled := s.config.AIReviewSettings().Enabled
	if reviewEnabled {
		if err = s.checkCapacity(ctx, identity.ID); err != nil {
			return Task{}, err
		}
	}
	var callLog *CallLog
	if reviewEnabled && s.ai != nil && s.config.MatchSensitiveWord(req.Prompt) == "" {
		callLog = s.newCallLog(identity, kind, req.Model, req.Prompt)
		if err = s.ai.ReviewImageRequest(ctx, req, callLog); err != nil {
			callLog.Save("调用失败", "failed", M{"error": err.Error()})
			return Task{}, err
		}
		req.Reviewed = true
	}
	r := []rune(req.Prompt)
	title := string(r[:min(len(r), 24)])
	if historyID != nil {
		if h, e := repository.First[Task](s.repo.DB(ctx).Where("owner_id = ? AND id = ?", identity.ID, *historyID)); e == nil {
			title = h.Title
		}
	}
	now := time.Now().UTC()
	item, err = s.enqueue(ctx, Task{OwnerID: identity.ID, HistoryID: historyID, TurnID: turnID, Title: title, Type: kind, Status: "queued", Prompt: req.Prompt, Model: req.Model, Size: req.Size, Quality: req.Quality, OutputCount: req.Count, BaseURL: req.BaseURL, CreatedAt: now, UpdatedAt: now})
	if err != nil {
		callLog.Save("调用失败", "failed", M{"error": err.Error()})
		return item, err
	}
	task := item
	go func() {
		bctx, started, rnow := context.Background(), time.Now(), time.Now().UTC()
		task.Status, task.Progress, task.StartedAt, task.UpdatedAt = "running", "", &rnow, rnow
		_, rerr := s.repo.SaveTask(bctx, task)
		if callLog == nil {
			callLog = s.newCallLog(identity, task.Type, task.Model, task.Prompt)
		}
		var results []ImageResult
		if rerr == nil && s.ai != nil {
			results, rerr = s.ai.Images(bctx, req, callLog)
		} else {
			rerr = cmp.Or(rerr, errors.New("AI service unavailable"))
			callLog.Save("调用失败", "failed", M{"error": rerr.Error()})
		}
		ended, dur := time.Now().UTC(), int(time.Since(started).Milliseconds())
		task.EndedAt, task.UpdatedAt, task.DurationMS = &ended, ended, &dur
		if rerr != nil {
			var ie *ImageError
			do(errors.As(rerr, &ie), func() { task.ConversationID, task.AccountEmail = ie.ConversationID, ie.AccountEmail })
			task.Status, task.Error, task.Progress = "error", rerr.Error(), ""
			_, _ = s.repo.SaveTask(bctx, task)
			return
		}
		out := make([]TaskRes, 0, len(results))
		for i, res := range results {
			var sz int64
			do(res.fileRel != "" && s.ai != nil && s.ai.images != nil, func() { f, fe := s.ai.images.getFile(bctx, res.fileRel); setVal(fe == nil, &sz, f.Size) })
			out = append(out, TaskRes{TaskID: task.ID, Position: i, Type: "image", Name: "image-" + strconv.Itoa(i+1) + ".png", URL: res.URL, RevisedPrompt: res.RevisedPrompt, ContentType: "image/png", Size: sz})
		}
		u := ImageUsage(req, results)
		task.InputTokens, task.OutputTokens, task.TotalTokens = u["input_tokens"].(int), u["output_tokens"].(int), u["total_tokens"].(int)
		task.Status, task.Progress = "success", ""
		if cerr := s.repo.CompleteTask(bctx, task, out); cerr != nil {
			task.Status, task.Error = "error", cerr.Error()
			_, _ = s.repo.SaveTask(bctx, task)
		}
	}()
	return item, nil
}
func (s *TaskService) enqueue(ctx Ctx, item Task) (saved Task, err error) {
	s.submitMu.Lock()
	defer s.submitMu.Unlock()
	var created Task
	run(&err, func() { err = s.checkCapacity(ctx, item.OwnerID) }, func() { created, err = s.repo.SaveTask(ctx, item) }, func() { created.HistoryID = cmp.Or(created.HistoryID, &created.ID) }, func() { created.TurnID = cmp.Or(created.TurnID, &created.ID) }, func() { saved, err = s.repo.SaveTask(ctx, created) })
	do(created.ID != 0 && err != nil, func() { _ = s.repo.DB(context.WithoutCancel(ctx)).Delete(&Task{}, "id = ?", created.ID).Error })
	return saved, err
}
func (s *TaskService) CleanupExpired(ctx Ctx) error {
	return lazy(s.config != nil && s.config.Snapshot().Image.RetentionDays > 0, func() error {
		cut := time.Now().AddDate(0, 0, -s.config.Snapshot().Image.RetentionDays)
		return s.repo.DB(ctx).Transaction(func(tx *gorm.DB) error {
			ids := tx.Model(&Task{}).Select("id").Where("status IN ? AND updated_at < ?", []string{"success", "error"}, cut)
			return cmp.Or(tx.Where("task_id IN (?)", ids).Delete(&TaskRes{}).Error, tx.Where("status IN ? AND updated_at < ?", []string{"success", "error"}, cut).Delete(&Task{}).Error)
		})
	}, nil)
}
func NewCatalogService(a *AccountService, p *ProxyService, c *Cfg) *CatalogService {
	return &CatalogService{accounts: a, proxy: p, config: c, models: map[string]map[string]bool{}}
}
func (s *CatalogService) List(ctx Ctx, refresh bool) ([]string, error) {
	var now, parts, total, sig, prevModels, groups, next = time.Time{}, ([]string)(nil), int64(0), "", (map[string]map[string]bool)(nil), (map[string][]Acc)(nil), (map[string]map[string]bool)(nil)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	config.Steps(func() { now = time.Now(); s.mu.RLock() })
	return config.Lazy2(!refresh && now.Before(s.expiresAt) && now.Sub(s.sigCheckedAt) < 5*time.Second, func() ([]string, error) { res := s.unionLocked(s.cachedTotal); s.mu.RUnlock(); return res, nil }, func() ([]string, error) {
		s.mu.RUnlock()
		var rows []struct {
			Type  string
			Count int64
		}
		if err := s.accounts.repo.DB(ctx).Model(&Acc{}).Select("type, count(*) AS count").Where("status NOT IN ?", repository.InactiveStatuses).Group("type").Scan(&rows).Error; err != nil {
			return nil, err
		}
		config.Steps(func() { sort.Slice(rows, func(i, j int) bool { return rows[i].Type < rows[j].Type }) }, func() { parts, total = make([]string, 0, len(rows)), int64(0) })
		for _, r := range rows {
			parts, total = append(parts, r.Type+":"+strconv.FormatInt(r.Count, 10)), total+r.Count
		}
		config.Steps(func() { sig = strings.Join(parts, ","); s.mu.Lock() })
		if !refresh && sig == s.signature && now.Before(s.expiresAt) {
			var res = ([]string)(nil)
			config.Steps(func() { s.sigCheckedAt, s.cachedTotal = now, total; res = s.unionLocked(total); s.mu.Unlock() })
			return res, nil
		}
		config.Steps(func() { prevModels = maps.Clone(s.models); s.mu.Unlock() })
		accounts, err := repository.All[Acc](s.accounts.repo.DB(ctx).Where("status NOT IN ?", repository.InactiveStatuses).Order("id"))
		return config.Lazy2(err != nil, func() ([]string, error) { return nil, err }, func() ([]string, error) {
			config.Steps(func() { groups, next = map[string][]Acc{}, map[string]map[string]bool{} }, func() { each(accounts, func(a Acc) { groups[a.Type] = append(groups[a.Type], a) }) })
			for t, items := range groups {
				tried, ok := map[string]bool{}, false
				for _, acc := range items {
					tok, rerr := s.accounts.RefreshToken(ctx, acc.AccessToken, false)
					if rerr != nil || tried[tok] {
						continue
					}
					tried[tok] = true
					cur, cerr := s.accounts.Account(ctx, tok)
					if cerr == nil {
						list, lerr := chatgpt.NewOpenAIBackendAPI(tok, cur.Proxy, s.proxy, s.config).WithAccountID(cur.AccountID).ListModels(ctx)
						if lerr == nil {
							ms := map[string]bool{}
							each(list, func(it M) { v := cmp.Or(strFromMap(it, "slug"), strFromMap(it, "id")); setIf(ms, v, true, v != "") })
							next[t], ok = ms, true
							break
						}
					}
				}
				do(!ok, func() { setIf(next, t, prevModels[t], prevModels[t] != nil) })
			}
			config.Steps(func() { s.mu.Lock(); s.models = next; s.signature = sig; s.cachedTotal = total }, func() { s.sigCheckedAt = time.Now(); s.expiresAt = time.Now().Add(300 * time.Second) })
			res := s.unionLocked(total)
			s.mu.Unlock()
			return res, nil
		})
	})
}
func (s *CatalogService) unionLocked(total int64) []string {
	u := map[string]bool{}
	config.Steps(func() { config.EachM(s.models, func(_ string, ms map[string]bool) { maps.Copy(u, ms) }) }, func() { setIf(u, s.config.Snapshot().ImageModelName, true, total > 0) })
	return slices.Sorted(maps.Keys(u))
}
