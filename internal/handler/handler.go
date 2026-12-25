package handler

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/protocol"
	"github.com/basketikun/chatgpt2api/internal/repository"
	"github.com/basketikun/chatgpt2api/internal/service"
	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
	"gorm.io/gorm"
	"io"
	"log"
	"maps"
	"math"
	"mime"
	"mime/multipart"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const redacted, maxImageBytes = "[REDACTED]", 50 << 20

var (
	handlerLogMu                               sync.Mutex
	handlerLogOutput                           io.Writer
	conversationTypes, validPlans, validRoutes = map[string]bool{"chat": true, "image": true, "speech": true, "transcription": true}, map[string]bool{"free": true, "plus": true, "team": true, "pro": true}, map[string]bool{"web": true, "codex": true}
	imageParameterFields, imageFieldNormalizer = map[string]bool{"image": true, "image[]": true, "images": true, "images[]": true, "mask": true, "mask[]": true, "b64_json": true, "base64": true, "data": true, "image_url": true}, strings.NewReplacer("-", "", "_", "", ".", "", "[", "", "]", "")
	dialCtrl                                   = func(_, addr string, _ syscall.RawConn) error {
		h, _, _ := net.SplitHostPort(addr)
		ip, e := netip.ParseAddr(h)
		return iff(e != nil || !isPublicIP(ip), errors.New("image_url must point to a public address"), nil)
	}
	imageFetchClient = &http.Client{Timeout: 30 * time.Second, Transport: &http.Transport{DialContext: (&net.Dialer{Timeout: 10 * time.Second, Control: dialCtrl}).DialContext, TLSHandshakeTimeout: 10 * time.Second}}
)

type (
	ctx            = gin.Context
	Ctx            = context.Context
	Cfg            = config.Config
	Hub            = service.Hub
	H              = gin.H
	M              = map[string]any
	MS             = map[string]string
	F              = config.F
	Acc            = repository.Account
	Conv           = repository.Conversation
	Task           = repository.Task
	Key            = repository.APIKey
	CPA            = repository.CPA
	Sub            = repository.Sub
	Job            = repository.ImportJob
	Log            = repository.Log
	imageReference struct{ Value, Name, MIME string }
	AIHandler      struct {
		service  *service.AIService
		logs     *service.LogService
		resolver *localImageResolver
	}
	httpErr struct {
		code int
		msg  string
	}
	decodedImage struct {
		Data       []byte
		Name, MIME string
	}
	imgSet struct {
		data         *[][]byte
		names, mimes *[]string
	}
	hc struct {
		*ctx
		s   *service.Hub
		q   *gorm.DB
		id  int64
		t   string
		cv  Conv
		acc Acc
		key Key
		out any
		err error
	}
)

func iff[T any](ok bool, a, b T) T                            { return config.Iff(ok, a, b) }
func lazy[T any](ok bool, f func() T, b T) T                  { return config.Lazy(ok, f, b) }
func when(ok bool, fns ...func())                             { config.Do(ok, fns...) }
func ifelse(ok bool, a, b func())                             { config.Alt(ok, a, b) }
func altF(ok bool, a, b F)                                    { config.AltF(ok, a, b) }
func steps(fns ...func())                                     { config.Steps(fns...) }
func run(err *error, fns ...func())                           { config.Run(err, fns...) }
func each[T any](in []T, fn func(T))                          { config.Each(in, fn) }
func setIf[K comparable, V any](m map[K]V, k K, v V, ok bool) { config.SetIf(m, k, v, ok) }
func mapList[T any](in []T, fn func(T) H) []H                 { return config.MapTo(in, fn) }
func cReq(c *ctx) Ctx                                         { return c.Request.Context() }
func (h *hc) rc() Ctx                                         { return cReq(h.ctx) }
func (h *hc) uid() string                                     { return identity(h.ctx).ID }
func (h *hc) db() *gorm.DB                                    { return h.s.Repo.DB(h.rc()) }
func (e httpErr) Error() string                               { return e.msg }
func badReq(msg string) error                                 { return httpErr{400, msg} }
func badWrap(e error) error                                   { return lazy(e != nil, func() error { return badReq(e.Error()) }, nil) }
func reqErr(bad bool, msg string) error                       { return iff(bad, badReq(msg), nil) }
func codeErr(a bool, b int, c string) error                   { return iff(a, error(httpErr{b, c}), nil) }
func newUUID32() string                                       { return strings.ReplaceAll(uuid.NewString(), "-", "") }
func strOr(v any, fb string) string                           { s, _ := v.(string); return cmp.Or(s, fb) }
func optJob(j Job) any                                        { j.Normalize(); return iff[any](j.ID == "", nil, j) }
func splitNonEmpty(s string) []string                         { return iff(s == "", []string{}, strings.Split(s, ",")) }
func i64Ptr(v int64) *int64                                   { return &v }
func floatI64Ptr(v any) *int64                                { f, ok := v.(float64); return iff(ok, i64Ptr(int64(f)), nil) }
func intQuery(v string, a int) int                            { n, e := strconv.Atoi(v); return iff(e == nil && n >= 1, n, a) }
func writeError(c *ctx, st int, err error)                    { c.JSON(st, H{"detail": H{"error": err.Error()}}) }
func abortErr(c *ctx, a int, b string)                        { c.AbortWithStatusJSON(a, H{"detail": H{"error": b}}) }
func NewAIHandler(a *service.AIService, l *service.LogService) *AIHandler {
	return &AIHandler{service: a, logs: l}
}
func (h *AIHandler) WithUploads(uploads *service.UploadService, images *service.ImageService, cfg *config.Config) *AIHandler {
	h.resolver = newLocalImageResolver(uploads, images, cfg)
	return h
}
func identity(c *ctx) service.Identity {
	v, _ := c.Get("identity")
	id, _ := v.(service.Identity)
	return id
}
func writeTask(c *ctx, t Task, err error)         { replyJSON(c, taskResponse(t), err) }
func removedH[N any](n N, err error) (any, error) { return H{"removed": n}, err }
func failLog(c *ctx, cl *service.CallLog, st int, e error) {
	steps(func() { cl.Save("调用失败", "failed", M{"error": e.Error()}); writeError(c, st, e) })
}
func notFoundAs[T any](v T, err error, msg string) (T, error) {
	return v, iff(errors.Is(err, repository.ErrNotFound), error(httpErr{404, msg}), err)
}
func userKeyErr(e error) error {
	nf := errors.Is(e, repository.ErrNotFound)
	return lazy(e != nil, func() error {
		return httpErr{iff(nf, 404, 400), iff(nf, "这条用户密钥不存在，可能已经被删除", e.Error())}
	}, nil)
}
func convJSON(it Conv) H {
	return H{"id": it.ID, "title": it.Title, "type": it.Type, "model": it.Model, "messages": it.Messages, "extra": it.Extra, "created_at": it.CreatedAt, "updated_at": it.UpdatedAt}
}
func apiKeyJSON(it Key) H {
	return H{"id": it.ID, "name": it.Name, "role": it.Role, "key": it.Key, "plan": service.SplitPlans(it.Plan), "route": service.SplitRoutes(it.Route), "enabled": it.Enabled, "created_at": it.CreatedAt, "last_used_at": it.LastUsedAt}
}
func addAccsH(c *ctx, s *Hub, b []Acc) (any, error) {
	a, sk, rf, fl, e := s.Accounts.Add(cReq(c), b)
	if errors.Is(e, service.ErrInvalidAccountStatus) {
		return nil, badReq(e.Error())
	}
	return H{"added": a, "skipped": sk, "refreshed": rf, "errors": fl}, e
}
func submitTaskH(c *ctx, s *Hub, req service.ImageRequest, hid, tid *int64, kind string) (any, error) {
	it, e := s.Tasks.SubmitImage(cReq(c), identity(c), req, hid, tid, kind)
	return taskResponse(it), e
}
func replyJSON(c *ctx, val any, err error) {
	if err == nil {
		c.JSON(200, val)
		return
	}
	var he httpErr
	if errors.As(err, &he) {
		writeError(c, he.code, he)
		return
	}
	if errors.Is(err, service.ErrTooManyTasks) {
		writeError(c, 429, err)
		return
	}
	var rev *service.ReviewError
	if errors.As(err, &rev) && rev.Status != 0 {
		writeError(c, rev.Status, rev)
		return
	}
	if errors.Is(err, repository.ErrNotFound) {
		writeError(c, 404, err)
		return
	}
	writeError(c, 500, err)
}
func jh(s *Hub, g gin.IRoutes, m, p string, fns ...func(*hc)) {
	g.Handle(m, p, func(c *ctx) {
		h := &hc{ctx: c, s: s}
		steps(func() { each(fns, func(fn func(*hc)) { when(h.err == nil, func() { fn(h) }) }) }, func() { replyJSON(c, h.out, h.err) })
	})
}
func jb[T any](s *Hub, g gin.IRoutes, m, p, msg string, code int, allowEOF bool, fns ...func(*hc, *T)) {
	jh(s, g, m, p, func(h *hc) {
		var e, _v0, b = error(nil), false, *new(T)
		steps(func() { e = h.ShouldBindJSON(&b); _v0 = e != nil && (!allowEOF || !errors.Is(e, io.EOF)) }, func() { h.err = codeErr(_v0, code, cmp.Or(msg, lazy(e != nil, func() string { return e.Error() }, ""))) }, func() { each(fns, func(fn func(*hc, *T)) { when(h.err == nil, func() { fn(h, &b) }) }) })
	})
}
func loadID[T any](h *hc, msg string) (it T) {
	steps(func() { it, h.err = repository.First[T](h.db().Where("id = ?", h.Param("id"))) }, func() { it, h.err = notFoundAs(it, h.err, msg) })
	return it
}
func withID[T any](s *Hub, g gin.IRoutes, m, p, msg string, fns ...func(*hc, T)) {
	jh(s, g, m, p, func(h *hc) {
		it := loadID[T](h, msg)
		each(fns, func(fn func(*hc, T)) { when(h.err == nil, func() { fn(h, it) }) })
	})
}
func jbID[T, B any](s *Hub, g gin.IRoutes, p, msg string, fns ...func(*hc, T, B)) {
	jb(s, g, "POST", p, "", 400, false, func(h *hc, b *B) {
		it := loadID[T](h, msg)
		each(fns, func(fn func(*hc, T, B)) { when(h.err == nil, func() { fn(h, it, *b) }) })
	})
}
func listSaved[T any](h *hc, lk, ok string, one *T, err error, fn func(T) H) {
	var items []T
	h.err = err
	run(&h.err, func() { items, h.err = repository.All[T](h.db().Order("name")) }, func() { r := H{lk: mapList(items, fn)}; when(one != nil, func() { r[ok] = fn(*one) }); h.out = r })
}
func usersResp(h *hc, one *Key, err error) {
	var it []Key
	var plans []string
	h.err = err
	run(&h.err, func() { it, h.err = repository.All[Key](h.db().Where("role = ?", "user").Order("created_at")) }, func() { plans, h.err = h.s.AvailablePlans(h.rc(), it) }, func() {
		r := H{"items": mapList(it, apiKeyJSON), "plans": plans}
		steps(func() { when(one != nil, func() { r["item"] = apiKeyJSON(*one) }); h.out = r })
	})
}
func (h *hc) parseConvID() {
	id, e := strconv.ParseInt(h.Param("id"), 10, 64)
	h.id, h.err = id, codeErr(e != nil, 422, "对话编号格式不正确")
}
func (h *hc) parseConvScope() {
	steps(func() { h.t = h.Query("type") }, func() { h.err = codeErr(h.t != "" && !conversationTypes[h.t], 422, "对话类型不正确") })
}
func (h *hc) loadConv(msg string) {
	h.parseConvID()
	run(&h.err, func() { h.cv, h.err = repository.First[Conv](h.db().Where("owner_id = ? AND id = ?", h.uid(), h.id)) }, func() { h.cv, h.err = notFoundAs(h.cv, h.err, msg) })
}
func Identity(hub *service.Hub) gin.HandlerFunc {
	return func(c *ctx) {
		hdr, xk := strings.TrimSpace(c.GetHeader("Authorization")), strings.TrimSpace(c.GetHeader("x-api-key"))
		when(!strings.HasPrefix(strings.ToLower(hdr), "bearer ") && xk != "", func() { hdr = "Bearer " + xk })
		id, err := hub.Authenticate(cReq(c), hdr, true)
		ifelse(err != nil, func() { abortErr(c, 401, service.ErrUnauthorized.Error()) }, func() { c.Set("identity", id); c.Next() })
	}
}
func Static(root string) gin.HandlerFunc {
	base, _ := filepath.Abs(root)
	prefix, index := base+string(os.PathSeparator), filepath.Join(base, "index.html")
	return func(c *ctx) {
		var p, m, req, isAPI, info, err, ierr, spa, _v0, _v1, _v2, _v3 = "", "", "", false, os.FileInfo(nil), error(nil), error(nil), false, "", false, (func())(nil), (func())(nil)
		steps(func() { p, m = c.Request.URL.Path, c.Request.Method }, func() { _v0 = filepath.Join(base, filepath.FromSlash(strings.TrimPrefix(p, "/"))) }, func() { req, _ = filepath.Abs(_v0) }, func() { isAPI = p == "/api" || strings.HasPrefix(p, "/api/") || p == "/v1" }, func() { when(!isAPI, func() { isAPI = strings.HasPrefix(p, "/v1/") }) })
		if isAPI || (m != "GET" && m != "HEAD") || (req != base && !strings.HasPrefix(req, prefix)) {
			ifelse(isAPI, func() { writeError(c, 404, errors.New("not found")) }, func() { c.Status(404) })
			return
		}
		steps(func() { c.Header("Cache-Control", "no-cache"); info, err = os.Stat(req); _, ierr = os.Stat(index) }, func() { spa = !strings.HasPrefix(p, "/assets/") && filepath.Ext(p) == "" && ierr == nil }, func() { _v1 = err == nil && !info.IsDir(); _v2 = func() { c.File(req) } }, func() { _v3 = func() { ifelse(spa, func() { c.File(index) }, func() { c.Status(404) }) } }, func() { ifelse(_v1, _v2, _v3) })
	}
}
func requestBaseURL(c *ctx) string {
	var scheme, f, _v0 = "", "", false
	steps(func() { scheme = iff(c.Request.TLS != nil, "https", "http") }, func() { f = strings.TrimSpace(strings.Split(c.GetHeader("X-Forwarded-Proto"), ",")[0]) }, func() { _v0 = strings.EqualFold(f, "http") || strings.EqualFold(f, "https") }, func() { when(_v0, func() { scheme = strings.ToLower(f) }) })
	return scheme + "://" + c.Request.Host
}
func strList(v any, allow map[string]bool) ([]string, bool) {
	arr, ok := v.([]any)
	out := make([]string, 0, len(arr))
	for _, it := range arr {
		s, okS := it.(string)
		steps(func() { ok = ok && okS && (allow == nil || allow[s]); when(ok, func() { out = append(out, s) }) })
	}
	return iff(ok, out, nil), ok
}
func taskResponse(it Task) H {
	start, end := it.CreatedAt, time.Now().UTC()
	steps(func() { when(it.StartedAt != nil, func() { start = *it.StartedAt }) }, func() { when(it.EndedAt != nil, func() { end = *it.EndedAt }) })
	res := mapList(it.Results, func(r repository.TaskResult) H {
		return H{"position": r.Position, "type": r.Type, "name": r.Name, "url": r.URL, "revised_prompt": r.RevisedPrompt, "content_type": r.ContentType, "size": r.Size}
	})
	return H{"id": it.ID, "title": it.Title, "history_id": it.HistoryID, "turn_id": it.TurnID, "type": it.Type, "status": it.Status, "prompt": it.Prompt, "prompt_deleted": it.PromptDeleted, "results_deleted": it.ResultsDeleted, "model": it.Model, "size": it.Size, "quality": it.Quality, "output_count": it.OutputCount, "error": it.Error, "progress": it.Progress, "duration_ms": it.DurationMS, "input_tokens": it.InputTokens, "output_tokens": it.OutputTokens, "total_tokens": it.TotalTokens, "created_at": it.CreatedAt, "updated_at": it.UpdatedAt, "started_at": it.StartedAt, "ended_at": it.EndedAt, "elapsed_seconds": max(0, end.Sub(start).Seconds()), "results": res}
}
func parseIntCount(raw any) (int, bool) {
	f, ok := raw.(float64)
	return iff(raw == nil, 1, int(f)), raw == nil || (ok && f == float64(int(f)))
}
func applyStrFields(src MS, dsts map[string]*string) {
	config.EachM(dsts, func(k string, dst *string) { v, ex := src[k]; when(ex, func() { *dst = v }) })
}
func withSlot(ch chan struct{}, c *ctx, fn func()) {
	select {
	case ch <- struct{}{}:
		defer func() { <-ch }()
		fn()
	case <-cReq(c).Done():
	}
}
func Register(engine *gin.Engine, s *Hub) {
	var imm, img404, relP, authMW, api, admin, v1, _v22, _v23, _v54, _v55, aih, _v75, _v76, ag, wiC, _v92, _v95, _v98, _v101, _v104 = (func(*ctx))(nil), (func(*ctx))(nil), (func(*ctx) string)(nil), gin.HandlerFunc(nil), (*gin.RouterGroup)(nil), (*gin.RouterGroup)(nil), (*gin.RouterGroup)(nil), "", (func(*hc))(nil), "", (func(*hc, *MS))(nil), (*AIHandler)(nil), (func())(nil), (func())(nil), (func(string, string, ...func(*hc)))(nil), (func(string, string, func(*hc, CPA)))(nil), "", "", (func(*hc, *MS))(nil), "", ""
	engine.Use(gin.Recovery(), func(c *ctx) {
		each([]string{"Origin", "Headers", "Methods"}, func(k string) { c.Header("Access-Control-Allow-"+k, "*") })
		ifelse(c.Request.Method == "OPTIONS", func() { c.AbortWithStatus(204) }, c.Next)
	}, func(c *ctx) {
		c.Request.Body = http.MaxBytesReader(c.Writer, c.Request.Body, s.Config.Snapshot().MaxUploadMB<<20)
		c.Next()
	})
	jh(s, engine, "GET", "/version", func(h *hc) { h.out = H{"version": s.Config.Version} })
	jh(s, engine, "POST", "/auth/login", func(h *hc) {
		id, e := s.Authenticate(h.rc(), h.GetHeader("Authorization"), true)
		h.out, h.err = H{"ok": true, "version": s.Config.Version, "role": id.Role, "subject_id": id.ID, "name": id.Name}, codeErr(e != nil, 401, service.ErrUnauthorized.Error())
	})
	slots := make(chan struct{}, 4)
	steps(func() { imm = func(c *ctx) { c.Header("Cache-Control", "public, max-age=31536000, immutable") } }, func() { img404 = func(c *ctx) { writeError(c, 404, errors.New("image not found")) } }, func() { relP = func(c *ctx) string { return strings.TrimPrefix(c.Param("path"), "/") } })
	sendImg := func(c *ctx, rel string, d []byte, e error) {
		ifelse(e != nil, func() { img404(c) }, func() { c.Data(200, service.ContentType(rel), d) })
	}
	sendFile := func(c *ctx, p string, e error) { ifelse(e != nil, func() { img404(c) }, func() { imm(c); c.File(p) }) }
	engine.GET("/images/*path", func(c *ctx) {
		r := relP(c)
		p, e := s.Images.LocalPath(r)
		ifelse(e == nil, func() { imm(c); c.File(p) }, func() { withSlot(slots, c, func() { d, e2 := s.Images.Bytes(cReq(c), r); sendImg(c, r, d, e2) }) })
	})
	engine.GET("/image-thumbnails/*path", func(c *ctx) {
		withSlot(slots, c, func() { p, e := s.Images.Thumbnail(cReq(c), relP(c)); sendFile(c, p, e) })
	})
	steps(func() { authMW = Identity(s); api = engine.Group("/api", authMW) }, func() {
		admin = engine.Group("/api", authMW, func(c *ctx) {
			id, ok := c.Get("identity")
			ifelse(!ok || id.(service.Identity).Role != "admin", func() { abortErr(c, 403, "需要管理员权限才能执行这个操作") }, c.Next)
		})
		v1 = engine.Group("/v1", authMW)
	})
	cpaRes := func(h *hc, one *CPA, e error) {
		listSaved(h, "pools", "pool", one, e, func(it CPA) H {
			return H{"id": it.ID, "name": it.Name, "base_url": it.BaseURL, "import_job": optJob(it.ImportJob)}
		})
	}
	subRes := func(h *hc, one *Sub, e error) {
		listSaved(h, "servers", "server", one, e, func(it Sub) H {
			return H{"id": it.ID, "name": it.Name, "base_url": it.BaseURL, "email": it.Email, "group_id": it.GroupID, "has_api_key": it.APIKey != "", "import_job": optJob(it.ImportJob)}
		})
	}
	jh(s, api, "GET", "/conversations", (*hc).parseConvScope, func(h *hc) { h.q = h.db().Select("id", "title", "type").Where("owner_id = ?", h.uid()) }, func(h *hc) { when(h.t != "", func() { h.q = h.q.Where("type = ?", h.t) }) },
		func(h *hc) {
			it, e := repository.All[Conv](h.q.Order("updated_at DESC"))
			h.out, h.err = mapList(it, func(x Conv) H { return H{"id": x.ID, "title": x.Title, "type": x.Type} }), e
		})
	jb(s, api, "POST", "/conversations", "对话内容格式不正确", 422, false, func(h *hc, b *M) {
		var t1, o1, t2, o2, t3, o3, ex, now = "", false, "", false, "", false, M(nil), time.Time{}
		steps(func() { t1, o1 = (*b)["title"].(string); t2, o2 = (*b)["type"].(string) }, func() { t3, o3 = (*b)["model"].(string); ex, _ = (*b)["extra"].(M); now = time.Now().UTC() })
		h.cv, h.err = Conv{OwnerID: h.uid(), Title: t1, Type: t2, Model: t3, Messages: iff[any]((*b)["messages"] == nil, []M{}, (*b)["messages"]), Extra: iff(ex == nil, M{}, ex), CreatedAt: now, UpdatedAt: now}, codeErr(!o1 || !o2 || !o3 || !conversationTypes[t2], 422, "对话内容格式不正确")
	}, func(h *hc, _ *M) { h.err = h.db().Save(&h.cv).Error; h.out = convJSON(h.cv) })
	jh(s, api, "DELETE", "/conversations", (*hc).parseConvScope, func(h *hc) { h.q = h.db().Where("owner_id = ?", h.uid()) }, func(h *hc) { when(h.t != "", func() { h.q = h.q.Where("type = ?", h.t) }) }, func(h *hc) { d := h.q.Delete(&Conv{}); h.out, h.err = removedH(d.RowsAffected, d.Error) })
	steps(func() { _v22 = "/conversations/:id" }, func() { _v23 = func(h *hc) { h.loadConv("这条对话不存在"); h.out = convJSON(h.cv) } }, func() { jh(s, api, "GET", _v22, _v23) })
	jb(s, api, "PATCH", "/conversations/:id", "对话内容格式不正确", 422, false, func(h *hc, b *M) {
		tp, ok := (*b)["type"].(string)
		h.err = codeErr(ok && !conversationTypes[tp], 422, "对话类型不正确")
	}, func(h *hc, _ *M) { h.loadConv("conversation not found") }, func(h *hc, b *M) {
		h.cv.Title, h.cv.Type = strOr((*b)["title"], h.cv.Title), strOr((*b)["type"], h.cv.Type)
	}, func(h *hc, b *M) { h.cv.Model, h.cv.UpdatedAt = strOr((*b)["model"], h.cv.Model), time.Now().UTC() }, func(h *hc, b *M) {
		var v, ok = M(nil), false
		steps(func() { when((*b)["messages"] != nil, func() { h.cv.Messages = (*b)["messages"] }) }, func() { v, ok = (*b)["extra"].(M); when(ok, func() { h.cv.Extra = v }) })
	}, func(h *hc, _ *M) { h.out, h.err = convJSON(h.cv), h.db().Save(&h.cv).Error })
	jh(s, api, "DELETE", "/conversations/:id", (*hc).parseConvID, func(h *hc) {
		r := h.db().Delete(&Conv{}, "owner_id = ? AND id = ?", h.uid(), h.id)
		steps(func() { h.out = H{"ok": true} }, func() { h.err = cmp.Or(r.Error, codeErr(r.RowsAffected == 0, 404, "conversation not found")) })
	})
	jh(s, api, "GET", "/tasks", func(h *hc) {
		var ids []int64
		for v := range strings.SplitSeq(h.Query("ids"), ",") {
			when(v != "", func() {
				id, e := strconv.ParseInt(v, 10, 64)
				steps(func() { when(e != nil, func() { h.err = badReq("任务编号格式不正确") }) }, func() { ids = append(ids, id) })
			})
		}
		when(h.err == nil, func() {
			it, m, e := s.Tasks.List(h.rc(), h.uid(), ids, splitNonEmpty(h.Query("type")))
			h.out, h.err = H{"items": mapList(it, taskResponse), "missing_ids": m}, e
		})
	})
	jb(s, api, "POST", "/tasks/image-generation", "请填写图片描述", 400, false, func(h *hc, b *M) {
		var _v8, _v9 = (*int64)(nil), (*int64)(nil)
		var pr, n, ok, req, _v0 = "", 0, false, service.ImageRequest{}, error(nil)
		steps(func() { pr = strOr((*b)["prompt"], ""); n, ok = parseIntCount((*b)["n"]) }, func() { _v0 = reqErr(pr == "" || !ok, "请填写图片描述") }, func() { h.err = cmp.Or(_v0, reqErr(n < 1 || n > 4, "n must be between 1 and 4")) }, func() { req = service.ImageRequest{}; req.Prompt = pr; req.Model = strOr((*b)["model"], "") }, func() { req.Count = n; req.Size = strOr((*b)["size"], "") }, func() { req.Quality = strOr((*b)["quality"], "auto"); req.ResponseFormat = "url" }, func() { req.BaseURL = requestBaseURL(h.ctx) })
		when(h.err == nil, func() { _v8 = floatI64Ptr((*b)["history_id"]); _v9 = floatI64Ptr((*b)["turn_id"]) }, func() { h.out, h.err = submitTaskH(h.ctx, s, req, _v8, _v9, "image_generation") })
	})
	localResolver := newLocalImageResolver(s.Uploads, s.Images, s.Config)
	if s.Uploads != nil {
		api.POST("/uploads", handleUploadPost(s.Uploads))
		api.GET("/uploads/*name", handleUploadGet(s.Uploads))
	}
	jh(s, api, "POST", "/tasks/image-edit", func(h *hc) {
		req, e := parseImageRequestWithResolver(h.ctx, localResolver)
		req.ResponseFormat, h.err = "url", reqErr(e != nil || len(req.Images) == 0, cmp.Or(e, errors.New("image file or image_url is required")).Error())
		when(h.err == nil, func() { h.out, h.err = submitTaskH(h.ctx, s, req, req.HistoryID, req.TurnID, "image_edit") })
	})
	jh(s, admin, "GET", "/accounts", func(h *hc) {
		p, sz := intQuery(h.Query("page"), 1), intQuery(h.Query("page_size"), 10)
		items, total, types, err := s.Accounts.List(h.rc(), p, sz, h.Query("query"), h.Query("type"), h.Query("status"))
		if err != nil {
			h.err = err
			return
		}
		view := makeAccountView(s.Accounts)
		h.out = H{"items": view.responses(items), "total": total, "page": p, "page_size": sz, "types": types, "scheduling_mode": view.mode}
	})
	jh(s, admin, "GET", "/accounts/summary", func(h *hc) {
		res, err := s.Accounts.Summary(h.rc())
		if err != nil {
			h.err = err
			return
		}
		payload := H{"scheduling_mode": makeAccountView(s.Accounts).mode}
		for k, v := range res {
			payload[k] = v
		}
		h.out = payload
	})
	jb(s, admin, "POST", "/accounts", "账号数据格式不正确", 400, false, func(h *hc, b *[]Acc) {
		h.err = reqErr(slices.ContainsFunc(*b, func(a Acc) bool { return strings.TrimSpace(a.AccessToken) == "" }), "账号数据格式不正确")
	}, func(h *hc, b *[]Acc) { h.out, h.err = addAccsH(h.ctx, s, *b) })
	jb(s, admin, "DELETE", "/accounts", "请选择要删除的账号", 400, false, func(h *hc, b *map[string][]string) {
		h.err = reqErr(len((*b)["tokens"]) == 0, "请选择要删除的账号")
	}, func(h *hc, b *map[string][]string) {
		h.out, h.err = removedH(s.Accounts.Delete(h.rc(), (*b)["tokens"]))
	})
	jb(s, admin, "POST", "/accounts/update", "请选择要修改的账号", 400, false, func(h *hc, b *M) {
		tok, vals := strOr((*b)["access_token"], ""), M{}
		each([]string{"type", "status", "proxy"}, func(k string) { v, ok := (*b)[k].(string); setIf(vals, k, any(v), ok) })
		if rawQ, hasQ := (*b)["quota"]; hasQ && rawQ != nil {
			f, okF := rawQ.(float64)
			if !okF || math.IsNaN(f) || math.IsInf(f, 0) || math.Trunc(f) != f || f > float64(math.MaxInt32) {
				h.err = badReq("额度必须为非负整数")
				return
			}
			if f < 0 {
				h.err = badReq("额度不能为负数")
				return
			}
			vals["quota"] = int(f)
		}
		h.err = cmp.Or(reqErr(tok == "", "请选择要修改的账号"), reqErr(len(vals) == 0, "还没有检测到改动，请修改后再保存"))
		run(&h.err, func() {
			h.acc, h.err = s.Accounts.Update(h.rc(), tok, vals)
			if errors.Is(h.err, service.ErrInvalidAccountStatus) {
				h.err = badReq(h.err.Error())
			}
		}, func() {
			h.acc, h.err = notFoundAs(h.acc, h.err, "账号不存在")
		}, func() {
			items, _, _, err := s.Accounts.List(h.rc(), 1, 1000000, "", "", "")
			if err != nil {
				h.err = err
				return
			}
			view := makeAccountView(s.Accounts)
			h.out = H{"item": view.response(h.acc), "items": view.responses(items)}
		})
	})
	jb(s, admin, "POST", "/accounts/quota/refresh", "请选择要查询额度的账号", 400, false, func(h *hc, b *MS) { h.err = reqErr((*b)["access_token"] == "", "请选择要查询额度的账号") }, func(h *hc, b *MS) { h.acc, h.err = s.Accounts.RefreshQuota(h.rc(), (*b)["access_token"]) }, func(h *hc, _ *MS) { h.acc, h.err = notFoundAs(h.acc, h.err, "账号不存在") }, func(h *hc, _ *MS) { h.out = H{"item": makeAccountView(s.Accounts).response(h.acc)} })
	jb(s, admin, "POST", "/accounts/cooldown/clear", "请选择要解除冷却的账号", 400, false, func(h *hc, b *MS) { h.err = reqErr(strings.TrimSpace((*b)["access_token"]) == "", "请选择要解除冷却的账号") }, func(h *hc, b *MS) {
		item, err := s.Accounts.ClearCooldown(h.rc(), strings.TrimSpace((*b)["access_token"]))
		if errors.Is(err, service.ErrDynamicSchedulingDisabled) {
			h.err = badReq(err.Error())
			return
		}
		item, err = notFoundAs(item, err, "账号不存在")
		if err != nil {
			h.err = err
			return
		}
		h.out = H{"item": makeAccountView(s.Accounts).response(item)}
	})
	jb(s, admin, "POST", "/accounts/memory/query", "请选择要查询记忆状态的账号", 400, false, func(h *hc, b *MS) { h.err = reqErr(strings.TrimSpace((*b)["access_token"]) == "", "请选择要查询记忆状态的账号") }, func(h *hc, b *MS) {
		settings, item, err := s.Accounts.QueryMemory(h.rc(), strings.TrimSpace((*b)["access_token"]))
		if errors.Is(err, repository.ErrNotFound) {
			h.err = httpErr{404, "账号不存在"}
			return
		}
		if err != nil {
			h.err = accountActionError(err)
			return
		}
		resp := H{"memory_enabled": settings.MemoryEnabled, "item": makeAccountView(s.Accounts).response(item)}
		if settings.MemoryOptedOut != nil {
			resp["memory_opted_out"] = *settings.MemoryOptedOut
		}
		h.out = resp
	})
	admin.POST("/accounts/memory/update", func(c *ctx) {
		var body struct {
			AccessToken string `json:"access_token" binding:"required"`
			Enabled     *bool  `json:"enabled"`
		}
		if err := c.ShouldBindJSON(&body); err != nil || strings.TrimSpace(body.AccessToken) == "" {
			writeError(c, 400, errors.New("请选择要调整记忆开关的账号"))
			return
		}
		if body.Enabled == nil {
			writeError(c, 400, errors.New("请指定要设置的记忆开关状态"))
			return
		}
		settings, item, err := s.Accounts.SetMemoryEnabled(cReq(c), strings.TrimSpace(body.AccessToken), *body.Enabled)
		if errors.Is(err, service.ErrMemoryStateMismatch) {
			c.JSON(502, H{"detail": H{"error": err.Error(), "memory_enabled": settings.MemoryEnabled, "memory_opted_out": settings.MemoryOptedOut}})
			return
		}
		if errors.Is(err, repository.ErrNotFound) {
			writeError(c, 404, errors.New("账号不存在"))
			return
		}
		if err != nil {
			writeError(c, 500, accountActionError(err))
			return
		}
		resp := H{"memory_enabled": settings.MemoryEnabled, "item": makeAccountView(s.Accounts).response(item)}
		if settings.MemoryOptedOut != nil {
			resp["memory_opted_out"] = *settings.MemoryOptedOut
		}
		c.JSON(200, resp)
	})
	jb(s, admin, "POST", "/accounts/conversations/clear", "请选择要清空聊天记录的账号", 400, false, func(h *hc, b *MS) { h.err = reqErr(strings.TrimSpace((*b)["access_token"]) == "", "请选择要清空聊天记录的账号") }, func(h *hc, b *MS) {
		item, err := s.Accounts.ClearConversations(h.rc(), strings.TrimSpace((*b)["access_token"]))
		if errors.Is(err, repository.ErrNotFound) {
			h.err = httpErr{404, "账号不存在"}
			return
		}
		if err != nil {
			h.err = accountActionError(err)
			return
		}
		h.out = H{"cleared": true, "item": makeAccountView(s.Accounts).response(item)}
	})
	steps(func() { _v75 = func() { _v54 = "/accounts/oauth/start" } }, func() { _v76 = func() { _v55 = func(h *hc, b *MS) { h.out = s.OAuthStart((*b)["email_hint"]) } } }, func() { steps(_v75, _v76, func() { jb(s, admin, "POST", _v54, "", 400, true, _v55) }) })
	jb(s, admin, "POST", "/accounts/oauth/finish", "授权信息不完整", 400, false, func(h *hc, b *MS) {
		h.err = reqErr((*b)["session_id"] == "" || (*b)["callback"] == "", "授权信息不完整")
	}, func(h *hc, b *MS) {
		t, e := s.OAuthFinish(h.rc(), (*b)["session_id"], (*b)["callback"])
		when(e == nil, func() {
			h.out, h.err = addAccsH(h.ctx, s, []Acc{{AccessToken: t["access_token"], RefreshToken: t["refresh_token"], IDToken: t["id_token"]}})
		})
		when(e != nil, func() { h.err = badWrap(e) })
	})
	steps(func() { ag = func(m, p string, f ...func(*hc)) { jh(s, admin, m, p, f...) } }, func() { wiC = func(m, p string, f func(*hc, CPA)) { withID(s, admin, m, p, "pool not found", f) } })
	wiS := func(m, p string, f func(*hc, Sub)) { withID(s, admin, m, p, "server not found", f) }
	apS := func(p string, eof bool, f func(*hc, *MS)) { jb(s, admin, "POST", p, "", 400, eof, f) }
	ag("POST", "/accounts/quota", func(h *hc) {
		n, e1, e2 := s.Accounts.RefreshAll(h.rc())
		h.out, h.err = H{"queried": n, "errors": e1}, e2
	})
	ag("GET", "/auth/users", func(h *hc) { usersResp(h, nil, nil) })
	ag("DELETE", "/auth/users/:keyID", func(h *hc) { usersResp(h, nil, userKeyErr(s.DeleteUserKey(h.rc(), h.Param("keyID")))) })
	ag("GET", "/cpa/pools", func(h *hc) { cpaRes(h, nil, nil) })
	wiC("DELETE", "/cpa/pools/:id", func(h *hc, it CPA) { cpaRes(h, nil, h.db().Delete(&CPA{}, "id = ?", it.ID).Error) })
	wiC("GET", "/cpa/pools/:id/files", func(h *hc, it CPA) { f, e := s.CPAFiles(h.rc(), it); h.out, h.err = H{"pool_id": it.ID, "files": f}, e })
	steps(func() { _v92 = "/cpa/pools/:id/import" }, func() { wiC("GET", _v92, func(h *hc, it CPA) { h.out = H{"import_job": optJob(it.ImportJob)} }) }, func() { ag("GET", "/sub2api/servers", func(h *hc) { subRes(h, nil, nil) }) })
	wiS("DELETE", "/sub2api/servers/:id", func(h *hc, it Sub) { subRes(h, nil, h.db().Delete(&Sub{}, "id = ?", it.ID).Error) })
	steps(func() { _v95 = "/sub2api/servers/:id/import" }, func() { wiS("GET", _v95, func(h *hc, it Sub) { h.out = H{"import_job": optJob(it.ImportJob)} }) }, func() { ag("GET", "/settings", func(h *hc) { h.out = H{"config": s.Config.Public()} }) })
	jb(s, admin, "POST", "/settings", "设置内容格式不正确", 400, false, func(h *hc, b *M) {
		r, e := s.Config.Update(*b)
		if _, changed := (*b)["image_scheduling_mode"]; changed && e == nil && s.AI != nil {
			if migrateErr := s.AI.PrepareImageScheduling(h.rc()); migrateErr != nil {
				h.err = errors.New("设置已保存，迁移历史限流账号失败：" + migrateErr.Error())
				return
			}
		}
		h.out, h.err = H{"config": r}, e
	})
	steps(func() { _v98 = func(h *hc, b *MS) { h.out = H{"result": s.Proxy.Test(h.rc(), (*b)["url"])} } }, func() { apS("/proxy/test", false, _v98) })
	apS("/ai-review/test", true, func(h *hc, b *MS) { h.out = H{"result": s.AI.TestAIReview(h.rc(), (*b)["prompt"])} })
	steps(func() { _v101 = "/image-storage/test" }, func() { ag("POST", _v101, func(h *hc) { h.out = H{"result": s.Images.TestWebDAV()} }) })
	ag("POST", "/image-storage/sync", func(h *hc) { r, e := s.Images.Sync(h.rc()); h.out, h.err = H{"result": r}, badWrap(e) })
	steps(func() { ag("GET", "/images/storage", func(h *hc) { h.out, h.err = s.Images.Stats() }) }, func() { _v104 = "/images/storage/compress" }, func() { ag("POST", _v104, func(h *hc) { h.out, h.err = s.Images.Compress() }) })
	jb(s, admin, "POST", "/logs/delete", "", 400, false, func(h *hc, b *struct{ IDs []string }) { h.out, h.err = removedH(s.Logs.Delete(h.rc(), b.IDs)) })
	steps(func() { aih = NewAIHandler(s.AI, s.Logs).WithUploads(s.Uploads, s.Images, s.Config); v1.POST("/images/generations", aih.images) }, func() { v1.POST("/images/edits", aih.images); v1.POST("/chat/completions", aih.chat) }, func() { v1.POST("/responses", aih.responses); v1.POST("/messages", aih.messages) })
	jb(s, admin, "POST", "/auth/users", "请求参数格式不正确", 400, false, func(h *hc, b *struct {
		Name  string   `json:"name"`
		Key   string   `json:"key"`
		Plan  []string `json:"plan"`
		Route []string `json:"route"`
	}) {
		var e error
		h.key, e = s.CreateUserKey(h.rc(), b.Name, b.Key, b.Plan, b.Route)
		usersResp(h, &h.key, badWrap(e))
	})
	jb(s, admin, "POST", "/auth/users/:keyID", "请求参数格式不正确", 400, false, func(h *hc, b *struct {
		Name    *string  `json:"name"`
		Enabled *bool    `json:"enabled"`
		Key     *string  `json:"key"`
		Plan    []string `json:"plan"`
		Route   []string `json:"route"`
	}) {
		e := reqErr(b.Name == nil && b.Enabled == nil && b.Key == nil && b.Plan == nil && b.Route == nil, "还没有检测到改动，请修改后再保存")
		run(&e, func() {
			h.key, e = s.UpdateUserKey(h.rc(), h.Param("keyID"), b.Name, b.Enabled, b.Key, b.Plan, b.Route)
			e = userKeyErr(e)
		})
		usersResp(h, &h.key, e)
	})
	jobH := func(j service.Job, e error) (H, error) { return H{"import_job": j}, e }
	withTO := func(h *hc, sec time.Duration, fn func(Ctx)) {
		rc, cl := context.WithTimeout(h.rc(), sec*time.Second)
		defer cl()
		fn(rc)
	}
	jbID(s, admin, "/cpa/pools/:id", "pool not found", func(h *hc, it CPA, b MS) {
		applyStrFields(b, map[string]*string{"name": &it.Name, "base_url": &it.BaseURL, "secret_key": &it.SecretKey})
		cpaRes(h, &it, h.db().Save(&it).Error)
	})
	jbID(s, admin, "/cpa/pools/:id/import", "pool not found", func(h *hc, _ CPA, b map[string][]string) { h.err = reqErr(b["names"] == nil, "names is required") }, func(h *hc, it CPA, b map[string][]string) { h.out, h.err = jobH(s.ImportCPA(h.rc(), it, b["names"])) })
	jb(s, admin, "POST", "/cpa/pools", "请填写服务地址和密钥", 400, false, func(h *hc, b *MS) {
		h.err = reqErr((*b)["base_url"] == "" || (*b)["secret_key"] == "", "请填写服务地址和密钥")
	}, func(h *hc, b *MS) {
		it := CPA{ID: newUUID32(), Name: (*b)["name"], BaseURL: (*b)["base_url"], SecretKey: (*b)["secret_key"]}
		cpaRes(h, &it, h.db().Save(&it).Error)
	})
	jb(s, admin, "POST", "/sub2api/servers", "请填写服务地址以及登录信息或密钥", 400, false, func(h *hc, b *MS) {
		h.err = reqErr((*b)["base_url"] == "" || ((*b)["api_key"] == "" && ((*b)["email"] == "" || (*b)["password"] == "")), "请填写服务地址以及登录信息或密钥")
	}, func(h *hc, b *MS) {
		it := Sub{ID: newUUID32(), Name: (*b)["name"], BaseURL: (*b)["base_url"], Email: (*b)["email"], Password: (*b)["password"], APIKey: (*b)["api_key"], GroupID: (*b)["group_id"]}
		subRes(h, &it, h.db().Save(&it).Error)
	})
	jbID(s, admin, "/sub2api/servers/:id", "server not found", func(h *hc, it Sub, b MS) {
		steps(func() {
			applyStrFields(b, map[string]*string{"name": &it.Name, "base_url": &it.BaseURL, "email": &it.Email, "password": &it.Password, "api_key": &it.APIKey, "group_id": &it.GroupID})
		}, func() { subRes(h, &it, h.db().Save(&it).Error) })
	})
	wiS("GET", "/sub2api/servers/:id/groups", func(h *hc, it Sub) {
		steps(func() { g, e := s.SubGroups(h.rc(), it); h.out, h.err = H{"server_id": it.ID, "groups": g}, e })
	})
	wiS("GET", "/sub2api/servers/:id/accounts", func(h *hc, it Sub) {
		steps(func() {
			var p, sz, a, t, e = 0, 0, ([]service.M)(nil), 0, error(nil)
			steps(func() { p, _ = strconv.Atoi(h.Query("page")); sz, _ = strconv.Atoi(h.Query("size")) }, func() { a, t, e = s.SubAccounts(h.rc(), it, p, sz, h.Query("search")) }, func() { h.out, h.err = H{"server_id": it.ID, "accounts": a, "total": t}, e })
		})
	})
	jbID(s, admin, "/sub2api/servers/:id/import", "server not found", func(h *hc, it Sub, b M) {
		var ids, all = ([]string)(nil), false
		steps(func() { ids, _ = strList(b["account_ids"], nil); all, _ = b["all"].(bool) }, func() { h.out, h.err = jobH(s.ImportSub(h.rc(), it, ids, all, strOr(b["search"], ""))) })
	})
	jb(s, admin, "POST", "/proxy/clearance/test", "", 400, false, func(h *hc, b *MS) { h.err = reqErr((*b)["target_url"] == "", "target_url is required") }, func(h *hc, b *MS) {
		steps(func() {
			cb, e := s.Proxy.RefreshClearance(h.rc(), (*b)["target_url"])
			h.out, h.err = H{"result": H{"ok": true, "cookie_count": len(cb.Cookies), "expires_at": cb.ExpiresAt}}, e
		})
	})
	ag("GET", "/images", func(h *hc) {
		items, e := s.Images.List(h.rc(), requestBaseURL(h.ctx), h.Query("query"), h.Query("start_date"), h.Query("end_date"))
		grp, ord := map[string][]M{}, []string{}
		each(items, func(it M) {
			d := it["date"].(string)
			steps(func() { when(grp[d] == nil, func() { ord = append(ord, d) }); grp[d] = append(grp[d], it) })
		})
		h.out, h.err = H{"items": items, "groups": mapList(ord, func(d string) H { return H{"date": d, "items": grp[d]} })}, e
	})
	jb(s, admin, "POST", "/images/delete", "", 400, false, func(h *hc, b *M) {
		steps(func() {
			ps, _ := strList((*b)["paths"], nil)
			all, _ := (*b)["all_matching"].(bool)
			h.out, h.err = removedH(s.Images.DeleteMatching(h.rc(), ps, strOr((*b)["query"], ""), strOr((*b)["start_date"], ""), strOr((*b)["end_date"], ""), all))
		})
	})
	sendAttach := func(c *ctx, name, ct string, d []byte) {
		steps(func() { c.Header("Content-Disposition", `attachment; filename="`+name+`"`); c.Data(200, ct, d) })
	}
	admin.POST("/images/download", func(c *ctx) {
		var b, buf = map[string][]string(nil), bytes.Buffer{}
		e := c.ShouldBindJSON(&b)
		ifelse(e != nil || b["paths"] == nil, func() { writeError(c, 400, cmp.Or(e, errors.New("paths is required"))) }, func() {
			_, err := notFoundAs(0, s.Images.Zip(cReq(c), b["paths"], &buf), "no images found")
			ifelse(err != nil, func() { replyJSON(c, nil, err) }, func() { sendAttach(c, "images.zip", "application/zip", buf.Bytes()) })
		})
	})
	admin.GET("/images/download/*path", func(c *ctx) {
		steps(func() {
			var r, d, e, _v0, _v1 = "", ([]byte)(nil), error(nil), (func())(nil), (func())(nil)
			steps(func() { r = relP(c); d, e = s.Images.Bytes(cReq(c), r); _v0 = func() { img404(c) } }, func() { _v1 = func() { sendAttach(c, filepath.Base(r), service.ContentType(r), d) } }, func() { ifelse(e != nil, _v0, _v1) })
		})
	})
	ag("POST", "/images/storage/cleanup-to-target", func(h *hc) {
		steps(func() {
			var t, d = int64(0), false
			steps(func() { t, _ = strconv.ParseInt(h.DefaultQuery("target_free_mb", "500"), 10, 64) }, func() { d, _ = strconv.ParseBool(h.DefaultQuery("dry_run", "false")) }, func() { h.out, h.err = s.Images.Cleanup(h.rc(), t, d) })
		})
	})
	ag("GET", "/logs", func(h *hc) {
		var p, sz, now, items, total, e, _v0, _v1, _v2 = 0, 0, time.Time{}, ([]service.Log)(nil), int64(0), error(nil), Ctx(nil), "", ""
		steps(func() { p = max(intQuery(h.Query("page"), 1), 1) }, func() { sz = min(max(intQuery(h.Query("page_size"), 20), 1), 100); now = time.Now().UTC() }, func() { _v0 = h.rc(); _v1 = h.Query("start_date"); _v2 = h.Query("end_date") }, func() { items, total, e = s.Logs.List(_v0, _v1, _v2, strings.TrimSpace(h.Query("status")), p, sz) })
		out := mapList(items, func(it Log) H {
			row := H{"id": it.ID, "time": it.Time, "summary": it.Summary, "detail": it.Detail}
			setIf(row, "elapsed_ms", any(max(iff(!it.Time.IsZero(), max(int64(0), now.Sub(it.Time).Milliseconds()), int64(0)), int64(it.DurationMS))), it.Detail["status"] == "running")
			return row
		})
		steps(func() { h.out = H{"items": out, "total": total, "page": p, "page_size": sz, "server_time": now} }, func() { h.err = e })
	})
	ag("GET", "/overview/calls", func(h *hc) { h.t = h.Query("period") }, func(h *hc) { h.err = reqErr(h.t != "24h" && h.t != "7d", "请选择近 24 小时或近 7 天") }, func(h *hc) { withTO(h, 10, func(rc Ctx) { h.out, h.err = s.OverviewCalls(rc, h.t) }) })
	ag("GET", "/overview/system", func(h *hc) { withTO(h, 5, func(rc Ctx) { h.out = s.OverviewSystem(rc) }) })
	jh(s, v1, "GET", "/models", func(h *hc) {
		var rf, ids, e, im = false, ([]string)(nil), error(nil), ""
		steps(func() { rf, _ = strconv.ParseBool(h.Query("refresh")); ids, e = s.Catalog.List(h.rc(), rf) }, func() { im = s.Config.Snapshot().ImageModelName })
		h.out, h.err = H{"object": "list", "data": mapList(ids, func(id string) H {
			m := H{"id": id, "object": "model", "created": 0, "owned_by": "chatgpt2api", "permission": []any{}, "root": id, "parent": nil}
			setIf(m, "type", any("image"), id == im)
			return m
		})}, lazy(e != nil, func() error { return httpErr{502, e.Error()} }, nil)
	})
	v1.POST("/audio/speech", func(c *ctx) {
		var b, err, m, cl, d, ct, e, _v0, _v1 = MS(nil), error(nil), "", (*service.CallLog)(nil), ([]byte)(nil), "", error(nil), service.Identity{}, ""
		err = c.ShouldBindJSON(&b)
		if err != nil || strings.TrimSpace(b["input"]) == "" {
			writeError(c, 400, iff(err != nil, errors.New("请求体不是合法的 JSON"), errors.New("input is required")))
			return
		}
		steps(func() { m = cmp.Or(b["model"], "gpt-tts"); _v0 = identity(c); _v1 = c.Request.URL.Path }, func() { cl = s.Logs.NewCallLog(_v0, _v1, m, "语音合成", b["input"], time.Now()) }, func() { d, ct, e = s.Speech(cReq(c), m, b["input"], b["voice"], b["response_format"], cl) })
		altF(e != nil, F{func() { cl.Save("语音合成失败", "failed", M{"error": e.Error()}) }, func() { writeError(c, 502, e) }}, F{func() { cl.Save("语音合成完成", "success", M{"bytes": len(d), "content_type": ct}) }, func() { c.Data(200, ct, d) }})
	})
	v1.POST("/audio/transcriptions", func(c *ctx) {
		checkMax := func(err, fb error) {
			var maxErr, isMax, _v0, _v1 = (*http.MaxBytesError)(nil), false, 0, error(nil)
			steps(func() { isMax = errors.As(err, &maxErr); _v0 = iff(isMax, 413, 400) }, func() { _v1 = iff(isMax, errors.New("上传文件超过大小限制"), cmp.Or(fb, err)) }, func() { writeError(c, _v0, _v1) })
		}
		file, hdr, err := c.Request.FormFile("file")
		ifelse(err != nil, func() { checkMax(err, errors.New("file is required")) }, func() {
			defer file.Close()
			data, err := io.ReadAll(file)
			ifelse(err != nil || len(data) == 0, func() { checkMax(err, errors.New("上传的音频是空的")) }, func() {
				var cl, t, err, _v0, _v1, _v2, _v3, _v4, _v5, _v6 = (*service.CallLog)(nil), "", error(nil), service.Identity{}, "", "", Ctx(nil), "", false, (func())(nil)
				steps(func() { _v0 = identity(c); _v1 = c.Request.URL.Path }, func() { _v2 = c.DefaultPostForm("model", "gpt-transcribe") }, func() { cl = s.Logs.NewCallLog(_v0, _v1, _v2, "语音转写", hdr.Filename, time.Now()) }, func() { _v3 = cReq(c); _v4 = cmp.Or(hdr.Header.Get("Content-Type"), "application/octet-stream") }, func() { t, err = s.Transcribe(_v3, data, hdr.Filename, _v4, cl) })
				altF(err != nil, F{func() { cl.Save("语音转写失败", "failed", M{"error": err.Error()}) }, func() { writeError(c, 502, err) }}, F{func() { cl.Save("语音转写完成", "success", M{"chars": len([]rune(t))}) }, func() { _v5 = c.PostForm("response_format") == "text" }, func() { _v6 = func() { c.Data(200, "text/plain; charset=utf-8", []byte(t)) } }, func() { ifelse(_v5, _v6, func() { c.JSON(200, H{"text": t}) }) }})
			})
		})
	})
	engine.NoRoute(Static("web"))
}
func bindJSONMap(c *ctx) (body M, err error) {
	raw, err := io.ReadAll(c.Request.Body)
	when(err == nil, func() { err = json.Unmarshal(raw, &body) })
	return body, cmp.Or(err, iff(body == nil, errors.New("JSON object is required"), nil))
}
func defaultModel(body M) string { m := strOr(body["model"], "auto"); body["model"] = m; return m }
func (h *AIHandler) prepareCallLog(c *ctx, protoName, summary, model string, body M, rawMsgs, msgs []M, stream, search bool) (*service.CallLog, string, bool) {
	newLog := func() *service.CallLog {
		return h.logs.NewCallLog(identity(c), c.Request.URL.Path, model, summary, service.PreviewMessages(msgs), time.Now())
	}
	if h.service != nil && h.service.TextReviewEnabled() {
		cl := newLog()
		if h.rejectOnTextReview(c, rawMsgs, cl) {
			return nil, "", true
		}
		key, hit := h.replayProtocol(c, cl, protoName, summary, model, body, msgs, stream, search)
		return cl, key, hit
	}
	if protoName == "" {
		return newLog(), "", false
	}
	key, hit := h.replayProtocol(c, nil, protoName, summary, model, body, msgs, stream, search)
	return lazy(!hit, newLog, nil), key, hit
}
func (h *AIHandler) chat(c *ctx) {
	var _v10 = ([]service.M)(nil)
	var body, err, model, effort, cacheKey, rawMessages, messages, fnTools, stream, search, incUsage, done, isImg, callLog, opts, id, created, anns, _v2, _v15, _v16, _v18 = M(nil), error(nil), "", "", "", ([]M)(nil), ([]M)(nil), false, false, false, false, false, false, (*service.CallLog)(nil), M(nil), "", int64(0), ([]M)(nil), false, false, (func())(nil), (func())(nil)
	body, err = bindJSONMap(c)
	run(&err, func() {
		model = defaultModel(body)
		mods, _ := body["modalities"].([]any)
		isImg = (h.service != nil && h.service.IsImageModel(model)) || slices.ContainsFunc(mods, func(m any) bool { return strings.EqualFold(strings.TrimSpace(strOr(m, "")), "image") }) || hasResponseImageGenerationTool(body)
	}, func() {
		when(isImg, func() { logImageJSONRequest(c, body) }, func() {
			err = errors.New("image generation is not supported on /v1/chat/completions; use /v1/images/generations or /v1/images/edits instead")
		})
	}, func() {
		rawList, _ := body["messages"].([]any)
		each(rawList, func(it any) { m, ok := it.(M); when(ok, func() { messages = append(messages, m) }) })
		messages = protocol.NormalizeChatMessages(messages)
	}, func() {
		var pr, okP, _v0, _v1 = "", false, false, error(nil)
		steps(func() { pr, okP = body["prompt"].(string); _v0 = len(messages) == 0 && okP }, func() { when(_v0, func() { messages = []M{{"role": "user", "content": pr}} }) }, func() { _v1 = iff(len(messages) == 0, errors.New("messages or prompt is required"), nil) }, func() { err = cmp.Or(_v1, decodeMessageImages(c, messages, h.resolver)) })
	}, func() { rawMessages = messages; fnTools = hasFunctionTools(body["tools"]) }, func() { stream = body["stream"] == true; _v10 = h.service.PrepareMessages(messages) }, func() { messages = protocol.WithToolPrompt(_v10, body["tools"], body["tool_choice"]) },
		func() {
			effort, search = thinkingEffort(body), protocol.WebSearchRequested(body) && !protocol.HasUnsupportedTools(body["tools"], map[string]bool{"web_search": true, "web_search_preview": true, "web_search_preview_2025_03_11": true})
			err = iff(search && protocol.SearchQuery(messages) == "", errors.New("messages or prompt is required for web search"), nil)
		})
	ifelse(err != nil, func() { writeError(c, 400, err) }, func() {
		steps(func() { opts, _ = body["stream_options"].(M); incUsage, _ = opts["include_usage"].(bool) })
		callLog, cacheKey, done = h.prepareCallLog(c, "chat.completions", "文本生成", model, body, rawMessages, messages, stream, search)
		ifelse(done, func() {}, func() {
			id, created = service.NewID("chatcmpl-"), time.Now().Unix()
			if stream {
				var _v3, _v4 = (func())(nil), false
				var emit, finish, onDelta, text, err, reason, delta, calls = (func(H))(nil), (func(bool))(nil), (func(string) error)(nil), "", error(nil), "", H(nil), ([]protocol.ToolCall)(nil)
				emit, finish = h.streamProtocol(c, cacheKey)
				chunk := func(d H, r any) {
					emit(H{"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": []any{H{"index": 0, "delta": d, "finish_reason": r}}})
				}
				chunk(H{"role": "assistant"}, nil)
				when(!fnTools, func() { onDelta = func(d string) error { chunk(H{"content": d}, nil); return nil } })
				steps(func() { text, err = h.service.Text(cReq(c), model, messages, effort, search, onDelta, callLog) }, func() { reason, delta = "stop", H{} })
				altF(err != nil, F{func() { emit(H{"error": H{"message": err.Error(), "type": "upstream_error"}}) }}, F{func() { _v3 = func() { delta = H{"content": protocol.VisibleToolText(text)} } }, func() { when(fnTools, _v3, func() { calls = protocol.ParseToolCalls(text) }) }, func() { _v4 = len(calls) > 0 }, func() { when(_v4, func() { delta["tool_calls"], reason = openAIToolCalls(calls), "tool_calls" }) },
					func() { when(fnTools, func() { chunk(delta, nil) }); chunk(H{}, reason) }})
				usageEv := H{"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": []any{}, "usage": lazy(incUsage, func() M { return service.CompletionUsage(messages, text, model) }, nil)}
				steps(func() { when(incUsage, func() { emit(usageEv) }); finish(err == nil) })
				return
			}
			text, err := h.service.Text(cReq(c), model, messages, effort, search, nil, callLog)
			msg, finish := H{"role": "assistant", "content": text}, "stop"
			calls := lazy(err == nil && fnTools, func() []protocol.ToolCall { return protocol.ParseToolCalls(text) }, nil)
			steps(func() { _v15 = len(calls) > 0 }, func() { _v16 = func() { msg["content"], finish = protocol.VisibleToolText(text), "tool_calls" } }, func() { when(_v15, _v16, func() { msg["tool_calls"] = openAIToolCalls(calls) }) }, func() { _v2 = err == nil && search }, func() { anns = lazy(_v2, func() []M { return protocol.SearchAnnotations(text) }, nil) })
			setIf(msg, "annotations", any(mapList(anns, func(a M) H { return H{"type": "url_citation", "url_citation": a} })), len(anns) > 0)
			pay := lazy(err == nil, func() H {
				return H{"id": id, "object": "chat.completion", "created": created, "model": model, "choices": []any{M{"index": 0, "message": msg, "finish_reason": finish}}, "usage": service.CompletionUsage(messages, text, model)}
			}, nil)
			steps(func() { _v18 = func() { writeError(c, 502, err) } }, func() { ifelse(err != nil, _v18, func() { h.writeProtocolJSON(c, cacheKey, pay) }) })
		})
	})
}
func (h *AIHandler) responses(c *ctx) {
	var body, err, model, isImg, callLog, rawMessages, stream, fnTools, messages, id, created, q, _v8, _v11, _v12, _v15 = M(nil), error(nil), "", false, (*service.CallLog)(nil), ([]protocol.M)(nil), false, false, ([]M)(nil), "", int64(0), "", (func())(nil), error(nil), false, (func())(nil)
	body, err = bindJSONMap(c)
	ifelse(err != nil, func() { writeError(c, 400, err) }, func() {
		var _v3, _v5 = service.Identity{}, ""
		model = defaultModel(body)
		if h.service != nil && h.service.IsImageModel(model) {
			logImageJSONRequest(c, body)
			writeError(c, 400, errors.New("image model is not supported on /v1/responses; use /v1/images/generations or /v1/images/edits instead"))
			return
		}
		isImg = hasResponseImageGenerationTool(body)
		when(isImg, func() { _v3 = identity(c); _v5 = c.Request.URL.Path }, func() { callLog = h.logs.NewCallLog(_v3, _v5, model, "Responses", "", time.Now()) }, func() { logImageJSONRequest(c, body) })
		steps(func() { rawMessages = protocol.MessagesFromInput(body["input"], body["instructions"]) }, func() { stream = body["stream"] == true })
		search := protocol.ResponseSearchRequested(body) && !protocol.HasUnsupportedTools(body["tools"], map[string]bool{"function": true, "image_generation": true, "web_search": true, "web_search_preview": true, "web_search_preview_2025_03_11": true})
		steps(func() { fnTools, messages = !search && hasFunctionTools(body["tools"]), []M(nil) }, func() { _v8 = func() { err = decodeMessageImages(c, rawMessages, h.resolver) } }, func() { run(&err, _v8, func() { messages = h.service.PrepareMessages(rawMessages) }) })
		when(err == nil && fnTools, func() { messages = protocol.WithToolPrompt(messages, body["tools"], body["tool_choice"]) })
		steps(func() { _v12 = search && protocol.SearchQuery(messages) == "" }, func() { _v11 = iff(_v12, errors.New("input text is required for web_search"), nil) }, func() { err = cmp.Or(err, _v11) })
		ifelse(err != nil, func() { failLog(c, callLog, 400, err) }, func() {
			id, created = service.NewID("resp_"), time.Now().Unix()
			if isImg {
				var req, results, err, output, evs = service.ImageRequest{}, ([]service.ImageResult)(nil), error(nil), ([]any)(nil), ([]any)(nil)
				steps(func() { req = imageRequestFromMessages(rawMessages, model, body, requestBaseURL(c)) }, func() { req.ResponseFormat = "b64_json"; results, err = h.service.Images(cReq(c), req, callLog) })
				each(results, func(r service.ImageResult) {
					var u, val, it = "", "", H(nil)
					steps(func() { u = strings.TrimSpace(r.URL) }, func() { val = cmp.Or(strings.TrimSpace(r.B64), strings.TrimSpace(r.URL)); it = H{} }, func() { it["id"] = service.NewID("ig_"); it["type"] = "image_generation_call" }, func() { it["status"] = "completed"; it["result"] = val }, func() { it["revised_prompt"] = cmp.Or(strings.TrimSpace(r.RevisedPrompt), req.Prompt) }, func() { setIf(it, "url", any(u), u != "") })
					when(val != "", func() {
						evs, output = append(evs, H{"type": "response.output_item.done", "output_index": len(output), "item": it}), append(output, it)
					})
				})
				resp := lazy(err == nil, func() H {
					return completedResponse(id, model, created, output, service.ImageUsage(req, results), false)
				}, nil)
				allEvs := append(append([]any{responseCreated(id, model, created)}, evs...), H{"type": "response.completed", "response": resp})
				altF(err != nil, F{func() { writeImageError(c, err) }}, F{func() { ifelse(!stream, func() { c.JSON(200, resp) }, func() { sseDone(c, allEvs...) }) }})
				return
			}
			callLog, cacheKey, done := h.prepareCallLog(c, "responses", "Responses", model, body, rawMessages, messages, stream, search)
			ifelse(done, func() {}, func() {
				var _v4 = (func())(nil)
				q = lazy(search, func() string { return protocol.SearchQuery(messages) }, "")
				if stream {
					var itemID, outIdx, searchID, emit, finish, onDelta, text, err, items, parallel, si, it, _v0, _v1, _v2 = "", 0, "", (func(H))(nil), (func(bool))(nil), (func(string) error)(nil), "", error(nil), ([]any)(nil), false, H(nil), H(nil), context.Context(nil), "", (func())(nil)
					steps(func() { itemID, outIdx, searchID = service.NewID("msg_"), 0, "" }, func() { emit, finish = h.streamProtocol(c, cacheKey); emit(responseCreated(id, model, created)) }, func() { when(search, func() { searchID, outIdx = service.NewID("ws_"), 1 }) })
					wsStart := []H{{"type": "response.output_item.added", "output_index": 0, "item": webSearchItem(q, searchID, "in_progress")}, {"type": "response.web_search_call.in_progress", "output_index": 0, "item_id": searchID}, {"type": "response.web_search_call.searching", "output_index": 0, "item_id": searchID}}
					when(search, func() { each(wsStart, emit) })
					addText := func() {
						emit(H{"type": "response.output_item.added", "output_index": outIdx, "item": textOutputItem("", itemID, "in_progress")})
					}
					sendDelta := func(d string) {
						emit(H{"type": "response.output_text.delta", "item_id": itemID, "output_index": outIdx, "content_index": 0, "delta": d})
					}
					steps(func() { _v2 = func() { onDelta = func(d string) error { sendDelta(d); return nil } } }, func() { when(!fnTools, addText, _v2); _v0 = cReq(c); _v1 = thinkingEffort(body) }, func() { text, err = h.service.Text(_v0, model, messages, _v1, search, onDelta, callLog) }, func() { items = lazy(err == nil && fnTools, func() []any { return functionOutput(text) }, nil) }, func() { parallel = len(items) > 0; si = webSearchItem(q, searchID, "completed") }, func() { it = textOutputItem(text, itemID, "completed") })
					wsEnd := []H{{"type": "response.web_search_call.completed", "output_index": 0, "item_id": searchID}, {"type": "response.output_item.done", "output_index": 0, "item": si}}
					txEnd := []H{{"type": "response.output_text.done", "item_id": itemID, "output_index": outIdx, "content_index": 0, "text": text}, {"type": "response.output_item.done", "output_index": outIdx, "item": it}}
					altF(err != nil, F{func() { emit(H{"type": "error", "error": H{"message": err.Error()}}) }, func() { finish(false) }}, F{func() {
						altF(parallel, F{func() {
							for idx, x := range items {
								emit(H{"type": "response.output_item.done", "output_index": idx, "item": x})
							}
						}}, F{func() { when(search, func() { each(wsEnd, emit); items = append(items, si) }) }, func() { when(fnTools, addText); when(fnTools && text != "", func() { sendDelta(text) }) }, func() { each(txEnd, emit); items = append(items, it) }})
					}, func() {
						rc := completedResponse(id, model, created, items, responseUsage(messages, text, model), parallel)
						emit(H{"type": "response.completed", "response": rc})
					}, func() { finish(true) }})
					return
				}
				text, err := h.service.Text(cReq(c), model, messages, thinkingEffort(body), search, nil, callLog)
				var items []any
				parallel := false
				altF(search, F{func() { items = []any{} }, func() { items = append(items, webSearchItem(q, service.NewID("ws_"), "completed")) }, func() { items = append(items, textOutputItem(text, service.NewID("msg_"), "completed")) }}, F{func() { when(err == nil && fnTools, func() { items = functionOutput(text) }) }, func() { parallel = len(items) > 0 }, func() { _v4 = func() { items = []any{textOutputItem(text, id+"_message", "completed")} } }, func() { when(!parallel, _v4) }})
				pay := lazy(err == nil, func() H {
					return completedResponse(id, model, created, items, responseUsage(messages, text, model), parallel)
				}, nil)
				steps(func() { _v15 = func() { writeError(c, 502, err) } }, func() { ifelse(err != nil, _v15, func() { h.writeProtocolJSON(c, cacheKey, pay) }) })
			})
		})
	})
}
func (h *AIHandler) messages(c *ctx) {
	var body, err, model, rawMessages, messages, fnTools, stream, content, stop, _v4, _v5, _v6 = M(nil), error(nil), "", ([]M)(nil), ([]M)(nil), false, false, ([]any)(nil), "", (func())(nil), (func())(nil), ([]service.M)(nil)
	body, err = bindJSONMap(c)
	if err == nil {
		model = strOr(body["model"], "auto")
		if h.service != nil && h.service.IsImageModel(model) {
			logImageJSONRequest(c, body)
			writeError(c, 400, errors.New("image model is not supported on /v1/messages; use /v1/images/generations or /v1/images/edits instead"))
			return
		}
		messages = protocol.AnthropicMessages(body["messages"], body["system"])
		err = decodeMessageImages(c, messages, h.resolver)
	}
	_, _ = _v4, _v5
	ifelse(err != nil, func() { writeError(c, 400, err) }, func() {
		rawMessages = messages
		steps(func() { fnTools = hasFunctionTools(body["tools"]); stream = body["stream"] == true }, func() { _v6 = h.service.PrepareMessages(messages) }, func() { messages = protocol.WithToolPrompt(_v6, body["tools"], body["tool_choice"]) })
		id, callLog := service.NewID("msg_"), h.logs.NewCallLog(identity(c), c.Request.URL.Path, model, "Messages", service.PreviewMessages(messages), time.Now())
		ifelse(h.rejectOnTextReview(c, rawMessages, callLog), func() {}, func() {
			if stream {
				var _v5, _v6 = "", H(nil)
				var text, vis, calls, _v8, _v9, _v10 = "", "", ([]protocol.ToolCall)(nil), context.Context(nil), "", (func(string) error)(nil)
				startSSE(c)
				writeAnthropic(c, "message_start", H{"type": "message_start", "message": H{"id": id, "type": "message", "role": "assistant", "content": []any{}, "model": model, "stop_reason": nil, "usage": H{"input_tokens": service.CountMessageTokens(messages, model), "output_tokens": 0}}})
				emitBlock := func(idx int, b, d H) {
					var _v0, _v1, _v2 = "", H(nil), ""
					steps(func() { _v0 = "content_block_start" }, func() { _v1 = H{"type": "content_block_start", "index": idx, "content_block": b} }, func() { writeAnthropic(c, _v0, _v1); _v2 = "content_block_delta" }, func() { writeAnthropic(c, _v2, H{"type": "content_block_delta", "index": idx, "delta": d}) }, func() { writeAnthropic(c, "content_block_stop", H{"type": "content_block_stop", "index": idx}) })
				}
				finishStream := func(r, out string) {
					writeAnthropic(c, "message_delta", H{"type": "message_delta", "delta": H{"stop_reason": r, "stop_sequence": nil}, "usage": H{"output_tokens": service.CountTextTokens(out, model)}})
					writeAnthropic(c, "message_stop", H{"type": "message_stop"})
				}
				emitErr := func(e error) {
					writeAnthropic(c, "error", H{"type": "error", "error": H{"type": "upstream_error", "message": e.Error()}})
				}
				onD := func(d string) error {
					writeAnthropic(c, "content_block_delta", H{"type": "content_block_delta", "index": 0, "delta": H{"type": "text_delta", "text": d}})
					return nil
				}
				var idx int
				when(!fnTools, func() { _v5 = "content_block_start"; _v6 = H{}; _v6["type"] = "content_block_start" }, func() { _v6["index"] = 0; _v6["content_block"] = H{"type": "text", "text": ""} }, func() { writeAnthropic(c, _v5, _v6) })
				steps(func() { _v8 = cReq(c); _v9 = thinkingEffort(body); _v10 = iff(fnTools, nil, onD) }, func() { text, err = h.service.Text(_v8, model, messages, _v9, false, _v10, callLog) })
				altF(err != nil, F{func() { emitErr(err) }}, F{func() {
					altF(fnTools, F{func() { vis, calls = protocol.VisibleToolText(text), protocol.ParseToolCalls(text) }, func() {
						when(vis != "", func() { emitBlock(idx, H{"type": "text", "text": ""}, H{"type": "text_delta", "text": vis}) }, func() { idx++ })
					}, func() {
						each(calls, func(call protocol.ToolCall) {
							var a, _v0 = ([]byte)(nil), H(nil)
							steps(func() { a, _ = json.Marshal(call.Arguments); _v0 = H{}; _v0["type"] = "tool_use" }, func() { _v0["id"] = service.NewID("toolu_"); _v0["name"] = call.Name; _v0["input"] = H{} }, func() { emitBlock(idx, _v0, H{"type": "input_json_delta", "partial_json": string(a)}); idx++ })
						})
					}, func() { finishStream(iff(len(calls) > 0, "tool_use", "end_turn"), text) }}, F{func() { writeAnthropic(c, "content_block_stop", H{"type": "content_block_stop", "index": 0}) }, func() { finishStream("end_turn", text) }})
				}})
				return
			}
			text, err := h.service.Text(cReq(c), model, messages, thinkingEffort(body), false, nil, callLog)
			stop = "end_turn"
			altF(fnTools && err == nil, F{func() {
				calls, vis := protocol.ParseToolCalls(text), protocol.VisibleToolText(text)
				when(vis != "" || len(calls) == 0, func() { content = append(content, H{"type": "text", "text": vis}) })
				each(calls, func(call protocol.ToolCall) {
					content, stop = append(content, H{"type": "tool_use", "id": service.NewID("toolu_"), "name": call.Name, "input": call.Arguments}), "tool_use"
				})
			}}, F{func() { content = []any{H{"type": "text", "text": text}} }})
			pay := lazy(err == nil, func() H {
				return H{"id": id, "type": "message", "role": "assistant", "content": content, "model": model, "stop_reason": stop, "stop_sequence": nil, "usage": H{"input_tokens": service.CountMessageTokens(messages, model), "output_tokens": service.CountTextTokens(text, model)}}
			}, nil)
			ifelse(err != nil, func() { writeError(c, 502, err) }, func() { c.JSON(200, pay) })
		})
	})
}
func (h *AIHandler) images(c *ctx) {
	callLog := h.logs.NewCallLog(identity(c), c.Request.URL.Path, "", iff(strings.HasSuffix(c.Request.URL.Path, "/edits"), "图生图", "文生图"), "", time.Now())
	req, err := parseImageRequestWithResolver(c, h.resolver)
	ifelse(err != nil, func() { failLog(c, callLog, 400, err) }, func() {
		results, ierr := h.service.Images(cReq(c), req, callLog)
		ifelse(ierr != nil, func() { writeImageError(c, ierr) }, func() {
			data := mapList(results, func(r service.ImageResult) H {
				it := H{"revised_prompt": r.RevisedPrompt}
				ifelse(req.ResponseFormat == "url", func() { it["url"] = r.URL }, func() { it["b64_json"] = r.B64; setIf(it, "url", any(r.URL), r.Fallback && r.URL != "") })
				return it
			})
			resp := H{"created": time.Now().Unix(), "data": data, "usage": service.ImageUsage(req, results)}
			ifelse(!req.Stream, func() { c.JSON(200, resp) }, func() { resp["object"], resp["model"] = "image.generation.result", req.Model; sseDone(c, resp) })
		})
	})
}
func (s imgSet) addRefs(c *ctx, resolver *localImageResolver, refs []imageReference) (err error) {
	var img decodedImage
	each(refs, func(ref imageReference) {
		run(&err, func() { img, err = decodeImageForContext(c, ref, resolver) }, func() { *s.data, *s.names = append(*s.data, img.Data), append(*s.names, img.Name) }, func() { *s.mimes = append(*s.mimes, img.MIME) })
	})
	return err
}
func (s imgSet) readMultipart(c *ctx, resolver *localImageResolver, form *multipart.Form, keys []string) (err error) {
	each(keys, func(key string) {
		each(form.File[key], func(hdr *multipart.FileHeader) {
			var f, d = multipart.File(nil), ([]byte)(nil)
			run(&err, func() { f, err = hdr.Open() }, func() { d = make([]byte, hdr.Size); _, err = io.ReadFull(f, d); _ = f.Close() }, func() { err = iff(len(d) == 0, errors.New("image file is empty"), nil) }, func() { *s.data, *s.names = append(*s.data, d), append(*s.names, hdr.Filename) }, func() { *s.mimes = append(*s.mimes, cmp.Or(hdr.Header.Get("Content-Type"), http.DetectContentType(d))) })
		})
		each(form.Value[key], func(val string) { run(&err, func() { err = s.addRefs(c, resolver, imageReferences(val)) }) })
	})
	return err
}
func parseImageRequest(c *ctx) (service.ImageRequest, error) {
	return parseImageRequestWithResolver(c, nil)
}
func parseImageRequestWithResolver(c *ctx, resolver *localImageResolver) (res service.ImageRequest, err error) {
	var imgs, masks = imgSet{}, imgSet{}
	steps(func() { res = service.ImageRequest{}; res.Count = 1; res.Quality = "auto" }, func() { res.ResponseFormat = "b64_json"; res.BaseURL = requestBaseURL(c) }, func() { imgs = imgSet{&res.Images, &res.ImageNames, &res.ImageMIMEs} }, func() { masks = imgSet{&res.Masks, &res.MaskNames, &res.MaskMIMEs} })
	if strings.HasPrefix(c.GetHeader("Content-Type"), "multipart/form-data") {
		var mf, imgKeys = (*multipart.Form)(nil), ([]string)(nil)
		err = c.Request.ParseMultipartForm(0)
		if err != nil {
			return res, err
		}
		defer c.Request.MultipartForm.RemoveAll()
		when(strings.HasPrefix(c.Request.URL.Path, "/v1/"), func() {
			params, files := make(M, len(c.Request.MultipartForm.Value)), []M{}
			for name, vals := range c.Request.MultipartForm.Value {
				var raw any = vals
				if len(vals) == 1 {
					raw = vals[0]
				}
				params[name] = summarizeImageParameter(raw, name)
			}
			each(slices.Sorted(maps.Keys(c.Request.MultipartForm.File)), func(field string) {
				each(c.Request.MultipartForm.File[field], func(hdr *multipart.FileHeader) {
					files = append(files, M{"field": field, "filename": hdr.Filename, "content_type": hdr.Header.Get("Content-Type"), "size": hdr.Size})
				})
			})
			logImageRequest(c.Request, params, files)
		})
		steps(func() { res.Prompt = c.PostForm("prompt"); res.Model = c.DefaultPostForm("model", res.Model) }, func() { res.Size = c.PostForm("size"); res.Quality = c.DefaultPostForm("quality", res.Quality) }, func() { res.ResponseFormat = c.DefaultPostForm("response_format", res.ResponseFormat) })
		parseID := func(k string, dst **int64) error {
			v := c.PostForm(k)
			return lazy(v != "", func() error { id, e := strconv.ParseInt(v, 10, 64); *dst = &id; return e }, nil)
		}
		steps(func() { mf = c.Request.MultipartForm }, func() { imgKeys = []string{"image", "image[]", "images", "images[]", "image_url", "image_url[]"} })
		run(&err, func() {
			n, e := strconv.Atoi(c.DefaultPostForm("n", "1"))
			res.Count, err = n, iff(e != nil, errors.New("n must be an integer"), nil)
		}, func() {
			b, e := strconv.ParseBool(c.DefaultPostForm("stream", "false"))
			res.Stream, err = b, iff(e != nil, errors.New("stream must be a boolean"), nil)
		}, func() { err = cmp.Or(parseID("history_id", &res.HistoryID), parseID("turn_id", &res.TurnID)) }, func() { err = imgs.readMultipart(c, resolver, mf, imgKeys) }, func() { err = masks.readMultipart(c, resolver, mf, []string{"mask", "mask[]"}) })
	} else {
		var body, _v0, _v1, _v2 = M(nil), false, error(nil), error(nil)
		run(&err, func() { body, err = bindJSONMap(c) }, func() { _v0 = strings.HasPrefix(c.Request.URL.Path, "/v1/") }, func() { when(_v0, func() { logImageJSONRequest(c, body) }) }, func() { res.Prompt, res.Size = strOr(body["prompt"], ""), strOr(body["size"], "") }, func() { res.HistoryID, res.TurnID = floatI64Ptr(body["history_id"]), floatI64Ptr(body["turn_id"]) }, func() { res.Stream, _ = body["stream"].(bool) }, func() { res.Model = strOr(body["model"], res.Model) }, func() { res.Quality = strOr(body["quality"], res.Quality) }, func() { res.ResponseFormat = strOr(body["response_format"], res.ResponseFormat) }, func() {
			n, ok := parseIntCount(body["n"])
			res.Count, err = n, iff(!ok, errors.New("n must be an integer"), nil)
		}, func() { _v1 = imgs.addRefs(c, resolver, imageReferences(body["images"])) }, func() { err = cmp.Or(_v1, imgs.addRefs(c, resolver, imageReferences(body["image"]))) }, func() { _v2 = imgs.addRefs(c, resolver, imageReferences(body["image_url"])) }, func() { err = cmp.Or(_v2, masks.addRefs(c, resolver, imageReferences(body["mask"]))) })
	}
	return res, cmp.Or(err, iff(res.Prompt == "", errors.New("prompt is required"), nil), iff(res.Count < 1 || res.Count > 4, errors.New("n must be between 1 and 4"), nil), iff(strings.HasSuffix(c.Request.URL.Path, "/edits") && len(res.Images) == 0, errors.New("image file or image_url is required"), nil))
}
func thinkingEffort(body M) string {
	r, _ := body["reasoning"].(M)
	return cmp.Or(strOr(body["thinking_effort"], ""), strOr(body["reasoning_effort"], ""), strOr(r["effort"], ""))
}
func responseCreated(id, m string, cr int64) H {
	return H{"type": "response.created", "response": H{"id": id, "object": "response", "created_at": cr, "status": "in_progress", "error": nil, "incomplete_details": nil, "model": m, "output": []any{}, "parallel_tool_calls": false}}
}
func completedResponse(id, m string, cr int64, out, u any, p bool) H {
	return H{"id": id, "object": "response", "created_at": cr, "status": "completed", "error": nil, "incomplete_details": nil, "model": m, "output": out, "parallel_tool_calls": p, "usage": u}
}
func textOutputItem(t, id, st string) H {
	return H{"id": id, "type": "message", "status": st, "role": "assistant", "content": []any{H{"type": "output_text", "text": t, "annotations": []any{}}}}
}
func webSearchItem(q, id, st string) H {
	return H{"id": id, "type": "web_search_call", "status": st, "action": H{"type": "search", "query": q, "queries": []string{q}}}
}
func responseUsage(m []M, t, mod string) M {
	return service.TokenUsage(service.CountMessageTextTokens(m, mod), service.CountMessageImageTokens(m), service.CountTextTokens(t, mod), 0)
}
func functionOutput(text string) []any {
	return config.MapTo(protocol.ParseToolCalls(text), func(call protocol.ToolCall) any {
		args, _ := json.Marshal(call.Arguments)
		return H{"type": "function_call", "id": service.NewID("fc_"), "call_id": service.NewID("call_"), "name": call.Name, "arguments": string(args), "status": "completed"}
	})
}
func (h *AIHandler) replayProtocol(c *ctx, cl *service.CallLog, name, summary, model string, body M, msgs []M, stream, search bool) (string, bool) {
	if search || !h.service.ProtocolCacheEnabled(stream) {
		return "", false
	}
	key := h.service.ProtocolCacheKey(name, body, msgs, stream)
	data, hit := h.service.CachedProtocol(key)
	when(hit, func() {
		ifelse(stream, func() { setSSEHeaders(c); _, _ = c.Writer.WriteString(data); c.Writer.Flush() }, func() { c.Data(200, "application/json; charset=utf-8", []byte(data)) })
	}, func() {
		ifelse(cl != nil, func() { cl.Save("命中缓存", "success", nil) }, func() {
			h.logs.RecordCacheHit(identity(c), c.Request.URL.Path, model, summary, service.PreviewMessages(msgs))
		})
	})
	return key, hit
}
func (h *AIHandler) writeProtocolJSON(c *ctx, key string, response H) {
	var _v0, _v1 = F(nil), F(nil)
	var data, err = ([]byte)(nil), error(nil)
	altF(key == "", F{func() { c.JSON(200, response) }}, F{func() { data, err = json.Marshal(response) }, func() { _v0 = F{func() { writeError(c, 500, err) }}; _v1 = F{} }, func() { _v1 = append(_v1, func() { h.service.StoreProtocol(key, false, string(data)) }) }, func() { _v1 = append(_v1, func() { c.Data(200, "application/json; charset=utf-8", data) }) }, func() { altF(err != nil, _v0, _v1) }})
}
func (h *AIHandler) streamProtocol(c *ctx, key string) (func(H), func(bool)) {
	var frames = strings.Builder{}
	steps(func() { startSSE(c); when(key != "", func() { frames.WriteString(": stream-open\n\n") }) })
	return func(event H) {
			f := writeSSE(c, event)
			ifelse(f == "", func() { key = "" }, func() { when(key != "", func() { frames.WriteString(f) }) })
		}, func(ok bool) {
			const done = "data: [DONE]\n\n"
			when(ok && key != "", func() { frames.WriteString(done) }, func() { h.service.StoreProtocol(key, true, frames.String()) })
			steps(func() { _, _ = c.Writer.WriteString(done); c.Writer.Flush() })
		}
}
func setSSEHeaders(c *ctx) {
	each([][2]string{{"Content-Type", "text/event-stream"}, {"Cache-Control", "no-cache"}, {"X-Accel-Buffering", "no"}}, func(h [2]string) { c.Header(h[0], h[1]) })
	c.Status(200)
}
func startSSE(c *ctx) {
	steps(func() { setSSEHeaders(c); _, _ = c.Writer.WriteString(": stream-open\n\n"); c.Writer.Flush() })
}
func sseDone(c *ctx, evs ...any) {
	steps(func() { startSSE(c); each(evs, func(v any) { writeSSE(c, v) }) }, func() { _, _ = c.Writer.WriteString("data: [DONE]\n\n"); c.Writer.Flush() })
}
func writeAnthropic(c *ctx, ev string, v any) {
	d, _ := json.Marshal(v)
	steps(func() { _, _ = c.Writer.WriteString("event: " + ev + "\ndata: " + string(d) + "\n\n") }, func() { c.Writer.Flush() })
}
func writeSSE(c *ctx, value any) string {
	var data, err, f, e = ([]byte)(nil), error(nil), "", error(nil)
	data, err = json.Marshal(value)
	when(err == nil, func() { f = "data: " + string(data) + "\n\n"; _, e = c.Writer.WriteString(f); c.Writer.Flush() })
	return iff(err == nil && e == nil, f, "")
}
func imageReferences(value any) []imageReference {
	switch item := value.(type) {
	case string:
		var parsed any
		return lazy((strings.HasPrefix(item, "[") || strings.HasPrefix(item, "{")) && json.Unmarshal([]byte(item), &parsed) == nil, func() []imageReference { return imageReferences(parsed) }, []imageReference{{Value: item}})
	case M:
		name := cmp.Or(strOr(item["filename"], ""), strOr(item["file_name"], ""))
		mt := cmp.Or(strOr(item["mime_type"], ""), strOr(item["mimeType"], ""))
		if nested, ok := item["image_url"].(M); ok {
			res := imageReferences(nested["url"])
			config.EachI(res, func(i int, _ imageReference) { res[i].Name, res[i].MIME = name, mt })
			return res
		}
		for _, k := range []string{"image_url", "url", "b64_json", "base64"} {
			v, ok := item[k].(string)
			if ok {
				return []imageReference{{v, name, mt}}
			}
		}
	case []any:
		var res []imageReference
		each(item, func(raw any) { res = append(res, imageReferences(raw)...) })
		return res
	}
	return nil
}
func isPublicIP(ip netip.Addr) bool {
	if !ip.IsValid() {
		return false
	}
	if ip = ip.Unmap(); ip.Is4() {
		return isPublicIPv4(ip.As4())
	}
	b := ip.As16()
	return b[0]&0xe0 == 0x20 && !(b[0] == 0x20 && b[1] == 0x01 && (b[2]&0xfe == 0x00 || (b[2] == 0x0d && b[3] == 0xb8))) && (!(b[0] == 0x20 && b[1] == 0x02) || isPublicIPv4([4]byte{b[2], b[3], b[4], b[5]}))
}
func isPublicIPv4(a [4]byte) bool {
	return !(a[0] == 0 || a[0] == 10 || (a[0] == 100 && a[1]&0xc0 == 64) || a[0] == 127 || (a[0] == 169 && a[1] == 254) || (a[0] == 172 && a[1]&0xf0 == 16) || (a[0] == 192 && a[1] == 0 && (a[2] == 0 || a[2] == 2)) || (a[0] == 192 && a[1] == 88 && a[2] == 99) || (a[0] == 192 && a[1] == 168) || (a[0] == 198 && a[1]&0xfe == 18) || (a[0] == 198 && a[1] == 51 && a[2] == 100) || (a[0] == 203 && a[1] == 0 && a[2] == 113) || a[0] >= 224)
}
func finishDecodedImage(data []byte, name, mt, emptyMsg string) (decodedImage, error) {
	return decodedImage{data, name, mt}, cmp.Or(iff(len(data) > maxImageBytes, errors.New("image URL exceeds 50MB limit"), nil), iff(len(data) == 0, errors.New(emptyMsg), nil))
}
func imageExtension(mt string) string {
	exts, _ := mime.ExtensionsByType(mt)
	return lazy(len(exts) > 0, func() string { return exts[0] }, ".png")
}
func decodeB64Payload(s, badMsg string) (data []byte, err error) {
	err = iff(base64.StdEncoding.DecodedLen(len(s)) > maxImageBytes+4, errors.New("image URL exceeds 50MB limit"), nil)
	run(&err, func() {
		d, e := base64.StdEncoding.DecodeString(s)
		data, err = d, iff(e != nil, errors.New(badMsg), nil)
	})
	return data, err
}
func decodeImage(rc Ctx, ref imageReference) (out decodedImage, err error) {
	var v, _v6, _v7 = "", "", ""
	v = ref.Value
	if strings.HasPrefix(v, "http://") || strings.HasPrefix(v, "https://") {
		var _v2, _v3, _v4, _v5 = false, (func())(nil), false, false
		var req, resp, data, name, mt, parsed = (*http.Request)(nil), (*http.Response)(nil), ([]byte)(nil), "", "", (*url.URL)(nil)
		run(&err, func() { req, err = http.NewRequestWithContext(rc, "GET", v, nil) }, func() { req.Header.Set("Accept", "image/*,*/*;q=0.8") }, func() { req.Header.Set("User-Agent", "chatgpt2api image fetcher") }, func() { resp, err = imageFetchClient.Do(req) }, func() {
			defer resp.Body.Close()
			err = iff(resp.StatusCode < 200 || resp.StatusCode >= 300, errors.New("image_url fetch failed"), nil)
			when(err == nil, func() { data, err = io.ReadAll(io.LimitReader(resp.Body, maxImageBytes+1)) })
		}, func() { mt, _, _ = strings.Cut(resp.Header.Get("Content-Type"), ";"); parsed, _ = url.Parse(v) }, func() { _v2 = mt == "" || mt == "application/octet-stream" || mt == "binary/octet-stream" }, func() { _v3 = func() { mt = cmp.Or(mime.TypeByExtension(path.Ext(parsed.Path)), "image/png") } }, func() { when(_v2, _v3) }, func() { name = cmp.Or(ref.Name, path.Base(parsed.Path)) }, func() { _v4 = name == "." || name == "/" || name == "" }, func() { when(_v4, func() { name = "image_url" + imageExtension(mt) }) }, func() { _v5 = !strings.HasPrefix(mt, "image/") }, func() { err = iff(_v5, errors.New("image_url must point to an image"), nil) }, func() { out, err = finishDecodedImage(data, name, mt, "image_url returned empty content") })
		return out, err
	}
	if strings.HasPrefix(v, "data:") {
		var _v9 = ""
		var hdr, payload, ok, mt, isB64, data, _v0, _v1 = "", "", false, "", false, ([]byte)(nil), false, error(nil)
		steps(func() { hdr, payload, ok = strings.Cut(v, ",") }, func() { mt = cmp.Or(strings.TrimPrefix(strings.Split(hdr, ";")[0], "data:"), "image/png") }, func() { isB64 = strings.Contains(hdr, ";base64"); _v0 = !ok || !strings.HasPrefix(mt, "image/") }, func() { _v1 = errors.New(iff(!ok, "invalid data image URL", "image_url must point to an image")) }, func() { err = iff(_v0, _v1, nil) })
		run(&err, func() {
			altF(isB64, F{func() { data, err = decodeB64Payload(payload, "invalid data image URL") }}, F{func() {
				s, e := url.PathUnescape(payload)
				data, err = []byte(s), iff(len(payload) > maxImageBytes*3, errors.New("image URL exceeds 50MB limit"), iff(e != nil, errors.New("invalid data image URL"), nil))
			}})
		}, func() { _v9 = cmp.Or(ref.Name, "image_url"+imageExtension(mt)) }, func() { out, err = finishDecodedImage(data, _v9, mt, "image URL is empty") })
		return out, err
	}
	data, err := decodeB64Payload(v, "invalid base64 image data")
	run(&err, func() { _v6 = cmp.Or(ref.Name, "image.png"); _v7 = cmp.Or(ref.MIME, "image/png") }, func() { out, err = finishDecodedImage(data, _v6, _v7, "image file is empty") })
	return out, err
}
func hasFunctionTools(value any) bool {
	items, _ := value.([]any)
	return slices.ContainsFunc(items, func(raw any) bool { it, _ := raw.(M); return it["type"] == "function" || it["name"] != nil })
}
func openAIToolCalls(calls []protocol.ToolCall) []H {
	res := make([]H, 0, len(calls))
	for i, c := range calls {
		args, _ := json.Marshal(c.Arguments)
		res = append(res, H{"index": i, "id": service.NewID("call_"), "type": "function", "function": H{"name": c.Name, "arguments": string(args)}})
	}
	return res
}
func decodeMessageImages(c *ctx, messages []M, resolver *localImageResolver) (err error) {
	for _, msg := range messages {
		parts, ok := msg["content"].([]any)
		for i := 0; ok && err == nil && i < len(parts); i++ {
			var part, kind, src, mt, nested, okN, anth, okA, val, okS = M(nil), "", any(nil), "", M(nil), false, M(nil), false, "", false
			steps(func() { part, _ = parts[i].(M); kind = strOr(part["type"], "") })
			if kind != "image" && kind != "image_url" && kind != "input_image" {
				continue
			}
			steps(func() { src, mt = part["image_url"], strOr(part["mime"], ""); nested, okN = src.(M) }, func() { when(okN, func() { src = nested["url"] }); when(src == nil, func() { src = part["url"] }) }, func() { anth, okA = part["source"].(M) }, func() { when(okA, func() { src, mt = anth["data"], cmp.Or(mt, strOr(anth["media_type"], "")) }) }, func() { val, okS = src.(string) })
			if okS {
				img, e := decodeImageForContext(c, imageReference{val, strOr(part["name"], ""), mt}, resolver)
				err = e
				when(e == nil, func() { parts[i] = M{"type": "image", "data": img.Data, "name": img.Name, "mime": img.MIME} })
			}
		}
		when(ok && err == nil, func() { msg["content"] = parts })
	}
	return err
}
func imageRequestFromMessages(messages []M, model string, body M, baseURL string) service.ImageRequest {
	var prompt, imgs, names, mimes, v, okN, count, size, qual, found, tools = strings.Builder{}, ([][]byte)(nil), ([]string)(nil), ([]string)(nil), float64(0), false, 0, "", "", false, ([]any)(nil)
	for _, msg := range messages {
		switch content := iff[any](msg["role"] == "system", nil, msg["content"]).(type) {
		case string:
			prompt.WriteString(content)
		case []any:
			each(content, func(raw any) {
				var p, d, ok = M(nil), ([]byte)(nil), false
				steps(func() { p, _ = raw.(M); prompt.WriteString(strOr(p["text"], "")); d, ok = p["data"].([]byte) })
				when(ok, func() { imgs, names = append(imgs, d), append(names, strOr(p["name"], "image.png")) }, func() { mimes = append(mimes, strOr(p["mime"], "image/png")) })
			})
		}
	}
	steps(func() { v, okN = body["n"].(float64); count = iff(okN, int(v), 1); size = strOr(body["size"], "") }, func() { qual = strOr(body["quality"], ""); found = false; tools, _ = body["tools"].([]any) })
	each(tools, func(raw any) {
		t, _ := raw.(M)
		when(!found && t["type"] == "image_generation", func() { size = cmp.Or(size, strOr(t["size"], "")); qual = cmp.Or(qual, strOr(t["quality"], "")) }, func() { found = true })
	})
	return service.ImageRequest{Prompt: prompt.String(), Model: model, Count: count, Size: size, Quality: cmp.Or(qual, "auto"), ResponseFormat: "url", BaseURL: baseURL, Images: imgs, ImageNames: names, ImageMIMEs: mimes}
}
func hasResponseImageGenerationTool(body M) bool {
	items, _ := body["tools"].([]any)
	choice, _ := body["tool_choice"].(M)
	return strings.TrimSpace(strOr(choice["type"], "")) == "image_generation" || slices.ContainsFunc(items, func(raw any) bool {
		it, _ := raw.(M)
		return strings.TrimSpace(strOr(it["type"], "")) == "image_generation"
	})
}
func (h *AIHandler) rejectOnTextReview(c *ctx, messages []M, callLog *service.CallLog) bool {
	if h.service == nil {
		return false
	}
	err := h.service.ReviewTextMessages(cReq(c), messages, callLog)
	if err == nil {
		return false
	}
	status := 400
	var revErr *service.ReviewError
	if errors.As(err, &revErr) && revErr != nil && revErr.Status != 0 {
		status = revErr.Status
	}
	failLog(c, callLog, status, err)
	return true
}
func writeImageError(c *ctx, err error) {
	status, etype, code, param, retryAfter := 502, "server_error", "upstream_error", any(nil), 0
	var imgErr *service.ImageError
	if errors.As(err, &imgErr) {
		status, etype = cmp.Or(imgErr.Status, status), cmp.Or(imgErr.Type, etype)
		code, param, retryAfter = cmp.Or(imgErr.Code, code), imgErr.Param, imgErr.RetryAfter
	}
	if retryAfter > 0 {
		c.Header("Retry-After", strconv.Itoa(retryAfter))
	}
	msg, low := err.Error(), strings.ToLower(err.Error())
	hasLeak := slices.ContainsFunc([]string{"backend-api/", "status=", "body=", "chatgpt.com", "upstreamhttperror"}, func(s string) bool { return strings.Contains(low, s) })
	if code == "upstream_prepare_rejected" {
		msg = "The upstream rejected the conversation preparation request. Try again with fewer reference images, or retry later."
	} else if hasLeak {
		if code == "insufficient_quota" {
			msg = "no available image quota"
		} else if code == "rate_limit_exceeded" {
			msg = "The upstream image service is rate limited. Please retry later."
		} else {
			msg = "The image generation request failed. Please try again later."
		}
	}
	c.JSON(status, H{"error": H{"message": msg, "type": etype, "param": param, "code": code}})
}
func privateImageField(name string) bool {
	k := imageFieldNormalizer.Replace(strings.ToLower(strings.TrimSpace(name)))
	return k == "key" || k == "auth" || k == "sig" || slices.ContainsFunc([]string{"authorization", "cookie", "token", "apikey", "password", "secret", "signature"}, func(s string) bool { return strings.Contains(k, s) })
}
func summarizeImageParameter(value any, field string) any {
	return config.Lazy1(privateImageField(field), func() any { return redacted }, func() any {
		switch v := value.(type) {
		case M:
			res := make(M, len(v))
			config.EachM(v, func(k string, it any) { res[k] = summarizeImageParameter(it, k) })
			return res
		case []any:
			return config.MapTo(v, func(it any) any { return summarizeImageParameter(it, field) })
		case []string:
			return config.MapTo(v, func(it string) any { return summarizeImageParameter(it, field) })
		case string:
			s := strings.TrimSpace(v)
			p := strings.ToLower(s[:min(len(s), 11)])
			if strings.HasPrefix(p, "data:image/") {
				hdr, _, _ := strings.Cut(s[:min(len(s), 64)], ",")
				mt, _, _ := strings.Cut(hdr, ";")
				return M{"type": "data_url", "media_type": mt, "length": len(s)}
			}
			if strings.HasPrefix(p, "http://") || strings.HasPrefix(p, "https://") {
				u, err := url.Parse(s)
				return lazy(err == nil, func() any { u.User, u.RawQuery, u.Fragment, u.ForceQuery = nil, "", "", false; return u.String() }, redacted)
			}
			return iff[any](imageParameterFields[strings.ToLower(field)], M{"type": "inline_image_data", "length": len(s)}, iff[any](len(s) > 4096, M{"type": "text", "length": len(s)}, v))
		}
		return value
	})
}
func logImageRequest(r *http.Request, params any, files []M) {
	var host, port, h, ps, herr, hdrs, payload, buf, enc, line, out, _v0 = "", any(nil), "", "", error(nil), M(nil), M(nil), bytes.Buffer{}, (*json.Encoder)(nil), "", io.Writer(nil), (func())(nil)
	ifelse(r == nil, func() {}, func() {
		steps(func() { host, port = r.RemoteAddr, any(nil); h, ps, herr = net.SplitHostPort(r.RemoteAddr) }, func() { _v0 = func() { host = h; p, e := strconv.Atoi(ps); when(e == nil, func() { port = p }) } }, func() { when(herr == nil, _v0) })
		q, unesc := [][]string{}, func(s string) string { u, err := url.QueryUnescape(s); return iff(err == nil, u, s) }
		for part := range strings.SplitSeq(r.URL.RawQuery, "&") {
			when(part != "", func() {
				var rk, rv, k = "", "", ""
				steps(func() { rk, rv, _ = strings.Cut(part, "="); k = unesc(rk) }, func() { q = append(q, []string{k, iff(privateImageField(k), redacted, unesc(rv))}) })
			})
		}
		hdrs = make(M, len(r.Header))
		for name, vals := range r.Header {
			switch http.CanonicalHeaderKey(name) {
			case "Accept", "Accept-Encoding", "Content-Type", "Content-Length", "User-Agent":
				when(len(vals) > 0, func() { hdrs[name] = iff[any](len(vals) == 1, vals[0], slices.Clone(vals)) })
			default:
				setIf(hdrs, name, any(redacted), privateImageField(name))
			}
		}
		steps(func() { payload = M{}; payload["event"] = "image_generation_incoming_request" }, func() { payload["method"] = r.Method; payload["path"] = r.URL.Path; payload["client_host"] = host }, func() { payload["client_port"] = port; payload["query_params"] = q; payload["headers"] = hdrs }, func() { payload["parameters"] = params; setIf(payload, "files", any(files), len(files) > 0) }, func() { enc = json.NewEncoder(&buf); enc.SetEscapeHTML(false) })
		when(enc.Encode(payload) == nil, func() { line = strings.TrimRight(buf.String(), "\r\n") }, func() { handlerLogMu.Lock(); out = handlerLogOutput; handlerLogMu.Unlock() }, func() { ifelse(out != nil, func() { _, _ = fmt.Fprintln(out, line) }, func() { log.Println(line) }) })
	})
}
func logImageJSONRequest(c *ctx, body M) {
	when(c != nil, func() {
		logImageRequest(c.Request, lazy(body != nil, func() any { return summarizeImageParameter(body, "") }, any(M{})), nil)
	})
}
