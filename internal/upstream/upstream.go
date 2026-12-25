package upstream

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/basketikun/chatgpt2api/internal/config"
	http "github.com/bogdanfinn/fhttp"
	tls_client "github.com/bogdanfinn/tls-client"
	"github.com/google/uuid"
	_ "golang.org/x/image/bmp"
	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/webp"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"maps"
	"mime/multipart"
	"net"
	"net/textproto"
	"net/url"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"
)

const chatGPTBaseURL, upstreamUserAgent, defaultDataBuild, defaultBuildNumber, upstreamRetryBudgetSeconds, upstreamRetryMaxDelaySeconds, upstreamRetryBaseDelay, prepareMaxUploadIDs, speechRetryBudget, CodexBaseURL, CodexClientVersion, codexUserAgent = "https://chatgpt.com", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36", "5750d92c02e7d1b6aa2ea1ffdb1c1fb376272952", "", 15.0, 10.0, 700 * time.Millisecond, 2, 90 * time.Second, "https://chatgpt.com/backend-api/codex/responses", "0.171.0", "codex_cli_rs/0.171.0 (Windows 11; x86_64)"

var (
	ErrTokenInvalidated, scriptSources, sseBufPool = errors.New("token invalidated"), []string{"https://chatgpt.com/backend-api/sentinel/sdk.js"}, sync.Pool{New: func() any { b := make([]byte, 64*1024); return &b }}
	fastAppendPrefix, fastBarePrefix               = []byte(`{"p":"/message/content/parts/0","o":"append","v":"`), []byte(`{"v":"`)
	cleanFilenameReplacer, bootstrapCache          = strings.NewReplacer(`"`, "", "\r", "", "\n", ""), map[string]bootstrapState{}
	bootstrapMu                                    sync.RWMutex
	speechVoices                                   = map[string]bool{"juniper": true, "maple": true, "cove": true, "breeze": true, "orbit": true, "glimmer": true, "ember": true, "fathom": true, "vale": true, "alloy": true, "ash": true, "coral": true, "echo": true, "fable": true, "onyx": true, "nova": true, "sage": true, "shimmer": true}
	contentPolicyKeywords                          = []string{"防护限制", "内容政策", "内容策略", "安全策略", "安全限制", "使用政策", "政策限制", "审核限制", "安全准则", "社区准则", "安全护栏", "安全系统", "违规内容", "违反了我们的", "违反我们的", "违反了有关", "违反有关", "违反了关于", "可能违反了关于", "不符合我们的政策", "不符合我们的安全", "不符合我们的使用", "抱歉，我不能", "抱歉，我无法协助", "非常抱歉，我不能", "很抱歉，我不能", "无法协助", "不能协助", "content policy", "content_policy", "safety policy", "safety_policy", "usage policy", "usage policies", "policy violation", "content_filter", "content filter", "moderation_blocked", "moderation blocked", "guardrail", "safety system", "violates our", "violate our", "against our policies", "did not follow our", "i can't assist", "i cannot assist", "i can't help with that", "i cannot help with that", "not able to help with that", "i'm sorry, but i can't", "sorry, i can't", "sorry, i cannot"}
	imageFailureKeywords                           = []string{"生成失败", "生成出错", "生成图片失败", "生成图片时出", "出了点问题", "出现错误", "发生错误", "暂时无法生成", "无法生成图片", "error:", "error generating", "error creating", "failed to generate", "failed to create", "generation failed", "image generation error", "something went wrong", "unable to generate", "unable to create", "internal error", "backend unavailable", "timed out"}
	transientFragments                             = []string{": eof", "unexpected eof", "connection reset", "connection refused", "connection aborted", "broken pipe", "i/o timeout", "tls handshake", "stream error", "no such host", "network is unreachable", "server closed idle connection", "http2: "}
	staticBrowserHeaders                           = MS{"User-Agent": upstreamUserAgent, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8,en-US;q=0.7", "Cache-Control": "no-cache", "Pragma": "no-cache", "Priority": "u=1, i", "Sec-Ch-Ua": `"Not-A.Brand";v="99", "Google Chrome";v="157", "Chromium";v="157"`, "Sec-Ch-Ua-Arch": `"x86"`, "Sec-Ch-Ua-Bitness": `"64"`, "Sec-Ch-Ua-Full-Version": `"157.0.8103.51"`, "Sec-Ch-Ua-Full-Version-List": `"Not-A.Brand";v="99.0.0.0", "Google Chrome";v="157.0.8103.51", "Chromium";v="157.0.8103.51"`, "Sec-Ch-Ua-Mobile": "?0", "Sec-Ch-Ua-Model": `""`, "Sec-Ch-Ua-Platform": `"Windows"`, "Sec-Ch-Ua-Platform-Version": `"19.0.0"`, "OAI-Language": "zh-CN", "Originator": "Codex Browser", "X-OpenAI-Web-Frontend": "codex_webview", "X-OpenAI-Codex-Window-Type": "browser", "X-OpenAI-Rate-Limit-Join-Workspace": "1", "X-OpenAI-Rejoin-Pro-CTA": "1", "X-OAI-MCP-Form-Version": "2", "Sec-Fetch-Dest": "empty", "Sec-Fetch-Mode": "cors", "Sec-Fetch-Site": "same-origin"}
)

type (
	M              = map[string]any
	MS             = map[string]string
	F              = config.F
	Ctx            = context.Context
	Cfg            = config.Config
	strCB          = func(string) error
	bootstrapState struct {
		at             time.Time
		build, version string
	}
	ClientProvider interface {
		TLSClient(accountProxy string, resource bool, timeoutSeconds ...int) (tls_client.HttpClient, error)
		UpstreamClearance(ctx context.Context, targetURL string) (string, MS)
	}
	OpenAIBackendOptions struct {
		DefaultUpstreamModelName, DefaultThinkingEffort                         string
		ImagePollTimeoutSeconds, ImagePollIntervalSeconds, ImagePollInitialWait float64
	}
	OpenAIBackendAPI struct {
		baseURL, accessToken, accountID, sentinel, proof, turnstile, accountProxy, deviceID, sessionID, build, version string
		proxy                                                                                                          ClientProvider
		options                                                                                                        OpenAIBackendOptions
	}
	CodexAPI struct {
		token, accountID, baseurl, accountProxy string
		proxy                                   ClientProvider
	}
	ImageStreamResult struct {
		ConversationID, Text string
		ImageIDs             []string
		ToolInvoked          bool
	}
	conversationSSEResult struct {
		ConversationID, MessageID, Text string
		ImageIDs                        []string
		ToolInvoked                     bool
	}
	ImageGenerationError struct {
		Message         string
		PolicyViolation bool
		cause           error
	}
	UpstreamHTTPError struct {
		Context, Body, RetryAfter string
		StatusCode                int
	}
	CodexStreamError struct {
		Code, Message   string
		ResetsAt        int64
		ResetsInSeconds int
	}
	dynamicImageSchedulingKey struct{}
)

func iff[T any](ok bool, a, b T) T                            { return config.Iff(ok, a, b) }
func lazy[T any](ok bool, f func() T, b T) T                  { return config.Lazy(ok, f, b) }
func when(ok bool, fns ...func())                             { config.Do(ok, fns...) }
func ifelse(ok bool, a, b func())                             { config.Alt(ok, a, b) }
func altF(ok bool, a, b F)                                    { config.AltF(ok, a, b) }
func run(err *error, fns ...func())                           { config.Run(err, fns...) }
func each[T any](in []T, fn func(T))                          { config.Each(in, fn) }
func setIf[K comparable, V any](m map[K]V, k K, v V, ok bool) { config.SetIf(m, k, v, ok) }
func ptrStr(p *string) string                                 { return lazy(p != nil, func() string { return *p }, "") }
func errIf(ok bool, msg string) error                         { return iff(ok, errors.New(msg), nil) }
func IsContentPolicyMessage(t string) bool                    { return matchKeywords(t, contentPolicyKeywords) }
func isImageFailureMessage(t string) bool                     { return matchKeywords(t, imageFailureKeywords) }
func containsString(v []string, t string) bool                { return slices.Contains(v, t) }
func mapVal(v any) M                                          { m, _ := v.(M); return m }
func inspectImageConversation(d M) ([]string, bool, error) {
	return inspectImageConversationState(d, false)
}
func emitStr(fn strCB, s string) error {
	return lazy(s != "" && fn != nil, func() error { return fn(s) }, nil)
}
func firstCB(cbs []strCB) strCB { return lazy(len(cbs) > 0, func() strCB { return cbs[0] }, nil) }
func closeResp(r *http.Response, e error) error {
	when(e == nil && r != nil, func() { _ = r.Body.Close() })
	return e
}
func messageRole(m M) string {
	return strings.ToLower(strings.TrimSpace(firstMapStr(mapVal(m["author"]), "role")))
}
func (e *UpstreamHTTPError) Error() string {
	return fmt.Sprintf("%s failed: HTTP %d: %s", e.Context, e.StatusCode, e.Body)
}
func (e *CodexStreamError) Error() string {
	if reason := firstNonEmpty(e.Message, e.Code); reason != "" {
		return "Codex 图片生成失败: " + reason
	}
	return "Codex 图片生成失败"
}
func (e *ImageGenerationError) Unwrap() error { return e.cause }
func (e *ImageGenerationError) Error() string {
	return cmp.Or(strings.TrimSpace(e.Message), iff(e.PolicyViolation, "Image generation was rejected by upstream content policy", "Image generation failed upstream"))
}
func newUpstreamImageError(msg string, pol bool) *ImageGenerationError {
	msg = strings.TrimSpace(msg)
	return &ImageGenerationError{Message: msg, PolicyViolation: pol || IsContentPolicyMessage(msg)}
}
func matchKeywords(text string, kws []string) bool {
	t := strings.TrimSpace(text)
	low := strings.ToLower(t)
	return t != "" && !IsToolCallParamsJSON(t) && slices.ContainsFunc(kws, func(kw string) bool { return strings.Contains(low, kw) })
}
func IsToolCallParamsJSON(text string) bool {
	t := strings.TrimSpace(text)
	var p M
	return strings.Contains(t, `"referenced_image_ids"`) || (len(t) >= 2 && t[0] == '{' && t[len(t)-1] == '}' && json.Unmarshal([]byte(t), &p) == nil && len(p) > 0 && p["error"] == nil && p["error_code"] == nil && p["detail"] == nil && (p["aspect_ratio"] != nil || (p["size"] != nil && (p["n"] != nil || p["prompt"] != nil)) || (p["prompt"] != nil && p["message"] == nil)))
}
func isToolCallParamsJSON(text string) bool { return IsToolCallParamsJSON(text) }
func WithDynamicImageScheduling(ctx Ctx) Ctx {
	return context.WithValue(ctx, dynamicImageSchedulingKey{}, true)
}
func isPostGenerationRetrievalContext(ctx string) bool {
	return strings.HasPrefix(ctx, "/backend-api/conversations/") ||
		strings.HasPrefix(ctx, "/backend-api/conversation/") ||
		strings.HasPrefix(ctx, "/backend-api/files/download/") ||
		ctx == "image download"
}
func shouldRetryUpstream(ctx Ctx, err error) bool {
	if ctx.Value(dynamicImageSchedulingKey{}) == true {
		var httpErr *UpstreamHTTPError
		if errors.As(err, &httpErr) && httpErr.StatusCode == 429 && !isPostGenerationRetrievalContext(httpErr.Context) {
			return false
		}
	}
	return isTransientUpstreamError(err)
}
func isTransientUpstreamError(err error) bool {
	var imgErr, netErr, httpErr, msg = (*ImageGenerationError)(nil), net.Error(nil), (*UpstreamHTTPError)(nil), ""
	return config.Lazy1(err == nil || errors.Is(err, context.Canceled) || errors.As(err, &imgErr), func() bool { return false }, func() bool {
		return config.Lazy1(errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, context.DeadlineExceeded) || errors.As(err, &netErr), func() bool { return true }, func() bool {
			return config.Lazy1(errors.As(err, &httpErr), func() bool { return httpErr.StatusCode == 429 || httpErr.StatusCode >= 500 }, func() bool {
				msg = strings.ToLower(strings.TrimSpace(err.Error()))
				return msg == "eof" || slices.ContainsFunc(transientFragments, func(f string) bool { return strings.Contains(msg, f) })
			})
		})
	})
}
func retryTransient(ctx Ctx, budget time.Duration, fn func() error) error {
	deadline := time.Now().Add(budget)
	maxDelay := time.Duration(upstreamRetryMaxDelaySeconds * float64(time.Second))
	for attempt := 0; ; attempt++ {
		err, rem := fn(), time.Until(deadline)
		if err == nil || !shouldRetryUpstream(ctx, err) || rem <= 0 {
			return err
		}
		serr := sleepWithContext(ctx, min(upstreamRetryBaseDelay*time.Duration(attempt+1), maxDelay, rem))
		if serr != nil {
			return serr
		}
	}
}
func sleepWithContext(ctx Ctx, d time.Duration) error {
	return config.Lazy1(d <= 0, func() error { return ctx.Err() }, func() error {
		t := time.NewTimer(d)
		defer t.Stop()
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-t.C:
			return nil
		}
	})
}
func ResolveSpeechVoice(name string) (string, error) {
	var _v1 = ""
	var v, ok, err = "", false, error(nil)
	config.Steps(func() { v = strings.ToLower(strings.TrimSpace(name)); ok = v == "" || speechVoices[v] })
	when(!ok, func() { _v1 = "不支持的音色 %q，可用音色：%s" }, func() { err = fmt.Errorf(_v1, name, strings.Join(slices.Sorted(maps.Keys(speechVoices)), ", ")) })
	return iff(ok, cmp.Or(v, "cove"), ""), err
}
func NewOpenAIBackendAPI(tok, ap string, p ClientProvider, cfg *Cfg) *OpenAIBackendAPI {
	return NewOpenAIBackendAPIFromSnapshot(tok, ap, p, cfg.Snapshot())
}
func NewOpenAIBackendAPIFromSnapshot(tok, ap string, p ClientProvider, s config.RuntimeSettings) *OpenAIBackendAPI {
	return &OpenAIBackendAPI{baseURL: chatGPTBaseURL, accessToken: tok, accountProxy: ap, proxy: p, options: OpenAIBackendOptions{s.DefaultModel, s.ThinkingEffort, float64(s.Image.PollTimeoutSeconds), s.Image.PollIntervalSeconds, s.Image.PollInitialWaitSeconds}, deviceID: uuid.NewString(), sessionID: uuid.NewString(), build: defaultBuildNumber, version: defaultDataBuild}
}
func (u *OpenAIBackendAPI) WithAccountID(id string) *OpenAIBackendAPI { u.accountID = id; return u }
func (u *OpenAIBackendAPI) getJSON(ctx Ctx, method, path string, body any, retry bool, dst any) error {
	r, err := iff(retry, u.requestRetry, u.request)(ctx, method, path, body, nil)
	return lazy(err == nil, func() error { defer r.Body.Close(); return json.NewDecoder(r.Body).Decode(dst) }, err)
}
func (u *OpenAIBackendAPI) ListModels(ctx Ctx) ([]M, error) {
	var res struct{ Models []M }
	return res.Models, cmp.Or(u.bootstrap(ctx), u.getJSON(ctx, "GET", "/backend-api/models?history_and_training_disabled=false", nil, false, &res))
}
func (u *OpenAIBackendAPI) Me(ctx Ctx) (string, error) {
	var res struct{ Email string }
	return res.Email, u.getJSON(ctx, "GET", "/backend-api/me", nil, false, &res)
}
func (u *OpenAIBackendAPI) QuotaInfo(ctx Ctx) (rem int, rst string, err error) {
	var res struct {
		Limits []struct {
			Feature    string `json:"feature_name"`
			Remaining  *int   `json:"remaining"`
			ResetAfter string `json:"reset_after"`
		} `json:"limits_progress"`
	}
	err = u.getJSON(ctx, "POST", "/backend-api/conversation/init", M{"gizmo_id": nil, "requested_default_model": nil, "conversation_id": nil, "conversation_origin": nil, "system_hints": nil, "timezone": "Asia/Shanghai", "timezone_offset_min": -480}, false, &res)
	if err != nil {
		return 0, "", err
	}
	for _, l := range res.Limits {
		if l.Feature == "image_gen" && l.Remaining != nil && *l.Remaining >= 0 {
			return *l.Remaining, l.ResetAfter, nil
		}
	}
	return 0, "", errors.New("上游未返回有效图片额度")
}
func (u *OpenAIBackendAPI) StartConversation(ctx Ctx, m []M, model, effort string, hints []string, search bool, delta strCB, cbs ...strCB) (string, error) {
	st, err := u.startConversationState(ctx, m, model, effort, hints, search, !slices.Contains(hints, "picture_v2"), delta, firstCB(cbs))
	return st.ConversationID, err
}
func (u *OpenAIBackendAPI) StartConversationText(ctx Ctx, m []M, model, effort string, search bool, delta strCB) (string, string, error) {
	st, err := u.startConversationState(ctx, m, model, effort, nil, search, true, delta, nil)
	return st.Text, st.ConversationID, err
}
func (u *OpenAIBackendAPI) StartImageConversation(ctx Ctx, m []M, model string) (ImageStreamResult, error) {
	st, err := u.startConversationState(ctx, m, model, "", []string{"picture_v2"}, false, false, nil, nil)
	return ImageStreamResult{st.ConversationID, st.Text, st.ImageIDs, st.ToolInvoked}, err
}
func (u *OpenAIBackendAPI) Speak(ctx Ctx, text, voice, format string) (data []byte, ct string, err error) {
	var st, r, det, msgs, _v2 = conversationSSEResult{}, (*http.Response)(nil), M(nil), ([]M)(nil), ""
	pr := "请原样输出 `<verbatim>` 标签内的全部文字，不要改写、增删、回答或解释，且不要输出标签本身：\n<verbatim>" + text + "</verbatim>"
	msgs = []M{{"role": "user", "content": pr}}
	run(&err, func() { _v2 = u.options.DefaultUpstreamModelName }, func() { st, err = u.startConversationState(ctx, msgs, _v2, "", nil, false, false, nil, nil) }, func() { when(st.MessageID == "", func() { det, err = u.Conversation(ctx, st.ConversationID) }) },
		func() {
			when(st.MessageID == "", func() {
				each(conversationMessages(det), func(m M) {
					ok := mapVal(m["author"])["role"] == "assistant" && m["recipient"] == "all" && mapVal(m["content"])["content_type"] == "text"
					when(ok, func() { st.MessageID = cmp.Or(firstMapStr(m, "id"), st.MessageID) })
				})
			})
		}, func() {
			when(st.MessageID == "", func() {
				err = fmt.Errorf("上游没有返回可用于合成的消息，conversation_id=%s", st.ConversationID)
			})
		}, func() {
			q := url.Values{"conversation_id": {st.ConversationID}, "message_id": {st.MessageID}, "voice": {voice}, "format": {cmp.Or(format, "mp3")}}
			r, err = u.requestRetryBudget(ctx, "GET", "/backend-api/synthesize?"+q.Encode(), nil, nil, speechRetryBudget)
		}, func() {
			config.Steps(func() { ct = cmp.Or(r.Header.Get("Content-Type"), "audio/mpeg"); data, err = io.ReadAll(r.Body) }, func() { _ = r.Body.Close() })
		})
	return data, ct, err
}
func (u *OpenAIBackendAPI) Transcribe(ctx Ctx, data []byte, filename, contentType string) (transcript string, err error) {
	var body, w, part, raw, ft = bytes.Buffer{}, (*multipart.Writer)(nil), io.Writer(nil), ([]byte)(nil), ""
	config.Steps(func() { body.Grow(len(data) + 512); w = multipart.NewWriter(&body) })
	hdr := textproto.MIMEHeader{"Content-Disposition": {fmt.Sprintf(`form-data; name="file"; filename="%s"`, cleanFilenameReplacer.Replace(cmp.Or(filename, "audio.mp3")))}, "Content-Type": {cmp.Or(contentType, "application/octet-stream")}}
	part, err = w.CreatePart(hdr)
	run(&err, func() { _, err = part.Write(data) }, func() { err = w.Close(); raw, ft = body.Bytes(), w.FormDataContentType() }, func() {
		err = retryTransient(ctx, speechRetryBudget, func() (e error) {
			var r *http.Response
			var p struct{ Text string }
			run(&e, func() { r, e = u.requestBody(ctx, "POST", "/backend-api/transcribe", bytes.NewReader(raw), ft, nil) }, func() { e = json.NewDecoder(r.Body).Decode(&p); _ = r.Body.Close(); transcript = p.Text })
			return e
		})
	})
	return transcript, err
}
func (u *OpenAIBackendAPI) ResolveImageIDs(ctx Ctx, stream ImageStreamResult, onPollStart func()) ([]string, error) {
	return config.Lazy2(len(stream.ImageIDs) > 0, func() ([]string, error) { return stream.ImageIDs, nil }, func() ([]string, error) {
		stText := strings.TrimSpace(stream.Text)
		if strings.TrimSpace(stream.ConversationID) == "" {
			return nil, newUpstreamImageError(firstNonEmpty(stText, "ChatGPT 未返回有效会话 ID"), false)
		}
		stream.ToolInvoked = stream.ToolInvoked || IsToolCallParamsJSON(stText)
		ids, pending, err := u.inspectImageStream(ctx, stream)
		if err != nil || len(ids) > 0 || IsContentPolicyMessage(stText) || !pending {
			return ids, cmp.Or(err, iff(len(ids) == 0, error(newUpstreamImageError(firstNonEmpty(stText, "ChatGPT 未生成图片"), IsContentPolicyMessage(stText))), nil))
		}
		when(onPollStart != nil, onPollStart)
		return u.pollImageStream(ctx, stream)
	})
}
func (u *OpenAIBackendAPI) startConversationState(ctx Ctx, messages []M, model, effort string, hints []string, search, requireText bool, delta, created strCB) (res conversationSSEResult, err error) {
	var _v4 = false
	var conv, tid, cond, pay, r, mimes, uids, hdrs = ([]M)(nil), "", "", M(nil), (*http.Response)(nil), ([]string)(nil), ([]string)(nil), MS(nil)
	config.Steps(func() { conv = make([]M, 0, len(messages)); tid, cond = uuid.NewString(), ""; hdrs = MS{} }, func() { hdrs["Accept"] = "text/event-stream"; hdrs["X-OAI-Turn-Trace-Id"] = tid }, func() { hdrs["X-OAI-MCP-Form-Version"] = "2" })
	run(&err, func() { err = u.bootstrap(ctx) }, func() {
		var pow, prep, res, proof, turn, pTok, tok, _v3, _v7, _v8 = POW{}, M(nil), M(nil), "", "", "", "", "", "", M(nil)
		config.Steps(func() { pow, prep, res, proof, turn = POW{}, M(nil), M(nil), "", "" }, func() { pTok = pow.BuildPToken(upstreamUserAgent, scriptSources, u.version) })
		run(&err, func() { _v3 = "/backend-api/sentinel/chat-requirements/prepare" }, func() { err = u.getJSON(ctx, "POST", _v3, MS{"p": pTok}, true, &prep) }, func() {
			var pw, ts, _v0, _v1, _v2 = M(nil), M(nil), "", "", false
			pw, ts = mapVal(prep["proofofwork"]), mapVal(prep["turnstile"])
			when(pw["required"] == true, func() { _v0 = fmt.Sprint(pw["seed"]); _v1 = fmt.Sprint(pw["difficulty"]) }, func() { proof, err = pow.BuildProofToken(_v0, _v1, upstreamUserAgent, scriptSources, u.version) })
			config.Steps(func() { _v2 = ts["required"] == true }, func() { when(_v2, func() { turn = (Turnstile{}).Solve(fmt.Sprint(ts["dx"]), pTok) }) })
		}, func() { _v7 = "/backend-api/sentinel/chat-requirements/finalize"; _v8 = M{} }, func() { _v8["prepare_token"] = prep["prepare_token"]; _v8["proof_token"] = proof }, func() { _v8["turnstile_token"] = turn; err = u.getJSON(ctx, "POST", _v7, _v8, true, &res) })
		tok = firstMapStr(res, "token")
		u.sentinel, u.proof, u.turnstile, err = tok, proof, turn, cmp.Or(err, iff(tok != "", nil, fmt.Errorf("missing chat requirements token: %v", res)))
	}, func() {
		each(messages, func(m M) { run(&err, func() { it, e := u.convertMessage(ctx, m); conv, err = append(conv, it), e }) })
	}, func() { _v4 = search && !slices.Contains(hints, "search") }, func() { when(_v4, func() { hints = append(slices.Clone(hints), "search") }) }, func() { pay = u.conversationPayload(conv, model, effort, hints, search) }, func() { applySystemHints(conv, hints) }, func() { mimes, uids = conversationAttachments(conv) }, func() { cond, err = u.prepareConversation(ctx, model, hints, mimes, uids, tid) }, func() { setIf(hdrs, "X-Conduit-Token", cond, cond != "") }, func() { r, err = u.request(ctx, "POST", "/backend-api/f/conversation", pay, hdrs) },
		func() { defer r.Body.Close(); res, err = readConversationSSEState(r.Body, delta, requireText, created) })
	return res, err
}
func (u *OpenAIBackendAPI) prepareConversation(ctx Ctx, model string, hints, mimes, uploadIDs []string, traceID string) (tok string, err error) {
	var r, hdr, pay = (*http.Response)(nil), MS(nil), M(nil)
	var res struct {
		ConduitToken *string `json:"conduit_token"`
	}
	config.Steps(func() { hdr = MS{"X-OAI-Turn-Trace-Id": traceID, "X-OAI-MCP-Form-Version": "2"} }, func() { pay = preparePayload(model, hints, mimes, uploadIDs) })
	run(&err, func() { r, err = u.requestRetry(ctx, "POST", "/backend-api/f/conversation/prepare", pay, hdr) }, func() {
		config.Steps(func() { err = json.NewDecoder(r.Body).Decode(&res); _ = r.Body.Close() }, func() { tok = ptrStr(res.ConduitToken) })
	})
	return iff(err == nil, tok, ""), err
}
func preparePayload(model string, hints, mimes, uploadIDs []string) M {
	var body, _v0, _v1 = M(nil), "", any(nil)
	config.Steps(func() { body = M{}; body["client_prepare_state"] = "sent"; body["action"] = "next" }, func() { body["model"] = model; body["parent_message_id"] = "client-created-root" }, func() { body["timezone"] = "Asia/Shanghai"; body["timezone_offset_min"] = -480 }, func() { body["is_do_not_remember"] = false }, func() { body["local_function_names"] = []string{"local.continue_in_work"} }, func() { body["client_prepare_dispatch"] = "debounced" }, func() { body["client_prepare_source"] = "composer_editor_state" }, func() { setIf(body, "system_hints", any(hints), len(hints) > 0) }, func() { setIf(body, "attachment_mime_types", any(mimes), len(mimes) > 0) }, func() { _v0 = "prepare_image_upload_ids"; _v1 = any(uploadIDs) }, func() { setIf(body, _v0, _v1, len(uploadIDs) > 0 && len(uploadIDs) <= prepareMaxUploadIDs) })
	return body
}
func conversationAttachments(messages []M) ([]string, []string) {
	var mimeSet, idSet, mimes, ids = (map[string]bool)(nil), (map[string]bool)(nil), ([]string)(nil), ([]string)(nil)
	config.Steps(func() { mimeSet = map[string]bool{}; idSet = map[string]bool{}; mimes = []string{} }, func() { ids = []string{} })
	add := func(it M) {
		v1, v2 := firstMapStr(it, "mime_type"), firstMapStr(it, "id")
		config.Steps(func() { when(v1 != "" && !mimeSet[v1], func() { mimeSet[v1], mimes = true, append(mimes, v1) }) }, func() { when(v2 != "" && !idSet[v2], func() { idSet[v2], ids = true, append(ids, v2) }) })
	}
	for _, m := range messages {
		switch list := mapVal(m["metadata"])["attachments"].(type) {
		case []M:
			each(list, add)
		case []any:
			each(list, func(raw any) { add(mapVal(raw)) })
		}
	}
	sort.Strings(mimes)
	return mimes, ids
}
func (u *OpenAIBackendAPI) Conversation(ctx Ctx, id string) (res M, err error) {
	var esc, r, p2, _v0, _v1 = "", (*http.Response)(nil), "", "", false
	config.Steps(func() { esc = url.PathEscape(id) }, func() { _v0 = "/backend-api/conversations/" + esc + "?num_turns=10&include_has_versions=true" }, func() { r, err = u.requestRetry(ctx, "GET", _v0, nil, nil) }, func() { p2 = "/backend-api/conversation/" + esc + "?include_model_switcher_metadata=false" }, func() { _v1 = err != nil && ctx.Err() == nil }, func() { when(_v1, func() { r, err = u.requestRetry(ctx, "GET", p2, nil, nil) }) }, func() { run(&err, func() { defer r.Body.Close(); err = json.NewDecoder(r.Body).Decode(&res) }) })
	return res, err
}
func (u *OpenAIBackendAPI) DeleteConversation(ctx Ctx, id string) error {
	return closeResp(u.request(ctx, "DELETE", "/backend-api/conversation/id/"+url.PathEscape(id), nil, nil))
}
func (u *OpenAIBackendAPI) PollImages(ctx Ctx, cid string) ([]string, error) {
	return u.pollImageStream(ctx, ImageStreamResult{ConversationID: cid})
}
func (u *OpenAIBackendAPI) pollImageStream(ctx Ctx, stream ImageStreamResult) ([]string, error) {
	initialWait := time.Duration(u.options.ImagePollInitialWait * float64(time.Second))
	timeout := time.Duration(u.options.ImagePollTimeoutSeconds * float64(time.Second))
	return u.pollImagesFor(ctx, stream, initialWait, timeout)
}
func (u *OpenAIBackendAPI) PollImagesFor(ctx Ctx, cid string, timeout time.Duration) ([]string, error) {
	return u.pollImagesFor(ctx, ImageStreamResult{ConversationID: cid}, 0, timeout)
}
func (u *OpenAIBackendAPI) pollImagesFor(ctx Ctx, stream ImageStreamResult, initialWait, timeout time.Duration) ([]string, error) {
	if strings.TrimSpace(stream.ConversationID) == "" {
		return nil, newUpstreamImageError("ChatGPT 未返回有效会话 ID", false)
	}
	if err := sleepWithContext(ctx, initialWait); err != nil {
		return nil, err
	}
	deadline := time.Now().Add(timeout)
	iv := time.Duration(u.options.ImagePollIntervalSeconds * float64(time.Second))
	for {
		ids, pending, err := u.inspectImageStream(ctx, stream)
		if err != nil || len(ids) > 0 || !pending {
			return ids, cmp.Or(err, iff(!pending && len(ids) == 0, error(newUpstreamImageError("ChatGPT 会话已结束但未生成图片", false)), nil))
		}
		rem := time.Until(deadline)
		err = cmp.Or(errIf(rem <= 0, "ChatGPT 生图超时"), lazy(rem > 0, func() error { return sleepWithContext(ctx, iff(iv > 0 && iv < rem, iv, rem)) }, nil))
		if err != nil {
			return nil, err
		}
	}
}
func (u *OpenAIBackendAPI) InspectImageConversation(ctx Ctx, cid string) ([]string, bool, error) {
	if strings.TrimSpace(cid) == "" {
		return nil, false, newUpstreamImageError("ChatGPT 未返回有效会话 ID", false)
	}
	return u.inspectImageStream(ctx, ImageStreamResult{ConversationID: cid})
}
func (u *OpenAIBackendAPI) inspectImageStream(ctx Ctx, stream ImageStreamResult) ([]string, bool, error) {
	detail, err := u.Conversation(ctx, stream.ConversationID)
	if err != nil {
		return nil, false, err
	}
	return inspectImageConversationState(detail, stream.ToolInvoked)
}
func (u *OpenAIBackendAPI) Upload(ctx Ctx, data []byte, w, h int, ct string, names ...string) (meta M, err error) {
	name, upURL, fid := firstNonEmpty(append(names, "image.png")...), "", ""
	req, hdrs := M{"file_name": name, "file_size": len(data), "use_case": "multimodal", "width": w, "height": h}, MS{"Content-Type": ct, "x-ms-blob-type": "BlockBlob", "x-ms-version": "2020-04-08", "Origin": u.baseURL, "Referer": u.baseURL + "/", "User-Agent": upstreamUserAgent}
	run(&err, func() { err = u.getJSON(ctx, "POST", "/backend-api/files", req, false, &meta) }, func() { upURL, fid = firstMapStr(meta, "upload_url"), firstMapStr(meta, "file_id") }, func() { err = errIf(upURL == "" || fid == "", "upstream file upload metadata is incomplete") }, func() {
		err = closeResp(doTLS(ctx, u.proxy, u.accountProxy, true, 0, "PUT", upURL, bytes.NewReader(data), hdrs, "image upload", false))
	}, func() {
		err = closeResp(u.request(ctx, "POST", "/backend-api/files/"+url.PathEscape(fid)+"/uploaded", M{}, nil))
	}, func() { meta["file_size"], meta["mime_type"], meta["width"], meta["height"] = len(data), ct, w, h })
	return meta, err
}
func (u *OpenAIBackendAPI) Download(ctx Ctx, cid, fid string) (out []byte, err error) {
	var _v2, _v3, _v4, _v5, _v8, _v9 = (func())(nil), (func())(nil), (func())(nil), (func())(nil), "", false
	var p, meta, dl, hdrs, r, buf, _v0, _v1 = "", M(nil), "", MS(nil), (*http.Response)(nil), bytes.Buffer{}, "", ""
	config.Steps(func() { _v2 = func() { _v1 = "/backend-api/files/download/" + url.PathEscape(fid) } }, func() { _v3 = func() { _v0 = _v1 + "?download_intent=false&inline=true" } }, func() { _v4 = func() { p = _v0 + iff(cid != "", "&conversation_id="+url.QueryEscape(cid), "") } }, func() { _v5 = func() { dl, hdrs = "", MS{"Referer": u.baseURL + "/library"} } }, func() { config.Steps(_v2, _v3, _v4, _v5) })
	run(&err, func() { err = u.getJSON(ctx, "GET", p, nil, true, &meta); dl = firstMapStr(meta, "download_url") }, func() { err = errIf(dl == "", "upstream file download URL is missing") }, func() {
		pu, e := url.Parse(dl)
		setIf(hdrs, "Authorization", "Bearer "+u.accessToken, e == nil && pu.Scheme+"://"+pu.Host == u.baseURL)
	}, func() { _v8 = u.accountProxy }, func() { r, err = doTLS(ctx, u.proxy, _v8, true, 0, "GET", dl, nil, hdrs, "image download", false) }, func() { _v9 = r.ContentLength > 0 }, func() { when(_v9, func() { buf.Grow(int(min(r.ContentLength, 8<<20)) + bytes.MinRead) }) }, func() { _, err = buf.ReadFrom(r.Body); _ = r.Body.Close(); out = buf.Bytes() })
	return out, err
}
func doTLS(ctx Ctx, proxy ClientProvider, accProxy string, resource bool, timeout int, method, target string, body io.Reader, hdrs MS, errCtx string, checkAuth bool, cookies ...MS) (r *http.Response, err error) {
	var _v2, _v3 = false, false
	var req, cl = (*http.Request)(nil), tls_client.HttpClient(nil)
	run(&err, func() { req, err = http.NewRequestWithContext(ctx, method, target, body) }, func() {
		config.EachM(hdrs, func(k string, v string) { when(v != "", func() { req.Header.Set(k, v) }) })
		for _, cm := range cookies {
			config.EachM(cm, func(k string, v string) { req.AddCookie(&http.Cookie{Name: k, Value: v}) })
		}
	}, func() {
		ifelse(timeout > 0, func() { cl, err = proxy.TLSClient(accProxy, resource, timeout) }, func() { cl, err = proxy.TLSClient(accProxy, resource) })
	}, func() { r, err = cl.Do(req) }, func() { _v2 = checkAuth && r.StatusCode == 401 }, func() { when(_v2, func() { _ = r.Body.Close(); err = ErrTokenInvalidated }) }, func() { _v3 = r.StatusCode < 200 || r.StatusCode >= 300 }, func() {
		when(_v3, func() {
			b, _ := io.ReadAll(r.Body)
			config.Steps(func() { _ = r.Body.Close() }, func() { err = &UpstreamHTTPError{Context: errCtx, StatusCode: r.StatusCode, Body: string(b), RetryAfter: strings.TrimSpace(r.Header.Get("Retry-After"))} })
		})
	})
	return iff(err == nil, r, nil), err
}
func (u *OpenAIBackendAPI) GenerateImage(ctx Ctx, prompt, model string, images [][]byte) (data []byte, cid string, err error) {
	var content, st, ids, msgs = ([]any)(nil), ImageStreamResult{}, ([]string)(nil), ([]M)(nil)
	content = []any{M{"type": "text", "text": prompt}}
	each(images, func(d []byte) { content = append(content, M{"type": "image", "data": d, "mime": "image/png"}) })
	msgs = []M{{"role": "user", "content": content}}
	run(&err, func() { st, err = u.StartImageConversation(ctx, msgs, model); cid = st.ConversationID }, func() { ids, err = u.ResolveImageIDs(ctx, st, nil) }, func() { data, err = u.Download(ctx, cid, ids[0]) })
	return data, cid, err
}
func (u *OpenAIBackendAPI) bootstrap(ctx Ctx) (err error) {
	var st, ok, r, p = bootstrapState{}, false, (*http.Response)(nil), ScriptSrcParser{}
	config.Steps(func() { bootstrapMu.RLock(); st, ok = bootstrapCache[u.baseURL]; bootstrapMu.RUnlock() })
	return config.Lazy1(ok && time.Since(st.at) < 6*time.Hour, func() error { u.build, u.version = st.build, st.version; return nil }, func() error {
		hdr := MS{"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8", "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8", "Sec-Fetch-Dest": "document", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Site": "none", "Sec-Fetch-User": "?1", "Upgrade-Insecure-Requests": "1"}
		run(&err, func() { r, err = u.requestRetry(ctx, "GET", "/", nil, hdr) }, func() { err = p.Parse(r.Body); _ = r.Body.Close() }, func() { u.build = cmp.Or(p.BuildNumber, defaultBuildNumber) }, func() { u.version = cmp.Or(p.DataBuild, defaultDataBuild) }, func() { bootstrapMu.Lock() }, func() { bootstrapCache[u.baseURL] = bootstrapState{time.Now(), u.build, u.version} }, func() { bootstrapMu.Unlock() })
		return err
	})
}
func (u *OpenAIBackendAPI) conversationPayload(messages []M, model, effort string, hints []string, search bool) M {
	var eff, _v0, _v1 = "", "", false
	config.Steps(func() { _v1 = search && !slices.Contains(hints, "search") }, func() { when(_v1, func() { hints = append(slices.Clone(hints), "search") }) })
	p := M{"turn_attribution": MS{"turn_trigger": "composer"}, "action": "next", "messages": messages, "model": model, "parent_message_id": "client-created-root", "timezone": "Asia/Shanghai", "timezone_offset_min": -480, "is_do_not_remember": false, "client_contextual_info": M{"app_name": "chatgpt.com", "app_surface": "codex_browser", "has_web_push_capabilities": true, "web_push_notification_permission": "default"}, "local_function_names": []string{"local.continue_in_work"}, "supported_encodings": []string{"v1"}, "genui_state_snapshots": []any{}, "client_prepare_state": "success"}
	config.Steps(func() { setIf(p, "system_hints", any(hints), len(hints) > 0); _v0 = ConvertThinkingEffort(effort) }, func() { eff = cmp.Or(_v0, ConvertThinkingEffort(u.options.DefaultThinkingEffort)) }, func() { setIf(p, "thinking_effort", any(eff), eff != "") }, func() { setIf(p, "force_use_search", any(true), search) }, func() { setIf(p, "client_reported_search_source", any("conversation_composer_web_icon"), search) })
	return p
}
func applySystemHints(messages []M, hints []string) {
	when(len(hints) > 0 && len(messages) > 0, func() {
		md := mapVal(messages[len(messages)-1]["metadata"])
		setIf(md, "system_hints", any(hints), md != nil)
	})
}
func (u *OpenAIBackendAPI) request(ctx Ctx, method, path string, payload any, extra MS) (*http.Response, error) {
	var body io.Reader
	ctype := ""
	when(payload != nil, func() { data, _ := json.Marshal(payload); body, ctype = bytes.NewReader(data), "application/json" })
	return u.requestBody(ctx, method, path, body, ctype, extra)
}
func (u *OpenAIBackendAPI) requestBody(ctx Ctx, method, path string, body io.Reader, contentType string, extra MS) (*http.Response, error) {
	var basePath, hdrs, ua, cookies, _v0 = "", MS(nil), "", MS(nil), MS(nil)
	config.Steps(func() { basePath, _, _ = strings.Cut(path, "?"); hdrs = maps.Clone(staticBrowserHeaders) }, func() { _v0 = MS{}; _v0["Authorization"] = "Bearer " + u.accessToken; _v0["Origin"] = u.baseURL }, func() { _v0["Referer"] = u.baseURL + "/"; _v0["OAI-Device-Id"] = u.deviceID }, func() { _v0["OAI-DID"] = u.deviceID; _v0["OAI-Session-Id"] = u.sessionID }, func() { _v0["X-OpenAI-Target-Path"] = basePath; _v0["X-OpenAI-Target-Route"] = basePath }, func() { _v0["Content-Type"] = contentType; _v0["ChatGPT-Account-ID"] = u.accountID }, func() { _v0["OAI-Client-Build-Number"] = u.build; _v0["OAI-Client-Version"] = u.version }, func() { _v0["OpenAI-Sentinel-Chat-Requirements-Token"] = u.sentinel }, func() { _v0["OpenAI-Sentinel-Proof-Token"] = u.proof }, func() { _v0["OpenAI-Sentinel-Turnstile-Token"] = u.turnstile; maps.Copy(hdrs, _v0) }, func() { maps.Copy(hdrs, extra); ua, cookies = u.proxy.UpstreamClearance(ctx, u.baseURL) }, func() { setIf(hdrs, "User-Agent", ua, len(cookies) > 0 && ua != "") })
	return doTLS(ctx, u.proxy, u.accountProxy, false, 0, method, u.baseURL+path, body, hdrs, path, true, cookies)
}
func (u *OpenAIBackendAPI) requestRetry(ctx Ctx, method, path string, payload any, extra MS) (*http.Response, error) {
	return u.requestRetryBudget(ctx, method, path, payload, extra, time.Duration(upstreamRetryBudgetSeconds*float64(time.Second)))
}
func (u *OpenAIBackendAPI) requestRetryBudget(ctx Ctx, method, path string, payload any, extra MS, budget time.Duration) (r *http.Response, _ error) {
	return r, retryTransient(ctx, budget, func() error {
		cur, e := u.request(ctx, method, path, payload, extra)
		when(e == nil, func() { r = cur })
		return e
	})
}
func conversationMessages(detail M) []M {
	var items, out, mapping, branch, seen, _v1 = ([]any)(nil), ([]M)(nil), M(nil), ([]M)(nil), (map[string]bool)(nil), (func(any))(nil)
	config.Steps(func() { items, _ = detail["messages"].([]any); out = make([]M, 0, len(items)) }, func() { _v1 = func(it any) { m := mapVal(it); when(m != nil, func() { out = append(out, m) }) } }, func() { each(items, _v1) })
	return config.Lazy1(len(out) > 0, func() []M { return out }, func() []M {
		config.Steps(func() { mapping = mapVal(detail["mapping"]) }, func() { branch, seen = make([]M, 0, len(mapping)), map[string]bool{} })
		for nid := firstMapStr(detail, "current_node"); nid != "" && !seen[nid]; {
			var node, _v0 = M(nil), false
			config.Steps(func() { seen[nid] = true; node = mapVal(mapping[nid]) })
			if node == nil {
				break
			}
			config.Steps(func() { _v0 = mapVal(node["message"]) != nil }, func() { when(_v0, func() { branch = append(branch, mapVal(node["message"])) }) }, func() { nid = firstMapStr(node, "parent") })
		}
		return config.Lazy1(len(branch) > 0, func() []M { slices.Reverse(branch); return branch }, func() []M {
			for _, raw := range mapping {
				m := mapVal(mapVal(raw)["message"])
				when(m != nil, func() { out = append(out, m) })
			}
			ct := func(m M) float64 {
				var f1, f2, n, fn = float64(0), int64(0), json.Number(""), float64(0)
				config.Steps(func() { f1, _ = m["create_time"].(float64); f2, _ = m["create_time"].(int64) }, func() { n, _ = m["create_time"].(json.Number); fn, _ = n.Float64() })
				return cmp.Or(f1, float64(f2), fn)
			}
			sort.SliceStable(out, func(i, j int) bool { return ct(out[i]) < ct(out[j]) })
			return out
		})
	})
}
func generatedImageIDs(detail M) []string {
	out, seen := []string{}, map[string]bool{}
	each(conversationMessages(detail), func(m M) {
		each(messageGeneratedImageIDs(m), func(id string) { when(!seen[id], func() { seen[id], out = true, append(out, id) }) })
	})
	return out
}
func inspectImageConversationState(detail M, expectToolPersisted bool) ([]string, bool, error) {
	var ids, modBlocked, modMsg, mods, msgs, replies, inProg, pendingAsync, waitingTool, finishedFinal, finishedSyncTool, sawTool, lastFinal, lastTool = ([]string)(nil), false, "", ([]any)(nil), ([]M)(nil), ([]M)(nil), false, false, false, false, false, false, "", ""
	ids = generatedImageIDs(detail)
	return config.Lazy3(len(ids) > 0, func() ([]string, bool, error) { return ids, false, nil }, func() ([]string, bool, error) {
		config.Steps(func() { modBlocked, modMsg = false, ""; mods, _ = detail["moderation_results"].([]any) })
		each(mods, func(raw any) {
			it := mapVal(raw)
			when(!modBlocked && it["blocked"] == true, func() { modBlocked, modMsg = true, strings.TrimSpace(firstMapStr(it, "message")) })
		})
		msgs = conversationMessages(detail)
		for i := len(msgs) - 1; i >= 0; i-- {
			if messageRole(msgs[i]) == "user" {
				msgs = msgs[i+1:]
				break
			}
		}
		each(msgs, func(m M) {
			r := messageRole(m)
			when(r == "assistant" || r == "tool", func() { replies = append(replies, m) })
		})
		if len(replies) == 0 {
			return nil, !modBlocked, iff(modBlocked, error(newUpstreamImageError(firstNonEmpty(modMsg, "Image generation was rejected by upstream content policy"), true)), nil)
		}
		lastFinal, lastTool = "", ""
		for _, msg := range replies {
			var msgErr, role, text, st, ch, meta, rec, authorName, asyncFlag, _v4 = (*ImageGenerationError)(nil), "", "", "", "", M(nil), "", "", false, false
			config.Steps(func() { sawTool = sawTool || messageInvokesImageTool(msg); msgErr = structuredMessageError(msg) })
			if msgErr != nil {
				return nil, false, msgErr
			}
			config.Steps(func() { role = messageRole(msg); text = strings.TrimSpace(messageText(msg)) }, func() { st = strings.ToLower(strings.TrimSpace(firstMapStr(msg, "status"))) }, func() { ch = firstMapStr(msg, "channel") })
			if (!(st == "in_progress" && ch == "commentary") && IsContentPolicyMessage(text)) || (st != "in_progress" && isImageFailureMessage(text)) {
				return nil, false, newUpstreamImageError(text, IsContentPolicyMessage(text))
			}
			config.Steps(func() { meta = mapVal(msg["metadata"]); rec = firstMapStr(msg, "recipient") }, func() { authorName = firstMapStr(mapVal(msg["author"]), "name") }, func() { asyncFlag = meta["image_gen_async"] == true || meta["async_task_type"] == "image_gen" }, func() { inProg, pendingAsync = inProg || st == "in_progress", pendingAsync || asyncFlag })
			isVisFinal := role == "assistant" && (ch == "" || ch == "final") && meta["is_visually_hidden_from_conversation"] != true && (rec == "" || rec == "all")
			when(role == "assistant", func() {
				waitingTool = waitingTool || rec == "image_gen" || strings.HasPrefix(rec, "t2uay3k") || strings.Contains(rec, "image_gen") || (ch == "commentary" && st != "finished_successfully" && msg["end_turn"] != true)
			})
			when(isVisFinal, func() { pendingAsync = pendingAsync || (text != "" && isToolCallParamsJSON(text)) }, func() { finishedFinal = finishedFinal || msg["end_turn"] == true || strings.HasPrefix(st, "finished") })
			config.Steps(func() { _v4 = isVisFinal && text != "" && !isToolCallParamsJSON(text) }, func() { when(_v4, func() { lastFinal = text }) }, func() { when(role == "tool", func() { waitingTool = false }) })
			when(role == "tool" && (authorName == "image_gen" || strings.HasPrefix(authorName, "t2uay3k")) && !asyncFlag && st != "in_progress" && text != "" && !isToolCallParamsJSON(text), func() { pendingAsync, lastTool, finishedSyncTool = false, text, true })
		}
		if modBlocked {
			return nil, false, newUpstreamImageError(firstNonEmpty(lastFinal, lastTool, modMsg, "Image generation was rejected by upstream content policy"), true)
		}
		return config.Lazy3(inProg || pendingAsync || waitingTool || (finishedFinal && expectToolPersisted && !sawTool) || (!finishedSyncTool && !finishedFinal), func() ([]string, bool, error) { return nil, true, nil }, func() ([]string, bool, error) {
			return nil, false, newUpstreamImageError(iff(finishedSyncTool, firstNonEmpty(lastFinal, lastTool, "ChatGPT 图片工具未返回图片"), firstNonEmpty(lastFinal, "ChatGPT 未生成图片")), false)
		})
	})
}
func ConvertThinkingEffort(value string) string {
	v := strings.ToLower(strings.TrimSpace(value))
	return iff(v == "" || v == "auto" || v == "default", "", iff(v == "extra-high" || v == "extra_high", "xhigh", v))
}
func (u *OpenAIBackendAPI) convertMessage(ctx Ctx, message M) (out M, err error) {
	var role, parts, atts, ctype, msgID, meta, _v0, _v1, _v2 = "", ([]any)(nil), ([]M)(nil), "", "", M(nil), "", "", any(nil)
	role, parts, atts = cmp.Or(firstMapStr(message, "role"), "user"), []any{}, []M{}
	switch content := message["content"].(type) {
	case string:
		parts = append(parts, content)
	case []any:
		var text strings.Builder
		for _, raw := range content {
			item := mapVal(raw)
			if (item["type"]) == ("text") || (item["type"]) == ("input_text") || (item["type"]) == ("output_text") {
				when(item["text"] != nil, func() { text.WriteString(fmt.Sprint(item["text"])) })
			} else if (item["type"]) == ("image") {
				var d, ok, w, h, mt, fid, lib, up, att, nm = ([]byte)(nil), false, 0, 0, "", "", "", M(nil), M(nil), ""
				config.Steps(func() { d, ok = item["data"].([]byte); nm = cmp.Or(firstMapStr(item, "name"), "image.png") })
				run(&err, func() { err = errIf(!ok, "image data must be bytes") }, func() { w, h, mt, err = imageMetadata(d) }, func() {
					config.Steps(func() { up, err = u.Upload(ctx, d, w, h, mt, nm) }, func() { fid, lib = fmt.Sprint(up["file_id"]), firstMapStr(up, "library_file_id") })
				}, func() {
					parts = append(parts, M{"content_type": "image_asset_pointer", "asset_pointer": "sediment://" + fid, "width": w, "height": h, "size_bytes": len(d)})
				}, func() { att = M{}; att["id"] = fid; att["name"] = nm; att["size"] = len(d); att["width"] = w }, func() { att["height"] = h; att["mime_type"] = mt; att["source"] = "local" }, func() { setIf(att, "library_file_id", any(lib), lib != ""); atts = append(atts, att) })
			}
		}
		when(text.Len() > 0, func() { parts = append(parts, text.String()) })
	default:
		err = errors.New("only string or list message content is supported")
	}
	config.Steps(func() { ctype = iff(len(atts) > 0, "multimodal_text", "text"); msgID = uuid.NewString() }, func() { meta = M{}; setIf(meta, "attachments", any(atts), len(atts) > 0) }, func() { _v0 = "automation_creation_attribution" }, func() { setIf(meta, _v0, any(M{"origin": "conversation", "flow_id": msgID}), role == "user") }, func() { _v1 = "image_generation_settings"; _v2 = message["image_generation_settings"] }, func() { setIf(meta, _v1, _v2, message["image_generation_settings"] != nil) })
	return iff(err == nil, M{"id": msgID, "author": M{"role": role, "name": nil, "metadata": M{}}, "create_time": float64(time.Now().UnixNano()) / 1e9, "update_time": nil, "content": M{"content_type": ctype, "parts": parts}, "metadata": meta, "channel": nil, "recipient": "all", "status": "finished_successfully", "end_turn": nil, "weight": 1}, nil), err
}
func readConversationSSE(r io.Reader, d strCB) (string, error) {
	return readConversationSSEWithTextRequirement(r, d, true)
}
func readConversationSSEWithTextRequirement(r io.Reader, d strCB, req bool, cbs ...strCB) (string, error) {
	st, err := readConversationSSEState(r, d, req, cbs...)
	return st.ConversationID, err
}
func readConversationSSEWithMessage(r io.Reader, d strCB, req bool, cbs ...strCB) (string, string, error) {
	st, err := readConversationSSEState(r, d, req, cbs...)
	return st.ConversationID, st.MessageID, err
}
func fastDeltaBytes(raw []byte, lastPath *string) ([]byte, bool) {
	for _, p := range []struct {
		pfx     []byte
		reqPath bool
	}{{fastAppendPrefix, false}, {fastBarePrefix, true}} {
		if (!p.reqPath || *lastPath == "/message/content/parts/0") && len(raw) >= len(p.pfx)+2 && raw[len(raw)-2] == '"' && raw[len(raw)-1] == '}' && bytes.HasPrefix(raw, p.pfx) {
			if inner := raw[len(p.pfx) : len(raw)-2]; bytes.IndexByte(inner, '"') < 0 && bytes.IndexByte(inner, '\\') < 0 {
				*lastPath = "/message/content/parts/0"
				return inner, true
			}
		}
	}
	return nil, false
}
func replaceBuilder(buf *strings.Builder, val string, onAppend strCB) error {
	cur := buf.String()
	return config.Lazy1(val == cur, func() error { return nil }, func() error {
		return config.Lazy1(strings.HasPrefix(val, cur), func() error { tail := val[len(cur):]; buf.WriteString(tail); return emitStr(onAppend, tail) }, func() error {
			had := buf.Len() > 0
			config.Steps(func() { buf.Reset(); buf.WriteString(val) })
			return lazy(!had, func() error { return emitStr(onAppend, val) }, nil)
		})
	})
}
func readConversationSSEState(reader io.Reader, delta strCB, requireText bool, createdCallbacks ...strCB) (state conversationSSEResult, err error) {
	created, bufPtr := firstCB(createdCallbacks), sseBufPool.Get().(*[]byte)
	defer sseBufPool.Put(bufPtr)
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(*bufPtr, 32*1024*1024)
	var buf, nfBuf strings.Builder
	defer func() { state.Text = cmp.Or(state.Text, buf.String()) }()
	fbText, fbID, commPol, modMsg, lastPath, nfPath := "", "", "", "", "/message/content/parts/0", "/message/content/parts/0"
	var started, activeFinal, nfActive, sawUser, modBlocked, createdSent bool
	seenImgs, evCounts, chans := map[string]bool{}, map[string]int{}, map[string]bool{}
	for scanner.Scan() {
		raw, ok := bytes.CutPrefix(bytes.TrimSpace(scanner.Bytes()), []byte("data:"))
		if raw = bytes.TrimSpace(raw); !ok || len(raw) == 0 {
			continue
		}
		if bytes.Equal(raw, []byte("[DONE]")) {
			break
		}
		if activeFinal {
			if cb, ok := fastDeltaBytes(raw, &lastPath); ok {
				evCounts["delta"]++
				buf.Write(cb)
				if err := emitStr(delta, string(cb)); err != nil {
					return state, err
				}
				continue
			}
		}
		var ev M
		if json.Unmarshal(raw, &ev) != nil {
			evCounts["invalid_json"]++
			continue
		}
		evType := cmp.Or(firstMapStr(ev, "type"), iff(ev["v"] != nil, "delta", "event"))
		evCounts[evType]++
		state.ConversationID = cmp.Or(firstMapStr(ev, "conversation_id"), firstMapStr(mapVal(ev["v"]), "conversation_id"), state.ConversationID)
		if !createdSent && state.ConversationID != "" {
			createdSent = true
			if err := emitStr(created, state.ConversationID); err != nil {
				return state, err
			}
		}
		errText, errPol := extractErrorValue(ev["error"])
		codeText, codePol := extractErrorValue(ev["error_code"])
		msgText := strings.TrimSpace(firstMapStr(ev, "message", "detail"))
		if errText != "" || codeText != "" || evType == "error" || evType == "system_error" {
			streamErr := newUpstreamImageError(firstNonEmpty(errText, msgText, codeText, "Upstream stream error"), errPol || codePol || isPolicyCode(msgText))
			if !requireText {
				return state, webSSEError(streamErr, ev)
			}
			return state, streamErr
		}
		mod := mapVal(ev["moderation_response"])
		when(mod["blocked"] == true || (evType == "moderation" && ev["blocked"] == true), func() { modBlocked = true }, func() {
			modMsg = cmp.Or(strings.TrimSpace(cmp.Or(firstMapStr(mod, "message"), firstMapStr(ev, "message"))), modMsg)
		})
		state.ToolInvoked = state.ToolInvoked || (evType == "server_ste_metadata" && mapVal(ev["metadata"])["tool_invoked"] == true)
		var msg M
		for _, cand := range []M{ev, mapVal(ev["v"])} {
			m := mapVal(cand["message"])
			author, meta, rec, ch := mapVal(m["author"]), mapVal(m["metadata"]), firstMapStr(m, "recipient"), firstMapStr(m, "channel")
			if m != nil && msg == nil && author["role"] == "assistant" && (meta["is_visually_hidden_from_conversation"] != true || ch == "final") && (rec == "" || rec == "all") && (ch == "" || ch == "final") {
				msg = m
			}
		}
		rawMsg := mapVal(ev["message"])
		when(rawMsg == nil, func() { rawMsg = mapVal(ev["input_message"]) })
		when(rawMsg == nil, func() { rawMsg = mapVal(mapVal(ev["v"])["message"]) })
		if (rawMsg != nil && messageRole(rawMsg) == "user") || evType == "input_message" {
			sawUser, fbText, fbID, nfActive, activeFinal = true, "", "", false, false
			nfBuf.Reset()
		} else if rawMsg != nil && (messageRole(rawMsg) == "assistant" || messageRole(rawMsg) == "tool") {
			each(messageGeneratedImageIDs(rawMsg), func(fid string) {
				when(!seenImgs[fid], func() { seenImgs[fid], state.ImageIDs = true, append(state.ImageIDs, fid) })
			})
			state.ToolInvoked = state.ToolInvoked || messageInvokesImageTool(rawMsg)
			if msgErr := structuredMessageError(rawMsg); msgErr != nil {
				if !requireText {
					return state, webSSEError(msgErr, rawMsg)
				}
				return state, msgErr
			}
			if nfActive = msg == nil && !requireText; msg == nil {
				activeFinal = false
				when(nfActive, func() { nfPath = "/message/content/parts/0"; nfBuf.Reset(); nfBuf.WriteString(messageText(rawMsg)) }, func() {
					n := strings.TrimSpace(nfBuf.String())
					when(IsContentPolicyMessage(n), func() { commPol = n })
				})
			}
		} else if !requireText && nfActive {
			_ = applyPatchBuilder(ev, &nfBuf, &nfPath, nil)
			curNF := strings.TrimSpace(nfBuf.String())
			state.ToolInvoked = state.ToolInvoked || isToolCallParamsJSON(curNF)
			when(IsContentPolicyMessage(curNF), func() { commPol = curNF })
		}
		if msg != nil {
			chans[fmt.Sprint(msg["channel"])] = true
			id, status := firstMapStr(msg, "id"), firstMapStr(msg, "status")
			if !started && (msg["end_turn"] == true || strings.HasPrefix(status, "finished")) {
				when((!requireText || sawUser) && messageText(msg) != "", func() { fbText, fbID = messageText(msg), id })
				continue
			}
			if activeFinal && state.MessageID != "" && id != "" && id != state.MessageID {
				continue
			}
			started, activeFinal, lastPath, fbText, fbID, state.MessageID = true, true, "/message/content/parts/0", "", "", cmp.Or(id, state.MessageID)
			if val := messageText(msg); val != "" {
				if err := replaceBuilder(&buf, val, delta); err != nil {
					return state, err
				}
			}
		} else if activeFinal {
			if err := applyPatchBuilder(ev, &buf, &lastPath, delta); err != nil {
				return state, err
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return state, err
	}
	if !started && buf.Len() == 0 && fbText != "" {
		buf.WriteString(fbText)
		state.MessageID = cmp.Or(state.MessageID, fbID)
		if err := emitStr(delta, fbText); err != nil {
			return state, err
		}
	}
	finalText := buf.String()
	state.ToolInvoked = state.ToolInvoked || (!requireText && isToolCallParamsJSON(finalText))
	if modBlocked {
		state.Text = firstNonEmpty(finalText, commPol, modMsg, iff(requireText, "Request was rejected by upstream content policy", "Image generation was rejected by upstream content policy"))
		return state, newUpstreamImageError(state.Text, true)
	}
	if !requireText && len(state.ImageIDs) == 0 && finalText == "" && commPol != "" {
		finalText = commPol
		if err := emitStr(delta, commPol); err != nil {
			state.Text = finalText
			return state, err
		}
	}
	state.Text = finalText
	var emptyErr error
	when(finalText == "" && requireText, func() {
		emptyErr = fmt.Errorf("ChatGPT SSE completed without assistant text: conversation_id=%s, events=%v, assistant_channels=%v", cmp.Or(state.ConversationID, "unknown"), evCounts, chans)
	})
	return state, emptyErr
}
func applyPatchBuilder(event M, buf *strings.Builder, lastPath *string, onAppend strCB) (err error) {
	p, hasP := event["p"].(string)
	if hasP {
		*lastPath = p
		if p != "/message/content/parts/0" {
			return nil
		}
		val, _ := event["v"].(string)
		return lazy(event["o"] == "replace", func() error { return replaceBuilder(buf, val, onAppend) }, lazy(event["o"] != "replace", func() error { buf.WriteString(val); return emitStr(onAppend, val) }, nil))
	}
	val, ok := event["v"].(string)
	return config.Lazy1(ok && event["o"] == nil && *lastPath == "/message/content/parts/0", func() error { buf.WriteString(val); return emitStr(onAppend, val) }, func() error {
		vals, _ := event["v"].([]any)
		each(vals, func(raw any) {
			op := mapVal(raw)
			when(err == nil && op != nil, func() { err = applyPatchBuilder(op, buf, lastPath, onAppend) })
		})
		return err
	})
}
func imageMetadata(data []byte) (int, int, string, error) {
	cfg, format, err := image.DecodeConfig(bytes.NewReader(data))
	return cfg.Width, cfg.Height, "image/" + iff(format == "jpg", "jpeg", format), err
}
func firstMapStr(m M, keys ...string) string {
	for _, k := range keys {
		s, ok := m[k].(string)
		if ok && s != "" {
			return s
		}
	}
	return ""
}
func messageText(m M) string {
	content := mapVal(m["content"])
	parts, _ := content["parts"].([]any)
	var sb strings.Builder
	each(parts, func(p any) { t, ok := p.(string); when(ok, func() { sb.WriteString(t) }) })
	return cmp.Or(sb.String(), firstMapStr(content, "text"))
}
func isPolicyCode(value string) bool {
	low := strings.ToLower(strings.TrimSpace(value))
	return low != "" && low != "<nil>" && slices.ContainsFunc([]string{"content_policy", "safety_policy", "policy_violation", "moderation", "content_filter", "safety_system", "guardrail"}, func(tok string) bool { return strings.Contains(low, tok) })
}
func errorStringField(value M, keys ...string) string {
	for _, key := range keys {
		if text, ok := value[key].(string); ok && strings.TrimSpace(text) != "" {
			return strings.TrimSpace(text)
		}
	}
	return ""
}
func webSSEError(err *ImageGenerationError, event M) error {
	if err.PolicyViolation {
		return err
	}
	metadata := mapVal(event["metadata"])
	var details []string
	for _, value := range []M{event, metadata} {
		if value == nil {
			continue
		}
		nested := mapVal(value["error"])
		for _, field := range []string{
			errorStringField(value, "error_code", "code"),
			errorStringField(value, "error"),
			errorStringField(nested, "code", "error_code", "reason", "type"),
			errorStringField(value, "message", "detail"),
			errorStringField(nested, "message", "detail"),
		} {
			if field != "" && field != err.Message {
				details = append(details, field)
			}
		}
	}
	if len(details) > 0 {
		return fmt.Errorf("ChatGPT SSE upstream error: %s: %w", strings.Join(details, " "), err)
	}
	return fmt.Errorf("ChatGPT SSE upstream error: %w", err)
}
func extractErrorValue(raw any) (string, bool) {
	switch v := raw.(type) {
	case nil, bool:
		return "", false
	case []any:
		if len(v) == 0 {
			return "", false
		}
	case M:
		if len(v) == 0 {
			return "", false
		}
		t := strings.TrimSpace(firstMapStr(v, "message", "detail", "code"))
		when(t == "", func() { b, _ := json.Marshal(v); t = string(b) })
		return t, isPolicyCode(fmt.Sprint(v["code"])+" "+fmt.Sprint(v["type"])) || IsContentPolicyMessage(t)
	}
	t := strings.TrimSpace(fmt.Sprint(raw))
	return t, isPolicyCode(t) || IsContentPolicyMessage(t)
}
func isImageToolMessage(m M) bool {
	author, meta := mapVal(m["author"]), mapVal(m["metadata"])
	name := firstMapStr(author, "name")
	return author["role"] == "tool" || meta["image_gen_async"] == true || meta["async_task_type"] == "image_gen" || strings.HasPrefix(name, "t2uay3k") || name == "image_gen"
}
func messageInvokesImageTool(m M) bool {
	rec := firstMapStr(m, "recipient")
	return isImageToolMessage(m) || rec == "image_gen" || strings.HasPrefix(rec, "t2uay3k") || strings.Contains(rec, "image_gen") || isToolCallParamsJSON(messageText(m))
}
func messageGeneratedImageIDs(m M) (out []string) {
	parts, _ := mapVal(m["content"])["parts"].([]any)
	for _, raw := range parts {
		var p, gen, fid, _v0, _v1 = M(nil), any(nil), "", "", false
		config.Steps(func() { p = mapVal(raw); gen = mapVal(p["metadata"])["generation"] }, func() { _v0 = strings.TrimPrefix(firstMapStr(p, "asset_pointer"), "sediment://") }, func() { fid = strings.TrimPrefix(_v0, "file-service://") }, func() { _v1 = isImageToolMessage(m) && p["content_type"] == "image_asset_pointer" && gen != nil }, func() { when(_v1, func() { _v1 = gen != false }); when(_v1, func() { _v1 = fid != "" }) }, func() { when(_v1, func() { out = append(out, fid) }) })
	}
	return out
}
func structuredMessageError(m M) *ImageGenerationError {
	var metaErr, metaPol, codeErr, codePol, msgErr, msgPol, stErr, ctErr, text, fd = "", false, "", false, "", false, false, false, "", M(nil)
	st, meta, ctype := strings.ToLower(strings.TrimSpace(firstMapStr(m, "status"))), mapVal(m["metadata"]), strings.ToLower(strings.TrimSpace(firstMapStr(mapVal(m["content"]), "content_type")))
	config.Steps(func() { metaErr, metaPol = extractErrorValue(meta["error"]) }, func() { codeErr, codePol = extractErrorValue(meta["error_code"]) }, func() { msgErr, msgPol = extractErrorValue(m["error"]) }, func() { stErr = st == "error" || st == "failed" || st == "cancelled" }, func() { ctErr = ctype == "system_error" || ctype == "error" }, func() { text = strings.TrimSpace(messageText(m)) })
	return config.Lazy1((meta["is_error"] != true && metaErr == "" && codeErr == "" && msgErr == "" && !stErr && !ctErr) || (text != "" && isToolCallParamsJSON(text) && !stErr && !ctErr), func() *ImageGenerationError { return nil }, func() *ImageGenerationError {
		fd = mapVal(meta["finish_details"])
		return newUpstreamImageError(firstNonEmpty(text, metaErr, msgErr, codeErr, "Upstream message returned error"), metaPol || codePol || msgPol || (fd != nil && (isPolicyCode(fmt.Sprint(fd["type"])) || isPolicyCode(fmt.Sprint(fd["reason"])))))
	})
}
func firstNonEmpty(values ...string) string {
	for _, v := range values {
		t := strings.TrimSpace(v)
		if t != "" {
			return t
		}
	}
	return ""
}
func NewCodexAPI(tok, baseurl, ap string, p ClientProvider) *CodexAPI {
	return &CodexAPI{token: tok, baseurl: cmp.Or(baseurl, CodexBaseURL), accountProxy: ap, proxy: p}
}
func (c *CodexAPI) WithAccountID(id string) *CodexAPI { c.accountID = id; return c }
func (c *CodexAPI) ImageInput(prompt string, images []string) []M {
	imgs := config.MapTo(images, func(img string) M {
		mt := iff(strings.HasPrefix(img, "/9j/"), "image/jpeg", iff(strings.HasPrefix(img, "UklGR"), "image/webp", iff(strings.HasPrefix(img, "R0lGOD"), "image/gif", "image/png")))
		return M{"type": "input_image", "image_url": iff(strings.HasPrefix(img, "data:image/"), img, "data:"+mt+";base64,"+img)}
	})
	return []M{{"role": "user", "content": append([]M{{"type": "input_text", "text": prompt}}, imgs...)}}
}
func (c *CodexAPI) StartImageGen(ctx Ctx, prompt, model, imageModel string, images []string, size, quality string) (out []byte, err error) {
	var hdr, r, _v1, _v2, _v3 = MS(nil), (*http.Response)(nil), "", (*bytes.Reader)(nil), ""
	data, _ := json.Marshal(M{"model": model, "instructions": "Use the image_generation tool to create exactly one image for the user's request. Return the generated image result.", "store": false, "input": c.ImageInput(prompt, images), "tools": []M{{"type": "image_generation", "model": imageModel, "action": iff(len(images) > 0, "edit", "generate"), "size": size, "quality": quality, "output_format": "png"}}, "tool_choice": MS{"type": "image_generation"}, "parallel_tool_calls": false, "stream": true})
	config.Steps(func() { hdr = MS{}; hdr["Authorization"] = "Bearer " + c.token }, func() { hdr["Content-Type"] = "application/json"; hdr["OpenAI-Beta"] = "responses=experimental" }, func() { hdr["originator"] = "codex_cli_rs"; hdr["session_id"] = uuid.NewString() }, func() { hdr["User-Agent"] = codexUserAgent; hdr["Accept"] = "text/event-stream" }, func() { setIf(hdr, "ChatGPT-Account-ID", c.accountID, c.accountID != ""); _v1 = c.accountProxy }, func() { _v2 = bytes.NewReader(data); _v3 = "/backend-api/codex/responses" }, func() { r, err = doTLS(ctx, c.proxy, _v1, false, 1200, "POST", c.baseurl, _v2, hdr, _v3, false) }, func() { run(&err, func() { defer r.Body.Close(); out, err = c.ReadImage(r.Body) }) })
	return out, err
}
func (c *CodexAPI) ReadImage(reader io.Reader) ([]byte, error) {
	var bufPtr, sc, textOut = (*[]byte)(nil), (*bufio.Scanner)(nil), strings.Builder{}
	bufPtr = sseBufPool.Get().(*[]byte)
	defer sseBufPool.Put(bufPtr)
	config.Steps(func() { sc = bufio.NewScanner(reader); sc.Buffer(*bufPtr, 64*1024*1024) })
	for sc.Scan() {
		var raw, ok, ev, evType, item, resp = ([]byte)(nil), false, M(nil), "", M(nil), M(nil)
		config.Steps(func() { raw, ok = bytes.CutPrefix(bytes.TrimSpace(sc.Bytes()), []byte("data:")) }, func() { raw = bytes.TrimSpace(raw) })
		if !ok || len(raw) == 0 {
			continue
		}
		if bytes.Equal(raw, []byte("[DONE]")) {
			break
		}
		if json.Unmarshal(raw, &ev) != nil {
			continue
		}
		if errText, pol := extractErrorValue(ev["error"]); errText != "" {
			return nil, newCodexImageError(errText, pol, ev)
		}
		evType, item, resp = firstMapStr(ev, "type"), mapVal(ev["item"]), mapVal(ev["response"])
		if strings.Contains(evType, "error") {
			reason, pol := codexReadableError(ev)
			return nil, newCodexImageError(firstNonEmpty(reason, evType), pol || isPolicyCode(evType), ev)
		}
		if (evType) == ("response.output_text.delta") {
			textOut.WriteString(firstMapStr(ev, "delta"))
		} else if (evType) == ("response.image_generation_call.failed") {
			reason, pol := codexReadableError(ev)
			return nil, cmp.Or(codexItemError(item, ev), newCodexImageError(firstNonEmpty(reason, "image generation call failed"), pol, ev))
		} else if (evType) == ("response.output_item.done") {
			d, ok := decodeCodexImageItem(item)
			if ok {
				return d, nil
			}
			err := codexItemError(item, nil)
			if err != nil {
				return nil, err
			}
			t := codexMessageItemText(item)
			when(t != "" && textOut.Len() == 0, func() { textOut.WriteString(t) })
		} else if (evType) == ("response.failed") || (evType) == ("response.cancelled") || (evType) == ("response.incomplete") {
			if resp == nil {
				resp = ev
			}
			if evType == "response.incomplete" {
				out, _ := resp["output"].([]any)
				for _, rawItem := range out {
					if d, ok := decodeCodexImageItem(mapVal(rawItem)); ok {
						return d, nil
					}
				}
			}
			return nil, codexResponseFailure(resp, textOut.String(), evType)
		} else if (evType) == ("response.completed") {
			out, _ := resp["output"].([]any)
			refusal := ""
			for _, rawItem := range out {
				it := mapVal(rawItem)
				d, ok := decodeCodexImageItem(it)
				if ok {
					return d, nil
				}
				err := codexItemError(it, nil)
				if err != nil {
					return nil, err
				}
				refusal = cmp.Or(codexMessageItemText(it), refusal)
			}
			return nil, codexResponseFailure(resp, firstNonEmpty(refusal, textOut.String()), evType)
		}
	}
	t := strings.TrimSpace(textOut.String())
	return nil, cmp.Or(sc.Err(), iff(t != "", error(newCodexImageError(t, false, nil)), errors.New("No image result found in response")))
}
func parseCodexStreamError(value M) *CodexStreamError {
	for _, key := range []string{"error", "incomplete_details", "status_details"} {
		if nested, ok := value[key].(M); ok && len(nested) != 0 {
			return parseCodexStreamError(nested)
		}
	}
	resetsAt, _ := value["resets_at"].(float64)
	resetsIn, _ := value["resets_in_seconds"].(float64)
	if resetsIn == 0 {
		resetsIn, _ = value["clears_in"].(float64)
	}
	return &CodexStreamError{
		Code:            errorStringField(value, "code", "reason", "type"),
		Message:         errorStringField(value, "message", "detail"),
		ResetsAt:        int64(resetsAt),
		ResetsInSeconds: int(resetsIn),
	}
}
func newCodexImageError(reason string, pol bool, fields M) *ImageGenerationError {
	reason = strings.TrimSpace(reason)
	streamErr := parseCodexStreamError(fields)
	streamErr.Message = firstNonEmpty(streamErr.Message, reason)
	pol = pol || isPolicyCode(streamErr.Code) || IsContentPolicyMessage(reason)
	reason = cmp.Or(reason, "Codex 图片生成失败")
	when(!strings.HasPrefix(reason, "Codex 图片生成失败") && !pol, func() { reason = "Codex 图片生成失败: " + reason })
	return &ImageGenerationError{Message: reason, PolicyViolation: pol, cause: streamErr}
}
func codexItemError(item, fallback M) *ImageGenerationError {
	if errText, pol := extractErrorValue(mapVal(item)["error"]); errText != "" {
		return newCodexImageError(errText, pol, item)
	}
	kind := firstMapStr(item, "type")
	st := strings.ToLower(strings.TrimSpace(firstMapStr(item, "status")))
	if (kind == "image_generation_call" || kind == "image_generation") && (st == "failed" || st == "cancelled" || st == "incomplete") {
		reason, pol := codexReadableError(item)
		r := firstNonEmpty(reason, "image generation call "+st)
		return newCodexImageError(r, pol || isPolicyCode(r), item)
	}
	reason, pol := codexReadableError(fallback)
	return iff(reason != "", newCodexImageError(reason, pol, fallback), nil)
}
func codexReadableError(v M) (string, bool) {
	return config.Lazy2(v == nil, func() (string, bool) { return "", false }, func() (string, bool) {
		if errText, pol := extractErrorValue(v["error"]); errText != "" {
			return errText, pol
		}
		code, t := firstMapStr(v, "code"), strings.TrimSpace(firstMapStr(v, "message", "detail"))
		pol := isPolicyCode(code)
		return config.Lazy2(t != "", func() (string, bool) { return t, pol || IsContentPolicyMessage(t) }, func() (string, bool) {
			for _, nk := range []string{"incomplete_details", "status_details"} {
				d := mapVal(v[nk])
				if d != nil {
					errText, np := extractErrorValue(d["error"])
					if errText != "" {
						return errText, pol || np
					}
					dt := strings.TrimSpace(firstMapStr(d, "message", "reason"))
					if dt != "" {
						return dt, pol || isPolicyCode(dt) || IsContentPolicyMessage(dt)
					}
				}
			}
			return strings.TrimSpace(code), pol
		})
	})
}
func codexMessageItemText(item M) string {
	contents, _ := item["content"].([]any)
	var out strings.Builder
	when(item["type"] == "message", func() { each(contents, func(raw any) { out.WriteString(firstMapStr(mapVal(raw), "text", "refusal")) }) })
	return strings.TrimSpace(out.String())
}
func codexResponseFailure(resp M, fallbackText, evType string) *ImageGenerationError {
	if resp != nil {
		if errText, pol := extractErrorValue(resp["error"]); errText != "" {
			return newCodexImageError(errText, pol, resp)
		}
		if details := mapVal(resp["incomplete_details"]); details != nil {
			if reason := strings.TrimSpace(firstMapStr(details, "reason")); reason != "" {
				return newCodexImageError(firstNonEmpty(fallbackText, "response incomplete ("+reason+")"), isPolicyCode(reason) || IsContentPolicyMessage(fallbackText), details)
			}
		}
		if reason, pol := codexReadableError(resp); reason != "" {
			return newCodexImageError(reason, pol, resp)
		}
	}
	fb := firstNonEmpty(fallbackText, iff(evType == "response.completed", "No image result found in response", "upstream "+evType))
	return newCodexImageError(fb, false, resp)
}
func decodeCodexImageItem(item M) ([]byte, bool) {
	return config.Lazy2(item == nil || (item["type"] != "image_generation_call" && item["type"] != "image_generation"), func() ([]byte, bool) { return nil, false }, func() ([]byte, bool) {
		res := firstMapStr(item, "result")
		data, err := base64.StdEncoding.DecodeString(res)
		return data, res != "" && err == nil && len(data) > 0
	})
}
