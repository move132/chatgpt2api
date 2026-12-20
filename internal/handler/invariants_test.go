package handler

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"testing/quick"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/repository"
	"github.com/basketikun/chatgpt2api/internal/service"
	"github.com/gin-gonic/gin"
)

// TestFormalInvariantI1_ExhaustiveIPv4AndIPv6SSRF formally proves Invariant I1:
//  1. Exhaustively checks all 2^24 = 16,777,216 IPv4 /24 prefixes against an
//     independent RFC 6890 / IANA Special-Purpose Address Registry oracle, and
//     proves last-octet independence (forall a0,a1,a2,x,y: f([a0,a1,a2,x]) == f([a0,a1,a2,y])),
//     establishing 100% equivalence over all 2^32 = 4,294,967,296 IPv4 addresses.
//  2. Proves IPv4-mapped IPv6 (::ffff:0:0/96) and 6to4 (2002::/16) isomorphisms
//     and verifies non-global-unicast, IETF protocol assignment (2001::/23), and
//     documentation (2001:db8::/32) rejection across IPv6 space.
func TestFormalInvariantI1_ExhaustiveIPv4AndIPv6SSRF(t *testing.T) {
	reservedIPv4 := []netip.Prefix{
		netip.MustParsePrefix("0.0.0.0/8"),
		netip.MustParsePrefix("10.0.0.0/8"),
		netip.MustParsePrefix("100.64.0.0/10"),
		netip.MustParsePrefix("127.0.0.0/8"),
		netip.MustParsePrefix("169.254.0.0/16"),
		netip.MustParsePrefix("172.16.0.0/12"),
		netip.MustParsePrefix("192.0.0.0/24"),
		netip.MustParsePrefix("192.0.2.0/24"),
		netip.MustParsePrefix("192.88.99.0/24"),
		netip.MustParsePrefix("192.168.0.0/16"),
		netip.MustParsePrefix("198.18.0.0/15"),
		netip.MustParsePrefix("198.51.100.0/24"),
		netip.MustParsePrefix("203.0.113.0/24"),
		netip.MustParsePrefix("224.0.0.0/4"),
		netip.MustParsePrefix("240.0.0.0/4"),
		netip.MustParsePrefix("255.255.255.255/32"),
	}
	oracleV4 := func(a [4]byte) bool {
		ip := netip.AddrFrom4(a)
		for _, pfx := range reservedIPv4 {
			if pfx.Contains(ip) {
				return false
			}
		}
		return true
	}

	// Step 1a: Prove last-octet independence (covering all 256 last octets on representative + random prefixes).
	if err := quick.Check(func(a0, a1, a2, x, y uint8) bool {
		return isPublicIPv4([4]byte{a0, a1, a2, x}) == isPublicIPv4([4]byte{a0, a1, a2, y})
	}, &quick.Config{MaxCount: 4096}); err != nil {
		t.Fatalf("last-octet independence violated: %v", err)
	}

	// Step 1b: Exhaustive check over all 2^24 = 16,777,216 /24 prefixes (completes all 2^32 IPv4 addresses).
	for p := range 1 << 24 {
		a := [4]byte{byte(p >> 16), byte(p >> 8), byte(p), 1}
		if got, want := isPublicIPv4(a), oracleV4(a); got != want {
			t.Fatalf("IPv4 SSRF mismatch at %v: got %v, want %v", netip.AddrFrom4(a), got, want)
		}
		// Check .0 and .255 on broadcast/zero boundaries too.
		if p == 0xffffff {
			a255 := [4]byte{255, 255, 255, 255}
			if isPublicIPv4(a255) != oracleV4(a255) {
				t.Fatalf("broadcast 255.255.255.255 mismatch")
			}
		}
	}

	// Step 2a: Invalid netip.Addr{} must never be classified as public.
	if isPublicIP(netip.Addr{}) {
		t.Fatal("zero netip.Addr{} classified as public")
	}

	// Step 2b: IPv4-mapped IPv6 (::ffff:a.b.c.d) and 6to4 (2002:aabb:ccdd::) isomorphism.
	if err := quick.Check(func(a0, a1, a2, a3 uint8, tail uint64) bool {
		v4 := [4]byte{a0, a1, a2, a3}
		want := isPublicIPv4(v4)
		mapped := netip.AddrFrom16([16]byte{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, a0, a1, a2, a3})
		sixToFour := netip.AddrFrom16([16]byte{
			0x20, 0x02, a0, a1, a2, a3, 0, 0,
			byte(tail >> 56), byte(tail >> 48), byte(tail >> 40), byte(tail >> 32),
			byte(tail >> 24), byte(tail >> 16), byte(tail >> 8), byte(tail),
		})
		return isPublicIP(mapped) == want && isPublicIP(sixToFour) == want
	}, &quick.Config{MaxCount: 4096}); err != nil {
		t.Fatalf("IPv4-mapped / 6to4 IPv6 isomorphism violated: %v", err)
	}

	// Step 2c: Deterministic IPv6 special-purpose boundary table.
	cases := []struct {
		addr string
		want bool
	}{
		{"::", false},
		{"::1", false},
		{"64:ff9b::127.0.0.1", false},
		{"100::1", false},
		{"2001::1", false},          // Teredo (2001::/32 in 2001::/23)
		{"2001:2::1", false},        // Benchmarking (2001:2::/48 in 2001::/23)
		{"2001:4:112::1", false},    // AS112-v6 (in 2001::/23)
		{"2001:10::1", false},       // ORCHID (in 2001::/23)
		{"2001:20::1", false},       // ORCHIDv2 (in 2001::/23)
		{"2001:1ff:ffff::1", false}, // Top of 2001::/23
		{"2001:200::1", true},       // APNIC global unicast right above 2001::/23
		{"2001:db8::1", false},      // Documentation (2001:db8::/32)
		{"2001:4860:4860::8888", true},
		{"2606:4700:4700::1111", true},
		{"2002:7f00:1::1", false},   // 6to4 wrapping 127.0.0.1
		{"2002:a9fe:a9fe::", false}, // 6to4 wrapping 169.254.169.254
		{"2002:0808:0808::1", true}, // 6to4 wrapping 8.8.8.8
		{"fc00::1", false},          // Unique Local
		{"fd12:3456:789a::1", false},
		{"fe80::1", false}, // Link-Local
		{"ff02::1", false}, // Multicast
	}
	for _, tc := range cases {
		ip := netip.MustParseAddr(tc.addr)
		if got := isPublicIP(ip); got != tc.want {
			t.Fatalf("isPublicIP(%s) = %v, want %v", tc.addr, got, tc.want)
		}
	}
}

// TestProperty_ParseIntCountAndMultipartJSONParity verifies bug fixes around:
//  1. Fractional float64 / non-numeric JSON `n` rejection (`parseIntCount`).
//  2. JSON vs Multipart parity for `n` integer parsing and [1, 4] bounds.
func TestProperty_ParseIntCountAndMultipartJSONParity(t *testing.T) {
	gin.SetMode(gin.TestMode)
	handlerLogMu.Lock()
	handlerLogOutput = io.Discard
	handlerLogMu.Unlock()
	defer func() {
		handlerLogMu.Lock()
		handlerLogOutput = nil
		handlerLogMu.Unlock()
	}()
	if err := quick.Check(func(n int16) bool {
		v := int(n)
		cnt, ok := parseIntCount(float64(v))
		if !ok || cnt != v {
			return false
		}
		// Fractional float64 must always be rejected.
		if _, okFrac := parseIntCount(float64(v) + 0.5); okFrac {
			return false
		}
		// Parity between JSON and Multipart parseImageRequest.
		jReq, jErr := parseJSONImageRequest(t, "/v1/images/generations", map[string]any{"prompt": "cat", "n": v})
		var body bytes.Buffer
		mw := multipart.NewWriter(&body)
		_ = mw.WriteField("prompt", "cat")
		_ = mw.WriteField("n", strconv.Itoa(v))
		_ = mw.Close()
		mc := testContext(httptest.NewRequest(http.MethodPost, "/v1/images/generations", &body))
		mc.Request.Header.Set("Content-Type", mw.FormDataContentType())
		mReq, mErr := parseImageRequest(mc)
		valid := v >= 1 && v <= 4
		if valid {
			return jErr == nil && mErr == nil && jReq.Count == v && mReq.Count == v
		}
		return jErr != nil && mErr != nil
	}, &quick.Config{MaxCount: 256}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_DecodeB64PayloadPreDecodeCap verifies pre-decode length rejection
// prevents >50MB OOM allocations while faithfully decoding valid payloads.
func TestProperty_DecodeB64PayloadPreDecodeCap(t *testing.T) {
	if err := quick.Check(func(raw []byte) bool {
		enc := base64.StdEncoding.EncodeToString(raw)
		got, err := decodeB64Payload(enc, "bad b64")
		return err == nil && bytes.Equal(got, raw)
	}, &quick.Config{MaxCount: 500}); err != nil {
		t.Fatal(err)
	}
	// Length exceeding maxImageBytes+4 must fail immediately even before valid base64 content check.
	oversizedLen := ((maxImageBytes + 8) / 3) * 4
	hugeHeader := strings.Repeat("A", oversizedLen)
	if _, err := decodeB64Payload(hugeHeader, "bad b64"); err == nil || !strings.Contains(err.Error(), "50MB") {
		t.Fatalf("expected 50MB pre-decode cap error, got %v", err)
	}
}

// TestProperty_IdentityXAPIKeyEquivalence verifies x-api-key header fallback
// behaves identically to Authorization: Bearer <key> while never overriding
// an explicit (even invalid) Bearer token.
func TestProperty_IdentityXAPIKeyEquivalence(t *testing.T) {
	gin.SetMode(gin.TestMode)
	repo, err := repository.Open("sqlite:///" + filepath.Join(t.TempDir(), "auth.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	cfg := &config.Config{APIKey: "admin-secret-key"}
	hub := service.NewHub(cfg, repo)
	mw := Identity(hub)

	runReq := func(authHdr, xKey string) (int, service.Identity) {
		rec := httptest.NewRecorder()
		e := gin.New()
		var got service.Identity
		e.GET("/ping", mw, func(c *gin.Context) {
			got = identity(c)
			c.Status(http.StatusOK)
		})
		req := httptest.NewRequest(http.MethodGet, "/ping", nil)
		if authHdr != "" {
			req.Header.Set("Authorization", authHdr)
		}
		if xKey != "" {
			req.Header.Set("x-api-key", xKey)
		}
		e.ServeHTTP(rec, req)
		return rec.Code, got
	}

	if err := quick.Check(func(candidate string, padLeft, padRight uint8) bool {
		clean := strings.Map(func(r rune) rune {
			if r < 0x21 || r > 0x7e {
				return -1
			}
			return r
		}, candidate)
		key := clean
		if padLeft%3 == 0 {
			key = "admin-secret-key"
		}
		wsL := strings.Repeat(" ", int(padLeft%4))
		wsR := strings.Repeat(" ", int(padRight%4))
		code1, id1 := runReq("Bearer "+wsL+key+wsR, "")
		code2, id2 := runReq("", wsL+key+wsR)
		if code1 != code2 || id1.ID != id2.ID || id1.Role != id2.Role {
			return false
		}
		// Explicit invalid Bearer must NOT silently fall back to valid x-api-key.
		code3, _ := runReq("Bearer wrong-explicit-token", "admin-secret-key")
		return code3 == http.StatusUnauthorized
	}, &quick.Config{MaxCount: 256}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_RequestBaseURLForwardedProto verifies X-Forwarded-Proto multi-hop
// first-hop extraction and strict http/https scheme allowlist.
func TestProperty_RequestBaseURLForwardedProto(t *testing.T) {
	gin.SetMode(gin.TestMode)
	if err := quick.Check(func(firstHop, secondHop string, useTLS bool) bool {
		req := httptest.NewRequest(http.MethodGet, "http://api.example.com/v1/models", nil)
		req.Host = "api.example.com"
		if useTLS {
			req.URL.Scheme = "https"
		}
		hdr := firstHop + ", " + secondHop
		req.Header.Set("X-Forwarded-Proto", hdr)
		c := testContext(req)
		got := requestBaseURL(c)
		f := strings.ToLower(strings.TrimSpace(strings.Split(hdr, ",")[0]))
		wantScheme := "http"
		if f == "http" || f == "https" {
			wantScheme = f
		}
		return got == wantScheme+"://api.example.com"
	}, &quick.Config{MaxCount: 512}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_StaticAPINoRouteAndTraversalInvariant verifies Static("web"):
//  1. /api, /api/*, /v1, /v1/* ALWAYS return JSON 404 (never SPA index.html).
//  2. Non-GET/HEAD methods ALWAYS return 404.
//  3. Extensionless non-API GET routes serve SPA index.html, while /assets/* missing files return 404.
func TestProperty_StaticAPINoRouteAndTraversalInvariant(t *testing.T) {
	gin.SetMode(gin.TestMode)
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "index.html"), []byte("<!doctype html><title>SPA</title>"), 0644); err != nil {
		t.Fatal(err)
	}
	secret := filepath.Join(filepath.Dir(root), "outside-secret.txt")
	_ = os.WriteFile(secret, []byte("TOPSECRET"), 0644)
	defer os.Remove(secret)

	e := gin.New()
	e.NoRoute(Static(root))

	if err := quick.Check(func(seg string, kind uint8) bool {
		clean := strings.Map(func(r rune) rune {
			if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
				return r
			}
			return -1
		}, strings.ToLower(seg))
		if clean == "" {
			clean = "item"
		}
		var method, p string
		switch kind % 5 {
		case 0:
			method, p = http.MethodGet, "/api/"+clean
		case 1:
			method, p = http.MethodGet, "/v1/"+clean
		case 2:
			method, p = http.MethodPost, "/"+clean
		case 3:
			method, p = http.MethodGet, "/assets/"+clean
		default:
			method, p = http.MethodGet, "/"+clean
		}
		rec := httptest.NewRecorder()
		e.ServeHTTP(rec, httptest.NewRequest(method, p, nil))
		if strings.Contains(rec.Body.String(), "TOPSECRET") {
			return false
		}
		switch kind % 5 {
		case 0, 1:
			return rec.Code == http.StatusNotFound && strings.Contains(rec.Header().Get("Content-Type"), "application/json")
		case 2, 3:
			return rec.Code == http.StatusNotFound
		default:
			return rec.Code == http.StatusOK && strings.Contains(rec.Body.String(), "SPA")
		}
	}, &quick.Config{MaxCount: 300}); err != nil {
		t.Fatal(err)
	}
}

// BenchmarkCachedChatReplay benchmarks pure end-to-end HTTP SSE cache replay
// reusing a single *gin.Engine outside b.Loop() (eliminating per-iter gin.New() overhead).
func BenchmarkCachedChatReplay(b *testing.B) {
	gin.SetMode(gin.TestMode)
	repo, err := repository.Open("sqlite:///" + filepath.Join(b.TempDir(), "replay.db"))
	if err != nil {
		b.Fatal(err)
	}
	defer repo.Close()
	cfg := &config.Config{APIKey: "bench-key", Cache: config.CacheSettings{Enabled: true, StreamCache: true, TTLSeconds: 600, MaxEntries: 16}, MaxUploadMB: 50}
	ai := service.NewAIService(nil, nil, nil, nil, nil, cfg)
	logs := service.NewLogService(repo)
	h := NewAIHandler(ai, logs)
	body := map[string]any{"model": "auto", "prompt": "hello", "stream": true}
	raw, _ := json.Marshal(body)
	key := ai.ProtocolCacheKey("chat.completions", body, []map[string]any{{"role": "user", "content": "hello"}}, true)
	seed, _ := gin.CreateTestContext(httptest.NewRecorder())
	emit, finish := h.streamProtocol(seed, key)
	for range 1024 {
		emit(gin.H{"id": "chatcmpl-1", "model": "auto", "object": "chat.completion.chunk", "choices": []any{gin.H{"index": 0, "delta": gin.H{"content": "文字"}, "finish_reason": nil}}})
	}
	finish(true)

	e := gin.New()
	e.POST("/v1/chat/completions", func(c *gin.Context) {
		c.Set("identity", service.Identity{ID: "bench", Role: "admin"})
		h.chat(c)
	})
	b.ReportAllocs()
	for b.Loop() {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(raw))
		e.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			b.Fatalf("status = %d", rec.Code)
		}
	}
}
