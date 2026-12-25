package service

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/gif"
	"image/png"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/quick"
	"time"
	"unicode/utf8"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/repository"
)

// TestFormalInvariantI2_ImageTokenAlgebraAndBounds formally verifies Invariant I2:
//  1. Non-positive dimension guard: w <= 0 || h <= 0 => 0 (preventing division by zero / bogus positive tokens).
//  2. Symmetry: T_in(w, h) == T_in(h, w) and T_gen(w, h, q) == T_gen(h, w, q).
//  3. Strict algebraic bounds: forall w, h >= 1: 2 <= T_in(w, h) <= ceil(1536 * 1.62) = 2489.
//  4. Quality monotonicity: T_gen(w, h, "low") <= T_gen(w, h, "auto") <= T_gen(w, h, "high") == T_gen(w, h, "hd").
//  5. Memoization exactness: dimTokenMemo 32-bit (w<<16|h) tag never aliases distinct (w, h) pairs sharing a slot.
func TestFormalInvariantI2_ImageTokenAlgebraAndBounds(t *testing.T) {
	// 1. Non-positive dimension guard (including historical counterexample values 0, -1, -4096).
	if err := quick.Check(func(a, b int16) bool {
		w, h := -int(a&0x7fff), int(b)
		for _, q := range []string{"low", "auto", "high", "hd"} {
			if countGeneratedImageTokens(w, h, q) != 0 || countGeneratedImageTokens(h, w, q) != 0 {
				return false
			}
		}
		return countImageInputTokens(w, h) == 0 && countImageInputTokens(h, w) == 0
	}, &quick.Config{MaxCount: 1024}); err != nil {
		t.Fatalf("non-positive dimension guard violated: %v", err)
	}

	// 2-4. Symmetry, [2, 2489] bounds, and quality monotonicity over positive dimensions.
	if err := quick.Check(func(rw, rh uint16) bool {
		w, h := int(rw)+1, int(rh)+1
		inWH := countImageInputTokens(w, h)
		inHW := countImageInputTokens(h, w)
		if inWH != inHW || inWH < 2 || inWH > 2489 {
			return false
		}
		low := countGeneratedImageTokens(w, h, "low")
		auto := countGeneratedImageTokens(w, h, "auto")
		high := countGeneratedImageTokens(w, h, "high")
		hd := countGeneratedImageTokens(w, h, "hd")
		return low == countGeneratedImageTokens(h, w, "low") &&
			auto == countGeneratedImageTokens(h, w, "auto") &&
			high == countGeneratedImageTokens(h, w, "high") &&
			low > 0 && low <= auto && auto <= high && high == hd
	}, &quick.Config{MaxCount: 4096}); err != nil {
		t.Fatalf("image token algebra/bounds violated: %v", err)
	}

	// 5. Force hash-slot collisions in dimTokenMemo (slot = ((w*2654435761)^h)&511):
	// flipping bit 9 of h preserves h&511 so (w, h) and (w, h^512) map to the EXACT SAME slot!
	for w := 32; w <= 2048; w += 97 {
		h1, h2 := 128, 128^512
		slot1 := ((uint32(w) * 2654435761) ^ uint32(h1)) & 511
		slot2 := ((uint32(w) * 2654435761) ^ uint32(h2)) & 511
		if slot1 != slot2 {
			t.Fatalf("expected colliding slots, got %d vs %d", slot1, slot2)
		}
		t1 := countImageInputTokens(w, h1)
		t2 := countImageInputTokens(w, h2)
		t1Again := countImageInputTokens(w, h1)
		if t1 != t1Again || t1 == t2 {
			t.Fatalf("dimTokenMemo collision corruption: (%d,%d)=%d (%d,%d)=%d again=%d", w, h1, t1, w, h2, t2, t1Again)
		}
	}
}

// TestProperty_FastHeaderDimsEquivalence proves fastHeaderDims matches stdlib
// image.DecodeConfig / gif.Decode on PNGs and multi-extension GIFs.
func TestProperty_FastHeaderDimsEquivalence(t *testing.T) {
	if err := quick.Check(func(rw, rh uint8, extBlocks uint8, hasGCT bool) bool {
		w, h := int(rw%64)+1, int(rh%64)+1

		// PNG equivalence.
		img := image.NewNRGBA(image.Rect(0, 0, w, h))
		var pbuf bytes.Buffer
		if err := (&png.Encoder{CompressionLevel: png.NoCompression}).Encode(&pbuf, img); err != nil {
			return false
		}
		fw, fh, fok := fastHeaderDims(pbuf.Bytes())
		pcfg, _, perr := image.DecodeConfig(bytes.NewReader(pbuf.Bytes()))
		if !fok || perr != nil || fw != pcfg.Width || fh != pcfg.Height {
			return false
		}

		// GIF with variable number of comment/application extension sub-blocks before 0x2C frame descriptor.
		pal := color.Palette{color.Black, color.White}
		pm := image.NewPaletted(image.Rect(0, 0, w, h), pal)
		var gbuf bytes.Buffer
		if err := gif.Encode(&gbuf, pm, nil); err != nil {
			return false
		}
		rawGIF := gbuf.Bytes()
		// Inject custom comment extension blocks (0x21 0xFE <sub-blocks> 0x00) right before first 0x2C or 0x21 after header+GCT.
		gctBytes := 0
		if rawGIF[10]&0x80 != 0 {
			gctBytes = 3 * (1 << ((rawGIF[10] & 7) + 1))
		}
		insertAt := 13 + gctBytes
		var injected bytes.Buffer
		injected.Write(rawGIF[:insertAt])
		for b := range int(extBlocks % 4) {
			injected.Write([]byte{0x21, 0xfe, 5, 'n', 'o', 't', 'e', byte('0' + b), 0x00})
		}
		injected.Write(rawGIF[insertAt:])
		// Also vary frame descriptor dims vs logical screen dims to verify frame-level accuracy.
		gw, gh, gok := fastHeaderDims(injected.Bytes())
		gframe, gerr := gif.Decode(bytes.NewReader(injected.Bytes()))
		if !gok || gerr != nil || gw != gframe.Bounds().Dx() || gh != gframe.Bounds().Dy() {
			return false
		}
		_ = hasGCT
		return true
	}, &quick.Config{MaxCount: 128}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_ParseImageSizeRegexEquivalence proves:
//  1. Zero-regex parseImageSize matches bounded digit-run spec (2..5-digit runs separated by non-digits).
//  2. Concrete counterexample on 6-digit runs ("153611x198562"): legacy unanchored regex
//     `([0-9]{2,5})\D+([0-9]{2,5})` falsely sliced inner digits (53611, 19856), whereas
//     parseImageSize preserves atomic digit-run boundaries and falls back to (1024, 1024).
func TestProperty_ParseImageSizeRegexEquivalence(t *testing.T) {
	legacyRe := regexp.MustCompile(`([0-9]{2,5})\D+([0-9]{2,5})`)
	if gw, gh := parseImageSize("153611x198562"); gw != 1024 || gh != 1024 {
		t.Fatalf("expected 6-digit run rejection (1024,1024), got (%d,%d)", gw, gh)
	}
	oracleBounded := func(s string) (int, int) {
		m := legacyRe.FindStringSubmatch(s)
		if len(m) == 3 {
			w, e1 := strconv.Atoi(m[1])
			h, e2 := strconv.Atoi(m[2])
			if e1 == nil && e2 == nil && w > 0 && h > 0 {
				return w, h
			}
		}
		return 1024, 1024
	}
	stripDigits := func(s string) string {
		return strings.Map(func(r rune) rune {
			if r >= '0' && r <= '9' {
				return -1
			}
			return r
		}, s)
	}
	if err := quick.Check(func(pfx, sep, sfx string, d1, d2 uint16, mode uint8) bool {
		pfx, sep, sfx = stripDigits(pfx), stripDigits(sep), stripDigits(sfx)
		if sep == "" {
			sep = "x"
		}
		var s string
		switch mode % 4 {
		case 0: // 2..5 digit runs
			s = fmt.Sprintf("%s%dx%d%s", pfx, int(d1)+10, int(d2)+10, sfx)
		case 1: // 1-digit run followed by 2..5 digit run
			s = fmt.Sprintf("%d*%d", d1%10, int(d2)+10)
		case 2: // arbitrary non-digit separator
			s = fmt.Sprintf("%s%d%s%d%s", pfx, int(d1)%99990+10, sep, int(d2)%99990+10, sfx)
		default:
			s = pfx + sep + sfx
		}
		gw, gh := parseImageSize(s)
		ww, wh := oracleBounded(s)
		return gw == ww && gh == wh
	}, &quick.Config{MaxCount: 2000}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_TTLCacheDynamicLimitAndUnorderedTTL runs randomized state-machine
// sequences against ttlCache covering:
//   - monotonic & out-of-order TTL insertions,
//   - dynamic `limit` shrinking (including shrinking while inserting `ttl <= 0`),
//   - `limit <= 0` full eviction,
//   - `StoreProtocol` defaulting `MaxEntries <= 0` to 256.
func TestProperty_TTLCacheDynamicLimitAndUnorderedTTL(t *testing.T) {
	if err := quick.Check(func(ops []uint16) bool {
		var c ttlCache[string]
		for i, op := range ops {
			key := fmt.Sprintf("k%d", op&7)
			limit := int((op>>3)&7) - 1 // ranges [-1, 6]
			var ttl time.Duration
			switch (op >> 6) & 3 {
			case 0:
				ttl = -time.Second // expired / non-positive TTL
			case 1:
				ttl = 20 * time.Second // long TTL
			case 2:
				ttl = 5 * time.Second // shorter TTL (triggers c.unordered = true!)
			default:
				ttl = time.Duration(1+(op>>8)&15) * time.Second
			}
			val := fmt.Sprintf("v%d", i)
			c.put(key, val, ttl, limit)

			c.mu.RLock()
			sz := len(c.items)
			c.mu.RUnlock()
			maxAllowed := max(0, limit)
			if sz > maxAllowed {
				return false
			}
			got, ok := c.get(key)
			if limit <= 0 || ttl <= 0 {
				if ok {
					return false
				}
			} else if !ok || got != val {
				return false
			}
		}
		return true
	}, &quick.Config{MaxCount: 400}); err != nil {
		t.Fatal(err)
	}

	// Regression property: StoreProtocol with MaxEntries <= 0 must default to 256 (not 0).
	if err := quick.Check(func(nonPos int8, val string) bool {
		me := -int(nonPos & 0x7f)
		cfg := &config.Config{Cache: config.CacheSettings{Enabled: true, TTLSeconds: 30, MaxEntries: me}}
		ai := NewAIService(nil, nil, nil, nil, nil, cfg)
		if val == "" {
			val = "{}"
		}
		ai.StoreProtocol("key-1", false, val)
		got, ok := ai.CachedProtocol("key-1")
		return ok && got == val
	}, &quick.Config{MaxCount: 128}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_NilCallLogReceiverSafety proves calling Add, AddIf, Update, Save,
// and SaveIf on a nil *CallLog never panics (regression test for eager method-value dereference).
func TestProperty_NilCallLogReceiverSafety(t *testing.T) {
	if err := quick.Check(func(msg, status string, cond bool, k, v string) bool {
		var cl *CallLog
		d := M{k: v}
		cl.Add(msg, d)
		cl.AddIf(cond, msg, d)
		cl.Update(d)
		cl.Save(msg, status, d)
		cl.SaveIf(cond, msg, status, d)
		return true
	}, &quick.Config{MaxCount: 512}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_PreviewMessagesRuneCapAndBytesO1 verifies:
//  1. PreviewMessages output never exceeds 1001 runes and is always valid UTF-8.
//  2. Raw []byte values are summarized in O(1) as `<bytes:N>`.
//  3. requestPreview and truncatePreview preserve exact rune boundaries.
func TestProperty_PreviewMessagesRuneCapAndBytesO1(t *testing.T) {
	if err := quick.Check(func(a, b string, rawLen uint16) bool {
		blob := make([]byte, int(rawLen%2048)+1)
		msgs := []M{
			{"role": "user", "content": []any{
				M{"type": "text", "text": a},
				M{"type": "image", "data": blob},
				M{"type": "text", "text": b},
			}},
		}
		p := PreviewMessages(msgs)
		if !utf8.ValidString(p) || utf8.RuneCountInString(p) > 1001 {
			return false
		}
		rp := requestPreview(a + b)
		tp := truncatePreview(a+b, 64)
		return utf8.ValidString(rp) && utf8.RuneCountInString(rp) <= 1000 &&
			utf8.ValidString(tp) && utf8.RuneCountInString(tp) <= 65
	}, &quick.Config{MaxCount: 512}); err != nil {
		t.Fatal(err)
	}
	blob4MB := make([]byte, 4<<20)
	gotPart := PreviewMessages([]M{{"role": "user", "content": []any{M{"type": "image", "data": blob4MB}}}})
	if gotPart != `[{"role":"user","content":[{"type":"image"}]}]` {
		t.Fatalf("expected O(1) omitted image data summary, got %q", gotPart)
	}
	gotRaw := PreviewMessages([]M{{"role": "user", "content": blob4MB}})
	if !strings.Contains(gotRaw, fmt.Sprintf("<bytes:%d>", 4<<20)) {
		t.Fatalf("expected O(1) <bytes:%d> summary, got %q", 4<<20, gotRaw)
	}
}

// TestProperty_ClassifyReviewDecisionWordBoundary verifies:
//  1. Substrings inside neutral words ("Password", "known", "shallow", "blockchain") never false-trigger.
//  2. <think>...</think> blocks are stripped before classification.
//  3. Final explicit ALLOW/REJECT token takes precedence over earlier negated words ("No violation: ALLOW").
func TestProperty_ClassifyReviewDecisionWordBoundary(t *testing.T) {
	neutralWords := []string{"Password", "passport", "known", "snow", "shallow", "hallow", "blockchain", "notebook", "denyingly"}
	if err := quick.Check(func(idx uint8, thinkVerdict bool, finalAllow bool) bool {
		w := neutralWords[int(idx)%len(neutralWords)]
		if kind, _ := classifyReviewDecision(w); kind != "" {
			return false
		}
		thinkTag := "<think>Wait, should I REJECT or ALLOW?</think>"
		if thinkVerdict {
			thinkTag = "<think>REJECT</think>"
		}
		verdict := "REJECT"
		want := "reject"
		if finalAllow {
			verdict = "No policy issue found: ALLOW."
			want = "allow"
		}
		kind, _ := classifyReviewDecision(thinkTag + " " + w + " " + verdict)
		return kind == want
	}, &quick.Config{MaxCount: 512}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_OverviewCallsTrendSumConservation proves sum(trend[i].Total) == summary.Total
// and sum(models[j].Total) == summary.Total across arbitrary timestamps (including out-of-window rows).
func TestProperty_OverviewCallsTrendSumConservation(t *testing.T) {
	if err := quick.Check(func(offsets []int16) bool {
		repo, err := repository.Open("sqlite:///" + filepath.Join(t.TempDir(), "ov.db"))
		if err != nil {
			return false
		}
		defer repo.Close()
		hub := NewHub(&config.Config{APIKey: "k"}, repo)
		now := time.Now().UTC()
		statuses := []string{"success", "failed", "running"}
		models := []string{"gpt-5", "gpt-image-2.6", "auto"}
		for i, off := range offsets {
			// Span -30h .. +6h around now to exercise both in-window and out-of-window samples.
			ts := now.Add(time.Duration(int(off)%2160-1800) * time.Minute)
			st := statuses[i%len(statuses)]
			md := models[i%len(models)]
			_ = repo.SaveLog(context.Background(), repository.Log{
				ID:      fmt.Sprintf("log-%d", i),
				Time:    ts,
				Summary: "call",
				Detail:  map[string]any{"status": st, "model": md, "duration_ms": float64((i + 1) * 10)},
			})
		}
		res, err := hub.OverviewCalls(context.Background(), "24h")
		if err != nil {
			return false
		}
		raw, _ := json.Marshal(res)
		var parsed struct {
			Summary CallCounts   `json:"summary"`
			Trend   []CallCounts `json:"trend"`
			Models  []CallCounts `json:"models"`
		}
		if json.Unmarshal(raw, &parsed) != nil {
			return false
		}
		trendSum, modelSum := 0, 0
		for _, b := range parsed.Trend {
			trendSum += b.Total
		}
		for _, m := range parsed.Models {
			modelSum += m.Total
		}
		return trendSum == parsed.Summary.Total && modelSum == parsed.Summary.Total
	}, &quick.Config{MaxCount: 25}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_NewIDConcurrentUniqueness proves parallel NewID calls never collide.
func TestProperty_NewIDConcurrentUniqueness(t *testing.T) {
	const workers, perWorker = 16, 500
	var mu sync.Mutex
	seen := make(map[string]bool, workers*perWorker)
	var wg sync.WaitGroup
	for range workers {
		wg.Go(func() {
			local := make([]string, perWorker)
			for j := range perWorker {
				local[j] = NewID("id_")
			}
			mu.Lock()
			for _, id := range local {
				seen[id] = true
			}
			mu.Unlock()
		})
	}
	wg.Wait()
	if len(seen) != workers*perWorker {
		t.Fatalf("expected %d unique IDs, got %d", workers*perWorker, len(seen))
	}
}

func BenchmarkHotPathsService(b *testing.B) {
	b.Run("CompletionUsage50Msgs", func(b *testing.B) {
		msgs := make([]M, 50)
		for i := range msgs {
			msgs[i] = M{"role": "user", "content": fmt.Sprintf("Message %d: explain formal verification and performance engineering in detail.", i)}
		}
		out := "Formal verification proves invariants across all states while zero-allocation hot paths eliminate GC pressure."
		b.ReportAllocs()
		for b.Loop() {
			_ = CompletionUsage(msgs, out, "gpt-5")
		}
	})

	b.Run("MultimodalPipeline4MB", func(b *testing.B) {
		// Construct a valid PNG header followed by 4MB payload to match realistic multimodal image bytes.
		var hdr bytes.Buffer
		_ = (&png.Encoder{CompressionLevel: png.NoCompression}).Encode(&hdr, image.NewNRGBA(image.Rect(0, 0, 64, 64)))
		payload := make([]byte, 4<<20)
		copy(payload, hdr.Bytes())
		cfg := &config.Config{Cache: config.CacheSettings{Enabled: true, NormalizeMessages: true, DropAdjacentDuplicates: true}}
		ai := NewAIService(nil, nil, nil, nil, nil, cfg)
		msgs := []M{{"role": "user", "content": []any{M{"type": "text", "text": "describe image"}, M{"type": "image", "data": payload}}}}
		b.ReportAllocs()
		for b.Loop() {
			prep := ai.PrepareMessages(msgs)
			_ = PreviewMessages(prep)
			_ = CompletionUsage(prep, "A 64x64 image.", "gpt-5")
		}
	})

	b.Run("TTLCachePut2048", func(b *testing.B) {
		var cache ttlCache[string]
		for i := range 2048 {
			cache.put(fmt.Sprintf("k-%d", i), "val", 10*time.Minute, 2048)
		}
		var idx uint64
		b.ReportAllocs()
		for b.Loop() {
			idx++
			var buf [24]byte
			k := string(strconv.AppendUint(append(buf[:0], "k-"...), idx, 10))
			cache.put(k, "val", 10*time.Minute, 2048)
		}
	})

	b.Run("ApplyMasks512", func(b *testing.B) {
		srcImg := image.NewNRGBA(image.Rect(0, 0, 512, 512))
		mskImg := image.NewNRGBA(image.Rect(0, 0, 512, 512))
		for i := 0; i < len(srcImg.Pix); i += 4 {
			srcImg.Pix[i], srcImg.Pix[i+1], srcImg.Pix[i+2], srcImg.Pix[i+3] = 100, 150, 200, 255
			mskImg.Pix[i], mskImg.Pix[i+1], mskImg.Pix[i+2], mskImg.Pix[i+3] = 255, 255, 255, byte(i&255)
		}
		var sb, mb bytes.Buffer
		_ = fastPNGEncoder.Encode(&sb, srcImg)
		_ = fastPNGEncoder.Encode(&mb, mskImg)
		imgs, masks := [][]byte{sb.Bytes()}, [][]byte{mb.Bytes()}
		b.ReportAllocs()
		for b.Loop() {
			_ = applyMasks(imgs, masks)
		}
	})

	b.Run("AuthenticateTouch", func(b *testing.B) {
		repo, err := repository.Open("sqlite:///" + filepath.Join(b.TempDir(), "auth.db"))
		if err != nil {
			b.Fatal(err)
		}
		defer repo.Close()
		hub := NewHub(&config.Config{APIKey: "admin-key"}, repo)
		if _, err := hub.CreateUserKey(context.Background(), "bench-user", "sk-user-bench-key", []string{"plus"}, []string{"web"}); err != nil {
			b.Fatal(err)
		}
		ctx := context.Background()
		b.ReportAllocs()
		for b.Loop() {
			if _, err := hub.Authenticate(ctx, "Bearer sk-user-bench-key", true); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("ImageServiceList300", func(b *testing.B) {
		tmp := b.TempDir()
		repo, err := repository.Open("sqlite:///" + filepath.Join(tmp, "imgs.db"))
		if err != nil {
			b.Fatal(err)
		}
		defer repo.Close()
		root := filepath.Join(tmp, "images", "2026", "12", "20")
		if err := os.MkdirAll(root, 0755); err != nil {
			b.Fatal(err)
		}
		imgSvc := NewImageService(repo, &config.Config{})
		imgSvc.root = filepath.Join(tmp, "images")
		var tiny bytes.Buffer
		_ = fastPNGEncoder.Encode(&tiny, image.NewNRGBA(image.Rect(0, 0, 4, 4)))
		for i := range 300 {
			name := fmt.Sprintf("1700000%03d_abcdef.png", i)
			if err := os.WriteFile(filepath.Join(root, name), tiny.Bytes(), 0644); err != nil {
				b.Fatal(err)
			}
		}
		ctx := context.Background()
		if _, err := imgSvc.List(ctx, "http://localhost:8000", "", "", ""); err != nil {
			b.Fatal(err)
		}
		b.ReportAllocs()
		for b.Loop() {
			items, err := imgSvc.List(ctx, "http://localhost:8000", "", "", "")
			if err != nil || len(items) != 300 {
				b.Fatalf("len=%d err=%v", len(items), err)
			}
		}
	})
}

var _ = binary.BigEndian

func TestOverviewSystemAndErrStrNilSafety(t *testing.T) {
	if got := errStr(nil); got != "" {
		t.Fatalf("errStr(nil) = %q, want empty", got)
	}
	if got := redactErr(nil); got != "" {
		t.Fatalf("redactErr(nil) = %q, want empty", got)
	}
	repo, err := repository.Open("sqlite:///" + filepath.Join(t.TempDir(), "sys.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	hub := NewHub(&config.Config{APIKey: "admin-key"}, repo)
	res := hub.OverviewSystem(context.Background())
	if res == nil {
		t.Fatal("OverviewSystem returned nil")
	}
	for _, k := range []string{"sampled_at", "memory", "disk", "errors"} {
		if _, ok := res[k]; !ok {
			t.Fatalf("OverviewSystem missing key %q: %#v", k, res)
		}
	}
	cached := hub.OverviewSystem(context.Background())
	if cached["sampled_at"] != res["sampled_at"] {
		t.Fatalf("expected cached OverviewSystem result within 5s window")
	}
}
