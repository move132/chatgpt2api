package service

import (
	"strconv"
	"strings"
	"testing"
	"testing/quick"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
)

// /v1/chat/completions 与 /v1/responses 归一化后的 messages 可能完全一致，
// 缓存 key 必须带协议，否则会命中对方格式的缓存（#427）。
func TestProtocolCacheKeySeparatesProtocols(t *testing.T) {
	var ai AIService
	prop := func(model, prompt string, seed int32) bool {
		messages := []map[string]any{{"role": "user", "content": prompt}}
		body := map[string]any{"model": model, "seed": seed}
		chat := ai.ProtocolCacheKey("chat.completions", body, messages, false)
		responses := ai.ProtocolCacheKey("responses", body, messages, false)
		return chat != "" && chat != responses &&
			chat == ai.ProtocolCacheKey("chat.completions", map[string]any{"seed": seed, "model": model}, messages, false) &&
			chat != ai.ProtocolCacheKey("chat.completions", body, messages, true) &&
			chat != ai.ProtocolCacheKey("chat.completions", map[string]any{"model": model + "!", "seed": seed}, messages, false)
	}
	if !prop("auto", "hello", 0) {
		t.Fatal("protocol key regression")
	}
	if err := quick.Check(prop, nil); err != nil {
		t.Fatal(err)
	}
	if key := ai.ProtocolCacheKey("chat.completions", map[string]any{"seed": make(chan int)}, nil, false); key != "" {
		t.Fatal("unserializable key should bypass cache")
	}
}

func TestProtocolCacheOverwrites(t *testing.T) {
	prop := func(n, k uint8) bool {
		limit := 2 + int(n)%16
		cfg := &config.Config{Cache: config.CacheSettings{Enabled: true, TTLSeconds: 60, MaxEntries: limit}}
		ai := NewAIService(nil, nil, nil, nil, nil, cfg)
		for i := range limit {
			ai.StoreProtocol(strconv.Itoa(i), false, "original")
		}
		replaced := 1 + int(k)%(limit-1)
		ai.StoreProtocol(strconv.Itoa(replaced), false, "updated")
		for i := range limit {
			want := "original"
			if i == replaced {
				want = "updated"
			}
			got, ok := ai.CachedProtocol(strconv.Itoa(i))
			if !ok || got != want {
				return false
			}
		}
		return true
	}
	if err := quick.Check(prop, nil); err != nil {
		t.Fatal(err)
	}
}

// Exhaust all 3^5 write traces against the order of last writes. Increasing
// TTLs make the expiry order deterministic even on coarse system clocks.
func TestCacheStateSpace(t *testing.T) {
	for limit := 1; limit <= 3; limit++ {
		for trace := 0; trace < 243; trace++ {
			var cache ttlCache[int]
			order := ""
			values := map[string]int{}
			rest := trace
			for i := range 5 {
				key := strconv.Itoa(rest % 3)
				rest /= 3
				order = strings.ReplaceAll(order, key, "") + key
				if len(order) > limit {
					order = order[1:]
				}
				values[key] = i
				cache.put(key, i, time.Duration(i+1)*time.Hour, limit)
				for _, k := range []string{"0", "1", "2"} {
					val, ok := cache.get(k)
					if ok != strings.Contains(order, k) || ok && val != values[k] {
						t.Fatalf("limit=%d trace=%d step=%d order=%q got %s=(%d,%t)", limit, trace, i, order, k, val, ok)
					}
				}
			}
			cache.put("past", 0, -time.Second, 1)
			if _, ok := cache.get("past"); ok || len(cache.items) != 0 {
				t.Fatal("expired entry was retained")
			}
		}
	}
}

func TestPrepareMessagesNormalization(t *testing.T) {
	prop := func(sequence []byte, normalize, skip, drop bool) bool {
		cfg := &config.Config{Cache: config.CacheSettings{NormalizeMessages: normalize, DropAssistantHistory: skip, DropAdjacentDuplicates: drop}}
		ai := NewAIService(nil, nil, nil, nil, nil, cfg)
		var messages []map[string]any
		var want, got []byte
		for _, value := range sequence {
			n := value % 4
			role := "user"
			if n == 3 {
				role = "assistant"
			}
			messages = append(messages, map[string]any{"role": role, "content": n})
			if normalize && (skip && n == 3 || drop && len(want) > 0 && want[len(want)-1] == n) {
				continue
			}
			want = append(want, n)
		}
		for _, msg := range ai.PrepareMessages(messages) {
			got = append(got, msg["content"].(byte))
		}
		return string(got) == string(want)
	}
	if err := quick.Check(prop, &quick.Config{MaxCount: 500}); err != nil {
		t.Fatal(err)
	}
}

func TestProtocolCacheModes(t *testing.T) {
	for mask := range 16 {
		cfg := &config.Config{Cache: config.CacheSettings{Enabled: mask&1 != 0, StreamCache: mask&2 != 0, TTLSeconds: mask & 4}}
		ai := NewAIService(nil, nil, nil, nil, nil, cfg)
		stream := mask&8 != 0
		ai.StoreProtocol("key", stream, "value")
		_, ok := ai.CachedProtocol("key")
		want := mask&5 == 5 && (!stream || mask&2 != 0)
		if ai.ProtocolCacheEnabled(stream) != want || ok != want {
			t.Fatalf("mask=%04b hit=%t", mask, ok)
		}
	}
}
