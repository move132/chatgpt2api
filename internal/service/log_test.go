package service

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"
	"testing/quick"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/repository"
)

func TestCallLogUsesRFC3339Timestamps(t *testing.T) {
	repo, err := repository.Open("sqlite:///" + filepath.Join(t.TempDir(), "test.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()

	logs := NewLogService(repo)
	started := time.Date(2026, 12, 9, 13, 0, 18, 0, time.FixedZone("CST", 8*3600))
	call := logs.NewCallLog(Identity{ID: "k1", Name: "key", Role: "admin"}, "/v1/images/generations", "gpt-image-1", "图片生成：", "cat", started)
	call.Add("请求上游对话", nil)
	call.Save("调用完成", "success", nil)

	items, total, err := logs.List(context.Background(), "", "", "", 1, 10)
	if err != nil {
		t.Fatal(err)
	}
	if total != 1 || len(items) != 1 {
		t.Fatalf("expected 1 log, got total=%d len=%d", total, len(items))
	}
	item := items[0]
	if !item.Time.Equal(started) {
		t.Fatalf("expected log time %v, got %v", started, item.Time)
	}
	for _, key := range []string{"started_at", "updated_at", "ended_at"} {
		raw, _ := item.Detail[key].(string)
		if _, err := time.Parse(time.RFC3339, raw); err != nil {
			t.Fatalf("detail[%q] = %q is not RFC3339: %v", key, raw, err)
		}
	}
	if got := item.Detail["started_at"]; got != "2026-12-09T05:00:18Z" {
		t.Fatalf("expected UTC started_at 2026-12-09T05:00:18Z, got %v", got)
	}
	events, _ := item.Detail["events"].([]any)
	if len(events) != 3 {
		t.Fatalf("expected 3 events, got %d", len(events))
	}
	for i, rawEvent := range events {
		event, _ := rawEvent.(map[string]any)
		stamp, _ := event["time"].(string)
		if _, err := time.Parse(time.RFC3339, stamp); err != nil {
			t.Fatalf("events[%d].time = %q is not RFC3339: %v", i, stamp, err)
		}
	}
}

func TestTextCancellationFinalizesLog(t *testing.T) {
	repo, err := repository.Open("sqlite:///" + filepath.Join(t.TempDir(), "logs.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	logs := NewLogService(repo)
	cfg := &config.Config{DefaultModel: "auto"}
	accounts := NewAccountService(repo, NewProxyService(cfg))
	ai := NewAIService(accounts, NewCatalogService(accounts, nil, cfg), nil, logs, nil, cfg)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	for _, model := range []string{"auto", "custom"} {
		for _, search := range []bool{true, false} {
			call := logs.NewCallLog(Identity{}, "/v1/responses", model, "test", "", time.Now())
			_, err := ai.Text(ctx, model, nil, "", search, nil, call)
			if err == nil || !call.finished || call.detail["status"] != "failed" || call.detail["ended_at"] == nil {
				t.Fatalf("model=%q search=%v err=%v stage=%v", model, search, err, call.detail["stage"])
			}
			if _, err := ai.Text(ctx, model, nil, "", search, nil, nil); err == nil {
				t.Fatal("expected cancellation without log")
			}
			call.Save("late", "success", nil)
			if call.detail["status"] != "failed" {
				t.Fatal("terminal status changed")
			}
		}
	}
}

func TestLogPrefixAndTerminalState(t *testing.T) {
	prop := func(size uint16, steps []byte) bool {
		text := strings.Repeat("猫🌳a", int(size)%500)
		want := []rune(text)
		if len(want) > 1000 {
			want = append(want[:999], '…')
		}
		if requestPreview(text) != string(want) {
			return false
		}
		call := &CallLog{started: time.Now(), detail: map[string]any{}}
		events := 0
		terminal := ""
		for _, step := range steps {
			switch step % 4 {
			case 0:
				call.Add("progress", nil)
			case 1:
				call.Update(map[string]any{"model": "m"})
			case 2:
				call.Save("ok", "success", nil)
			case 3:
				call.Save("error", "failed", nil)
			}
			if terminal == "" {
				if step%4 != 1 {
					events++
				}
				if step%4 == 2 {
					terminal = "success"
				}
				if step%4 == 3 {
					terminal = "failed"
				}
			}
			if len(call.events) != events || call.finished != (terminal != "") || call.finished && call.detail["status"] != terminal {
				return false
			}
		}
		return true
	}
	if err := quick.Check(prop, nil); err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{999, 1000, 1001} {
		text := strings.Repeat("猫", n)
		if requestPreview(text) != text && n <= 1000 || n == 1001 && requestPreview(text) != strings.Repeat("猫", 999)+"…" {
			t.Fatal(n)
		}
	}
}

func TestCallLogWriteRetry(t *testing.T) {
	for _, tc := range []struct {
		retry    bool
		err      error
		attempts int
	}{
		{true, errors.New("transient"), 2}, {true, repository.ErrNotFound, 1}, {false, errors.New("transient"), 1},
	} {
		attempts := 0
		ok := writeCallLog("test", tc.retry, func(ctx context.Context) error {
			if _, bounded := ctx.Deadline(); !bounded {
				t.Fatal("missing log write deadline")
			}
			attempts++
			if attempts == 1 {
				return tc.err
			}
			return nil
		})
		if attempts != tc.attempts || ok != (attempts == 2) {
			t.Fatalf("attempts=%d ok=%v", attempts, ok)
		}
	}
}

func TestLogListFilterByStatus(t *testing.T) {
	repo, err := repository.Open("sqlite:///" + filepath.Join(t.TempDir(), "test.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()

	logs := NewLogService(repo)
	base := time.Date(2026, 12, 10, 10, 0, 0, 0, time.UTC)

	running := logs.NewCallLog(Identity{ID: "k1", Name: "key"}, "/v1/chat/completions", "gpt-5", "对话：", "hi", base)
	_ = running

	ok := logs.NewCallLog(Identity{ID: "k1", Name: "key"}, "/v1/chat/completions", "gpt-5", "对话：", "ok", base.Add(time.Minute))
	ok.Save("调用完成", "success", nil)

	failed := logs.NewCallLog(Identity{ID: "k1", Name: "key"}, "/v1/chat/completions", "gpt-5", "对话：", "bad", base.Add(2*time.Minute))
	failed.Save("调用失败", "failed", map[string]any{"error": "boom"})

	for _, tc := range []struct {
		status string
		want   int
	}{
		{"", 3},
		{"running", 1},
		{"success", 1},
		{"failed", 1},
		{"unknown", 0},
	} {
		items, total, err := logs.List(context.Background(), "", "", tc.status, 1, 10)
		if err != nil {
			t.Fatalf("status=%q err=%v", tc.status, err)
		}
		if int(total) != tc.want || len(items) != tc.want {
			t.Fatalf("status=%q got total=%d len=%d, want %d", tc.status, total, len(items), tc.want)
		}
		if tc.status != "" && tc.want == 1 && items[0].Status != tc.status {
			t.Fatalf("status=%q got item status %q", tc.status, items[0].Status)
		}
	}
}
