package service

import (
	"context"
	"path/filepath"
	"testing"
	"time"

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

	items, total, err := logs.List(context.Background(), "", "", 1, 10)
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
