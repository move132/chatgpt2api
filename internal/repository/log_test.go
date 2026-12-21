package repository

import (
	"fmt"
	"path/filepath"
	"testing"
	"time"
)

func TestFailRunningLogsAfterRestart(t *testing.T) {
	dsn := "sqlite:///" + filepath.Join(t.TempDir(), "logs.db")
	db, err := Open(dsn)
	if err != nil {
		t.Fatal(err)
	}
	ctx := t.Context()
	start := time.Date(2026, 12, 15, 10, 35, 43, 0, time.FixedZone("CST", 8*3600))
	last := start.Add(49 * time.Second).UTC().Format(time.RFC3339)
	restart := start.Add(5 * time.Minute)
	// 超过一个批次，并混入已完成记录及新进程的记录。
	for i := 0; i < 106; i++ {
		stamp, status := start, "running"
		switch i {
		case 0:
			status = "success"
		case 1:
			status = "failed"
		case 2:
			stamp = restart
		}
		err := db.SaveLog(ctx, Log{ID: fmt.Sprintf("%03d", i), Time: stamp, Summary: "图生图获取到上游图片", Detail: map[string]any{
			"model": "m", "stage": "获取到上游图片", "status": status, "duration_ms": int64(48900),
			"updated_at": last, "conversation_id": "upstream",
			"events": []map[string]any{{"message": "获取到上游图片"}},
		}})
		if err != nil {
			t.Fatal(err)
		}
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, err = Open(dsn)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for range 2 {
		if err := db.FailRunningLogs(ctx, restart.UTC()); err != nil {
			t.Fatal(err)
		}
	}
	items, n, err := db.Logs(ctx, "", "", "", 1, 200)
	if err != nil || n != 106 || len(items) != 106 {
		t.Fatalf("rows=%d err=%v", n, err)
	}
	for _, item := range items {
		if status, ok := map[string]string{"000": "success", "001": "failed", "002": "running"}[item.ID]; ok {
			if item.Status != status || item.Detail["status"] != status || len(item.Detail["events"].([]any)) != 1 {
				t.Fatalf("unexpected change: %#v", item)
			}
			continue
		}
		if item.Status != "failed" || item.Detail["status"] != "failed" || item.Model != "m" ||
			item.Detail["error"] == nil || item.Summary != "图生图调用中断" || item.Detail["conversation_id"] != "upstream" ||
			item.Detail["ended_at"] != last || item.DurationMS != 48900 || item.Detail["duration_ms"] != float64(48900) ||
			len(item.Detail["events"].([]any)) != 2 {
			t.Fatalf("record not recovered: %#v", item)
		}
	}
}
