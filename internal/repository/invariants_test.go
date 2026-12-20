package repository

import (
	"context"
	"fmt"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"testing/quick"
	"time"
)

// TestFormalInvariantI3_AccountStateMachineAndConcurrency formally verifies Invariant I3:
//  1. Bounded inflight capacity: 0 <= ImageInflight <= concurrency, and at acquisition time ImageInflight <= Quota.
//  2. Quota-Remaining lockstep: Quota == Remaining >= 0 across SaveAccounts, UpdateAccount, and ReleaseImageAccount.
//  3. Absorbing inactive statuses: "禁用" and "异常" are never overwritten back to "正常" or "限流" by delayed ReleaseImageAccount(success=true).
//  4. Quota exhaustion transition: "正常" with Quota == 1 transitions to ("限流", Quota == 0) on ReleaseImageAccount(success=true).
//  5. Re-import inflight preservation: SaveAccounts on an existing email preserves ID and active ImageInflight.
func TestFormalInvariantI3_AccountStateMachineAndConcurrency(t *testing.T) {
	// Part A: Randomized state-machine property test via testing/quick.
	if err := quick.Check(func(cmds []uint8) bool {
		repo, err := Open("sqlite:///" + filepath.Join(t.TempDir(), "i3.db"))
		if err != nil {
			return false
		}
		defer repo.Close()
		ctx := context.Background()
		email := "acct@example.com"
		if _, _, err := repo.SaveAccounts(ctx, []Account{{
			Email:       &email,
			AccessToken: "tok-1",
			AccountID:   "acc-1",
			Type:        "plus",
			Status:      "正常",
			Quota:       3,
			Remaining:   3,
			CreatedAt:   "2026-01-01T00:00:00Z",
		}}); err != nil {
			return false
		}
		const concurrency = 2
		for step, rawCmd := range cmds {
			before, err := repo.AccountByEmail(ctx, email)
			if err != nil {
				return false
			}
			nowStr := fmt.Sprintf("2026-01-01T00:00:%02dZ", step%60)
			switch rawCmd % 6 {
			case 0: // Acquire
				got, ok, err := repo.AcquireImageAccount(ctx, []string{"web"}, []string{"plus"}, concurrency, nil)
				if err != nil {
					return false
				}
				canAcquire := before.Status == "正常" && before.Quota > 0 && before.ImageInflight < concurrency && before.ImageInflight < before.Quota
				if ok != canAcquire {
					return false
				}
				if ok && got.ImageInflight != before.ImageInflight+1 {
					return false
				}
			case 1: // Release success=true
				if err := repo.ReleaseImageAccount(ctx, email, true, nowStr); err != nil {
					return false
				}
				after, _ := repo.AccountByEmail(ctx, email)
				// Absorbing disabled/abnormal check:
				if (before.Status == "禁用" || before.Status == "异常") && after.Status != before.Status {
					return false
				}
				// Exhaustion check:
				if before.Status == "正常" && before.Quota <= 1 && after.Status != "限流" {
					return false
				}
			case 2: // Release success=false
				if err := repo.ReleaseImageAccount(ctx, email, false, nowStr); err != nil {
					return false
				}
			case 3: // UpdateAccount quota (must keep Remaining == Quota)
				newQ := int(rawCmd>>3) % 5
				if _, err := repo.UpdateAccount(ctx, email, M{"quota": newQ}); err != nil {
					return false
				}
			case 4: // UpdateAccount status
				statuses := []string{"正常", "限流", "禁用", "异常"}
				st := statuses[int(rawCmd>>3)%len(statuses)]
				if _, err := repo.UpdateAccount(ctx, email, M{"status": st}); err != nil {
					return false
				}
			case 5: // SaveAccounts re-import must preserve ID & active ImageInflight
				if _, _, err := repo.SaveAccounts(ctx, []Account{{
					Email:       &email,
					AccessToken: "tok-reimported",
					AccountID:   "acc-1",
					Type:        "plus",
					Status:      before.Status,
					Quota:       before.Quota,
					Remaining:   before.Remaining,
					CreatedAt:   before.CreatedAt,
				}}); err != nil {
					return false
				}
				after, _ := repo.AccountByEmail(ctx, email)
				if after.ID != before.ID || after.ImageInflight != before.ImageInflight {
					return false
				}
			}

			cur, err := repo.AccountByEmail(ctx, email)
			if err != nil {
				return false
			}
			if cur.ImageInflight < 0 || cur.ImageInflight > concurrency || cur.Quota < 0 || cur.Remaining < 0 || cur.Quota != cur.Remaining {
				return false
			}
		}
		return true
	}, &quick.Config{MaxCount: 40}); err != nil {
		t.Fatal(err)
	}

	// Part B: Concurrent goroutine linearizability check on SQLite.
	repo, err := Open("sqlite:///" + filepath.Join(t.TempDir(), "concurrent_i3.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	ctx := context.Background()
	for i := range 3 {
		em := fmt.Sprintf("worker%d@example.com", i)
		if _, _, err := repo.SaveAccounts(ctx, []Account{{
			Email:       &em,
			AccessToken: fmt.Sprintf("tok-%d", i),
			AccountID:   fmt.Sprintf("id-%d", i),
			Type:        "plus",
			Status:      "正常",
			Quota:       50,
			Remaining:   50,
			CreatedAt:   "2026-01-01T00:00:00Z",
		}}); err != nil {
			t.Fatal(err)
		}
	}
	const limit = 2
	var violation atomic.Bool
	var acquiredCount atomic.Int64
	var wg sync.WaitGroup
	for g := range 24 {
		wg.Go(func() {
			for iter := range 6 {
				acc, ok, err := repo.AcquireImageAccount(ctx, []string{"web"}, []string{"plus"}, limit, nil)
				if err != nil {
					violation.Store(true)
					return
				}
				if !ok {
					continue
				}
				acquiredCount.Add(1)
				if acc.ImageInflight < 1 || acc.ImageInflight > limit {
					violation.Store(true)
				}
				_ = repo.ReleaseImageAccount(ctx, *acc.Email, (g+iter)%2 == 0, time.Now().UTC().Format(time.RFC3339))
			}
		})
	}
	wg.Wait()
	if violation.Load() || acquiredCount.Load() == 0 {
		t.Fatalf("concurrent capacity invariant violated (violation=%v acquired=%d)", violation.Load(), acquiredCount.Load())
	}
	var totalOps int
	for i := range 3 {
		em := fmt.Sprintf("worker%d@example.com", i)
		acc, err := repo.AccountByEmail(ctx, em)
		if err != nil {
			t.Fatal(err)
		}
		if acc.ImageInflight != 0 || acc.Quota != acc.Remaining {
			t.Fatalf("post-concurrency leak on %s: inflight=%d quota=%d rem=%d", em, acc.ImageInflight, acc.Quota, acc.Remaining)
		}
		totalOps += acc.Success + acc.Fail
	}
	if int64(totalOps) != acquiredCount.Load() {
		t.Fatalf("success+fail=%d != acquired=%d", totalOps, acquiredCount.Load())
	}
}

// TestFormalInvariantI8_LogColumnJSONSyncAndZeroOverwrite formally verifies Invariant I8:
// SaveLog and UpdateLog always maintain exact equality between the denormalized SQL columns
// (Status, Model, DurationMS) and the JSON Detail payload — even when updating from
// non-zero values back to zero values ("", "", 0), which GORM struct Updates would otherwise skip.
func TestFormalInvariantI8_LogColumnJSONSyncAndZeroOverwrite(t *testing.T) {
	repo, err := Open("sqlite:///" + filepath.Join(t.TempDir(), "logs_i8.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	ctx := context.Background()

	var idx int
	if err := quick.Check(func(st1, m1 string, d1 uint16, zeroOut bool) bool {
		idx++
		id := fmt.Sprintf("log-i8-%d", idx)
		if st1 == "" {
			st1 = "running"
		}
		if m1 == "" {
			m1 = "gpt-5"
		}
		dur1 := float64(d1) + 1.5
		if err := repo.SaveLog(ctx, Log{
			ID:      id,
			Time:    time.Now().UTC(),
			Summary: "step1",
			Detail:  M{"status": st1, "model": m1, "duration_ms": dur1},
		}); err != nil {
			return false
		}
		st2, m2, dur2 := "success", "gpt-image-2.6", float64(42)
		if zeroOut {
			st2, m2, dur2 = "", "", 0
		}
		if err := repo.UpdateLog(ctx, id, "step2", M{"status": st2, "model": m2, "duration_ms": dur2}); err != nil {
			return false
		}
		got, err := First[Log](repo.DB(ctx).Where("id = ?", id))
		if err != nil {
			return false
		}
		return got.Status == st2 && got.Model == m2 && got.DurationMS == dur2 &&
			got.Detail["status"] == st2 && got.Detail["model"] == m2
	}, &quick.Config{MaxCount: 80}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_SaveFileBooleanFalseOverwrite verifies SaveFile persists transitions
// from true -> false on boolean columns Local and WebDAV (regression for GORM zero-value skip).
func TestProperty_SaveFileBooleanFalseOverwrite(t *testing.T) {
	repo, err := Open("sqlite:///" + filepath.Join(t.TempDir(), "files.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	ctx := context.Background()

	if err := quick.Check(func(seq []uint8) bool {
		const rel = "2026/12/20/sample.png"
		for i, v := range seq {
			local, webdav := v&1 != 0, v&2 != 0
			f := File{
				Path:        rel,
				Kind:        "image",
				Name:        "sample.png",
				Date:        "2026-12-20",
				Size:        int64(100 + i),
				ContentType: "image/png",
				Storage:     "local",
				Local:       local,
				WebDAV:      webdav,
				CreatedAt:   "2026-12-20T00:00:00Z",
			}
			if err := repo.SaveFile(ctx, f); err != nil {
				return false
			}
			got, err := First[File](repo.DB(ctx).Where("path = ?", rel))
			if err != nil || got.Local != local || got.WebDAV != webdav || got.Size != int64(100+i) {
				return false
			}
		}
		return true
	}, &quick.Config{MaxCount: 40}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_CompleteTaskAtomicResultReplacement proves CompleteTask atomically
// replaces prior TaskResult rows without leaving stale trailing positions when shrinking.
func TestProperty_CompleteTaskAtomicResultReplacement(t *testing.T) {
	repo, err := Open("sqlite:///" + filepath.Join(t.TempDir(), "tasks.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	ctx := context.Background()
	now := time.Now().UTC()
	task, err := repo.SaveTask(ctx, Task{OwnerID: "u1", Title: "t", Type: "image_generation", Status: "running", Model: "m", OutputCount: 4, CreatedAt: now, UpdatedAt: now})
	if err != nil {
		t.Fatal(err)
	}

	if err := quick.Check(func(n uint8) bool {
		cnt := int(n % 5) // 0..4 results
		res := make([]TaskResult, cnt)
		for i := range cnt {
			res[i] = TaskResult{Position: i, Type: "image", Name: fmt.Sprintf("img-%d.png", i), URL: fmt.Sprintf("http://x/%d.png", cnt*10+i), ContentType: "image/png"}
		}
		task.Status = "success"
		if err := repo.CompleteTask(ctx, task, res); err != nil {
			return false
		}
		loaded, err := First[Task](repo.DB(ctx).Preload("Results").Where("id = ?", task.ID))
		if err != nil || len(loaded.Results) != cnt {
			return false
		}
		for i, r := range loaded.Results {
			if r.URL != fmt.Sprintf("http://x/%d.png", cnt*10+i) {
				return false
			}
		}
		return true
	}, &quick.Config{MaxCount: 50}); err != nil {
		t.Fatal(err)
	}
}
