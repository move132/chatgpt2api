package repository

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"

	"gorm.io/gorm"
)

func TestImageAccountAvailable(t *testing.T) {
	repo, err := Open("sqlite:///" + filepath.Join(t.TempDir(), "test.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	ctx := context.Background()
	email := "a@example.com"
	account := Account{AccessToken: "token", Email: &email, AccountID: "acc", Type: "free", Status: "正常", Quota: 5, CreatedAt: "2026-11-22T00:00:00Z"}
	if _, _, err := repo.SaveAccounts(ctx, []Account{account}); err != nil {
		t.Fatal(err)
	}

	for _, test := range []struct {
		name      string
		routes    []string
		plans     []string
		attempted map[string]bool
		want      bool
	}{
		{"available", []string{"web"}, nil, nil, true},
		{"attempted", []string{"web"}, nil, map[string]bool{email: true}, false},
		{"codex route needs codex account", []string{"codex"}, nil, nil, false},
		{"plan mismatch", []string{"web"}, []string{"plus"}, nil, false},
	} {
		available, err := repo.ImageAccountAvailable(ctx, test.routes, test.plans, test.attempted)
		if err != nil {
			t.Fatalf("%s: %v", test.name, err)
		}
		if available != test.want {
			t.Errorf("%s: available = %v, want %v", test.name, available, test.want)
		}
	}

	if _, err := repo.UpdateAccount(ctx, email, map[string]any{"quota": 0}); err != nil {
		t.Fatal(err)
	}
	if available, err := repo.ImageAccountAvailable(ctx, []string{"web"}, nil, nil); err != nil || available {
		t.Fatalf("quota exhausted: available = %v, err = %v", available, err)
	}
}

// A busy prefix may be longer than the candidate batch. Busy accounts
// still count as available for waiting, but must never consume a slot.
func TestImageAccountBusyPrefix(t *testing.T) {
	repo, err := Open("sqlite:///" + filepath.Join(t.TempDir(), "accounts.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	ctx := t.Context()
	routes := []string{"web"}
	for _, busy := range []int{0, 1, 99, 100, 101, 157} {
		items := make([]Account, busy+1)
		for i := range items {
			email := fmt.Sprintf("%d@example.test", i)
			items[i] = Account{Email: &email, AccessToken: "token", Quota: 2, ImageInflight: 1}
		}
		items[busy].ImageInflight = 0
		if err := repo.db.CreateInBatches(items, 32).Error; err != nil {
			t.Fatal(err)
		}
		got, ok, err := repo.AcquireImageAccount(ctx, routes, nil, 1, nil)
		if err != nil || !ok || got.ID != items[busy].ID || got.ImageInflight != 1 {
			t.Fatalf("%d busy: got id=%d inflight=%d acquired=%t err=%v", busy, got.ID, got.ImageInflight, ok, err)
		}
		if _, ok, err := repo.AcquireImageAccount(ctx, routes, nil, 1, nil); err != nil || ok {
			t.Fatalf("over capacity: acquired=%t err=%v", ok, err)
		}
		if ok, err := repo.ImageAccountAvailable(ctx, routes, nil, nil); err != nil || !ok {
			t.Fatalf("busy: available=%t err=%v", ok, err)
		}
		if err := repo.db.Where("id > 0").Delete(&Account{}).Error; err != nil {
			t.Fatal(err)
		}
	}
}

func TestImageAccountEligibility(t *testing.T) {
	repo, err := Open("sqlite:///" + filepath.Join(t.TempDir(), "eligibility.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	ctx := t.Context()
	email := "account@example.test"
	empty := ""
	items := []Account{{Quota: 1}, {Email: &empty, Quota: 1}, {Email: &email, Quota: 1, AccessToken: "token", Type: "plus", IsCodex: true}}
	if err := repo.db.Create(&items).Error; err != nil {
		t.Fatal(err)
	}
	for _, routes := range [][]string{{"web"}, {"codex"}} {
		for _, plans := range [][]string{nil, {"free"}, {"plus"}} {
			for _, tried := range []bool{false, true} {
				attempted := map[string]bool{email: tried}
				want := !tried && (plans == nil || plans[0] == "plus")
				available, err := repo.ImageAccountAvailable(ctx, routes, plans, attempted)
				if err != nil || available != want {
					t.Fatalf("availability: plans=%v tried=%t got=%t err=%v", plans, tried, available, err)
				}
				item, ok, err := repo.AcquireImageAccount(ctx, routes, plans, 1, attempted)
				if err != nil || ok != want || ok && item.ID != items[2].ID {
					t.Fatalf("claim: plans=%v tried=%t id=%d ok=%t err=%v", plans, tried, item.ID, ok, err)
				}
				if ok {
					if err := repo.ReleaseImageAccountByID(ctx, item.ID); err != nil {
						t.Fatal(err)
					}
				}
			}
		}
	}
}

func TestImageReservations(t *testing.T) {
	repo, err := Open("sqlite:///" + filepath.Join(t.TempDir(), "reservations.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	ctx := t.Context()
	email := "one@example.test"
	item := Account{Email: &email, AccessToken: "token", Quota: 5}
	if err := repo.db.Create(&item).Error; err != nil {
		t.Fatal(err)
	}
	check := func(want int) {
		t.Helper()
		got, err := repo.AccountByID(ctx, item.ID)
		if err != nil || got.ImageInflight != want {
			t.Fatalf("inflight=%d want=%d err=%v", got.ImageInflight, want, err)
		}
	}
	for _, limit := range []int{1, 2, 4} {
		var group sync.WaitGroup
		var acquired atomic.Int32
		start := make(chan struct{})
		for range 12 {
			group.Go(func() {
				<-start
				_, ok, err := repo.AcquireImageAccount(ctx, []string{"web"}, nil, limit, nil)
				if err != nil {
					t.Error(err)
				} else if ok {
					acquired.Add(1)
				}
			})
		}
		close(start)
		group.Wait()
		if acquired.Load() != int32(limit) {
			t.Fatalf("acquired=%d limit=%d", acquired.Load(), limit)
		}
		check(limit)
		for range limit + 1 {
			if err := repo.ReleaseImageAccountByID(ctx, item.ID); err != nil {
				t.Fatal(err)
			}
		}
		check(0)
	}
	// The conditional UPDATE succeeded but reading the selected row failed.
	failure := errors.New("injected read failure")
	fail := true
	err = repo.db.Callback().Query().After("gorm:query").Register("test:fail_read", func(db *gorm.DB) {
		if _, ok := db.Statement.Dest.(*Account); ok && fail {
			fail = false
			db.AddError(failure)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok, err := repo.AcquireImageAccount(ctx, []string{"web"}, nil, 1, nil); ok || !errors.Is(err, failure) {
		t.Fatalf("acquired=%t err=%v", ok, err)
	}
	check(0)
}
