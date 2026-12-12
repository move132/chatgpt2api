package service

import (
	"errors"
	"path/filepath"
	"sync"
	"testing"

	"github.com/basketikun/chatgpt2api/internal/repository"
)

func TestTaskAdmissionByOwner(t *testing.T) {
	repo, err := repository.Open("sqlite:///" + filepath.Join(t.TempDir(), "tasks.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer repo.Close()
	service := NewTaskService(repo, nil, nil)
	ctx := t.Context()
	for _, owner := range []string{"a", "b"} {
		for _, status := range []string{"success", "error"} {
			if _, err := repo.SaveTask(ctx, repository.Task{OwnerID: owner, Status: status}); err != nil {
				t.Fatal(err)
			}
		}
	}
	for range maxActiveTasks - 1 {
		if _, err := repo.SaveTask(ctx, repository.Task{OwnerID: "a", Status: "running"}); err != nil {
			t.Fatal(err)
		}
	}
	start := make(chan struct{})
	var group sync.WaitGroup
	for _, owner := range []string{"a", "b"} {
		for range maxActiveTasks + 2 {
			group.Go(func() {
				<-start
				item, err := service.enqueue(ctx, repository.Task{OwnerID: owner, Status: "queued"})
				if errors.Is(err, ErrTooManyTasks) {
					return
				}
				if err != nil {
					t.Error(err)
					return
				}
				if item.HistoryID == nil || item.TurnID == nil || *item.HistoryID != item.ID || *item.TurnID != item.ID {
					t.Error("invalid task links")
				}
			})
		}
	}
	close(start)
	group.Wait()
	for _, owner := range []string{"a", "b"} {
		count, err := repo.CountActiveTasks(ctx, owner)
		if err != nil || count != maxActiveTasks {
			t.Errorf("owner=%s active=%d err=%v", owner, count, err)
		}
	}
}
