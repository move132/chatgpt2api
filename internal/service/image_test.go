package service

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestLocalImagesExcludesThumbnails(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "2026", "08", "10")
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"manual.webp", "manual_thumbnail.png", "notes.txt"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("data"), 0644); err != nil {
			t.Fatal(err)
		}
	}
	service := &ImageService{root: root}
	items, err := service.localImages()
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != 1 || items[0].rel != "2026/08/10/manual.webp" {
		t.Fatalf("unexpected local images: %#v", items)
	}
	file := localFile(items[0].rel, items[0].path, items[0].info)
	if _, err := time.Parse(time.RFC3339, file.CreatedAt); err != nil {
		t.Fatalf("localFile CreatedAt = %q is not RFC3339: %v", file.CreatedAt, err)
	}
}

func TestFileTimeParsesRFC3339AndLegacyFormat(t *testing.T) {
	legacy := time.Date(2026, 12, 9, 12, 0, 0, 0, time.Local)
	newer := legacy.Add(time.Minute).UTC()
	if !fileTime(newer.Format(time.RFC3339)).After(fileTime(legacy.Format("2006-01-02 15:04:05"))) {
		t.Fatal("expected newer RFC3339 timestamp to sort after legacy local timestamp")
	}
}
