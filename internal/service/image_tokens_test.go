package service

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
	"os"
	"testing"
	"testing/quick"
)

func BenchmarkImageUsage(b *testing.B) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 2048, 2048))); err != nil {
		b.Fatal(err)
	}
	request := ImageRequest{Model: "gpt-image-2.6", Prompt: "画一幅山水画", Images: [][]byte{buf.Bytes()}}
	results := []ImageResult{{B64: base64.StdEncoding.EncodeToString(buf.Bytes())}}
	b.ReportAllocs()
	for b.Loop() {
		ImageUsage(request, results)
	}
}

func TestImageTokenCounts(t *testing.T) {
	if got := countImageInputTokens(1024, 1024); got != 1659 {
		t.Fatalf("input tokens = %d", got)
	}
	for quality, expected := range map[string]int{"auto": 1056, "low": 272, "high": 4160} {
		if got := countGeneratedImageTokens(1024, 1024, quality); got != expected {
			t.Fatalf("%s output tokens = %d", quality, got)
		}
	}
}

func TestImageUsageMatchesDecodedBounds(t *testing.T) {
	check := func(data []byte, quality string) bool {
		img, _, err := image.Decode(bytes.NewReader(data))
		if err != nil {
			t.Fatal(err)
		}
		w, h := img.Bounds().Dx(), img.Bounds().Dy()
		request := ImageRequest{Images: [][]byte{data, nil}, Quality: quality, Size: "512x512"}
		results := []ImageResult{{B64: base64.StdEncoding.EncodeToString(data)}, {B64: "!"}}
		got := ImageUsage(request, results)
		input := countImageInputTokens(w, h)
		output := countGeneratedImageTokens(w, h, quality) + countGeneratedImageTokens(512, 512, quality)
		return got["input_tokens"] == input && got["output_tokens"] == output && got["total_tokens"] == input+output
	}
	for _, name := range []string{"vp8x_alpha.webp", "vp8x_no_alpha.webp"} {
		data, err := os.ReadFile("../upstream/testdata/" + name)
		if err != nil || !check(data, "auto") {
			t.Fatalf("%s: %v", name, err)
		}
	}
	prop := func(x, y, kind uint8) bool {
		w, h := int(x)+1, int(y)+1
		var buf bytes.Buffer
		img := image.NewGray(image.Rect(0, 0, w, h))
		var err error
		switch kind % 3 {
		case 0:
			err = png.Encode(&buf, img)
		case 1:
			err = jpeg.Encode(&buf, img, nil)
		case 2:
			frame := image.NewPaletted(img.Bounds(), color.Palette{color.Black, color.White})
			err = gif.EncodeAll(&buf, &gif.GIF{Image: []*image.Paletted{frame}, Delay: []int{0}, Config: image.Config{Width: w + 64, Height: h + 64}})
		}
		if err != nil {
			t.Fatal(err)
		}
		return check(buf.Bytes(), []string{"low", "auto", "high", "hd"}[kind%4])
	}
	if err := quick.Check(prop, nil); err != nil {
		t.Fatal(err)
	}
}

func TestImageTokenAccounting(t *testing.T) {
	prop := func(x, y uint16, a, b, c, d uint16) bool {
		w, h := int(x)+1, int(y)+1
		n := countImageInputTokens(w, h)
		low, standard, high := countGeneratedImageTokens(w, h, "low"), countGeneratedImageTokens(w, h, "auto"), countGeneratedImageTokens(w, h, "high")
		usage := TokenUsage(int(a), int(b), int(c), int(d))
		return n > 0 && n <= 2489 && n == countImageInputTokens(h, w) &&
			low <= standard && standard <= high && high == countGeneratedImageTokens(w, h, "hd") &&
			usage["input_tokens"] == int(a)+int(b) && usage["output_tokens"] == int(c)+int(d) &&
			usage["total_tokens"] == int(a)+int(b)+int(c)+int(d)
	}
	if err := quick.Check(prop, &quick.Config{MaxCount: 10000}); err != nil {
		t.Fatal(err)
	}
}
