package protocol

import (
	"regexp"
	"strings"
	"testing"
	"testing/quick"
)

func BenchmarkSearchStream(b *testing.B) {
	chunks := []string{"最新", "消息 ", "\ue200url", "\ue202来源", "\ue202https://example.com", "\ue201", " 。", "\n"}
	b.ReportAllocs()
	for b.Loop() {
		var output strings.Builder
		var stream SearchStream
		for range 128 {
			for _, chunk := range chunks {
				output.WriteString(stream.Push(chunk))
			}
		}
	}
}

// Batch specification, independent of how upstream splits the stream.
var searchAnnotationPattern = regexp.MustCompile("\ue200([^\ue201]*)\ue201")
var unfinishedSearchAnnotationPattern = regexp.MustCompile("\ue200[^\ue201]*$")
var searchPunctuationPattern = regexp.MustCompile(`\s+([.,;:!?。，；：！？、])`)

func batchSearchText(text string) string {
	text = searchAnnotationPattern.ReplaceAllStringFunc(text, func(match string) string {
		return searchLabel(strings.TrimSuffix(strings.TrimPrefix(match, "\ue200"), "\ue201"))
	})
	text = unfinishedSearchAnnotationPattern.ReplaceAllString(text, "")
	return strings.TrimSpace(searchPunctuationPattern.ReplaceAllString(text, "$1"))
}

func TestSearchStreamPartitions(t *testing.T) {
	alphabet := []string{"A", "中", "🌲", " ", "\t", "\f", "\r\n", "\u00a0", "\u3000", "，", "!", "。", "...", "\ue200url\ue202 a \ue202https://a.b\ue201", "\ue200cite\ue20242\ue202turn1\ue202source42\ue201", "\ue200cite\ue202©\ue201", "\ue200url\ue202\ue202https://a.b\ue201"}
	prop := func(data []byte, step uint8) bool {
		var raw strings.Builder
		for _, n := range data {
			raw.WriteString(alphabet[int(n)%len(alphabet)])
		}
		raw.WriteString("\ue200unfinished")
		runes := []rune(raw.String())
		var stream SearchStream
		var out strings.Builder
		for i := 0; i < len(runes); {
			end := min(i+1+int(step%13), len(runes))
			out.WriteString(stream.Push(string(runes[i:end])))
			i = end
		}
		if out.String() != batchSearchText(raw.String()) {
			return false
		}
		visible := []rune(out.String())
		last := 0
		for _, cite := range SearchAnnotations(out.String()) {
			start, end := cite["start_index"].(int), cite["end_index"].(int)
			if start < last || end > len(visible) || start >= end || string(visible[start:end]) != cite["url"] {
				return false
			}
			last = end
		}
		return true
	}
	if err := quick.Check(prop, &quick.Config{MaxCount: 1000}); err != nil {
		t.Fatal(err)
	}
}

func TestCleanSearchText(t *testing.T) {
	input := "答案 \ue200url\ue202来源\ue202https://example.com\ue201 。"
	got := CleanSearchText(input)
	if got != "答案 来源 (https://example.com)。" {
		t.Fatalf("clean text = %q", got)
	}
	annotations := SearchAnnotations(got)
	if len(annotations) != 1 || annotations[0]["url"] != "https://example.com" || annotations[0]["start_index"] != 7 {
		t.Fatalf("annotations = %#v", annotations)
	}
}
