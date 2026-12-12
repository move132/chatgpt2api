package protocol

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

var digitsPattern = regexp.MustCompile(`^\d+$`)
var searchURLPattern = regexp.MustCompile(`https?://[^\s)]+`)

// SearchStream consumes complete UTF-8 deltas. Until the next visible rune,
// whitespace may still be trailing or immediately before punctuation.
type SearchStream struct {
	annotation *strings.Builder
	space      strings.Builder
	started    bool
}

func CleanSearchText(text string) string {
	var stream SearchStream
	return stream.Push(text)
}

func (s *SearchStream) Push(chunk string) string {
	var out strings.Builder
	emit := func(r rune) {
		if unicode.IsSpace(r) {
			if s.started {
				s.space.WriteRune(r)
			}
			return
		}
		if s.space.Len() > 0 {
			space := s.space.String()
			if strings.ContainsRune(".,;:!?。，；：！？、", r) {
				space = strings.TrimRight(space, " \t\n\f\r")
			}
			out.WriteString(space)
			s.space.Reset()
		}
		out.WriteRune(r)
		s.started = true
	}
	for _, r := range chunk {
		if s.annotation != nil {
			if r == '\ue201' {
				for _, c := range searchLabel(s.annotation.String()) {
					emit(c)
				}
				s.annotation = nil
			} else {
				s.annotation.WriteRune(r)
			}
		} else if r == '\ue200' {
			s.annotation = &strings.Builder{}
		} else {
			emit(r)
		}
	}
	return out.String()
}

func searchLabel(body string) string {
	kind, args, _ := strings.Cut(body, "\ue202")
	if strings.ToLower(strings.TrimSpace(kind)) == "url" {
		label, tail, _ := strings.Cut(args, "\ue202")
		link, _, _ := strings.Cut(tail, "\ue202")
		label, link = strings.TrimSpace(label), strings.TrimSpace(link)
		if label == "" {
			return link
		}
		if strings.HasPrefix(link, "http://") || strings.HasPrefix(link, "https://") {
			return label + " (" + link + ")"
		}
		return label
	}
	for part := range strings.SplitSeq(args, "\ue202") {
		part = strings.TrimSpace(part)
		lower := strings.ToLower(part)
		if part != "" && !strings.HasPrefix(lower, "turn") && !strings.HasPrefix(lower, "source") && !digitsPattern.MatchString(part) {
			return part
		}
	}
	return ""
}

func SearchAnnotations(text string) []map[string]any {
	result := []map[string]any{}
	previous, offset := 0, 0
	for _, indexes := range searchURLPattern.FindAllStringIndex(text, -1) {
		link := text[indexes[0]:indexes[1]]
		start := offset + utf8.RuneCountInString(text[previous:indexes[0]])
		previous, offset = indexes[1], start+utf8.RuneCountInString(link)
		result = append(result, map[string]any{"start_index": start, "end_index": offset, "url": link, "title": link})
	}
	return result
}
