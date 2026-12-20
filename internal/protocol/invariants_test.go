package protocol

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
	"testing/quick"
)

// TestFormalInvariantI5_SearchAnnotationsRuneSliceIdentity formally verifies Invariant I5a:
// For any UTF-8 string containing arbitrary multi-byte CJK, 4-byte emoji runes,
// parenthesized citation links `(https://...)`, and trailing punctuation:
//  1. 0 <= start_index < end_index <= len([]rune(text))
//  2. string([]rune(text)[start_index:end_index]) == annotation["url"]
//  3. Annotations are strictly monotonically ordered and non-overlapping
//  4. Trailing punctuation ().,;:!?。，；：！？) is never absorbed into the URL.
func TestFormalInvariantI5_SearchAnnotationsRuneSliceIdentity(t *testing.T) {
	puncts := []string{")", ").", "。", "，", "！", "？", ";", ":", ",", "!"}
	emojis := []string{"🚀", "🧪", "👨‍👩‍👧‍👦", "中文测试", "🔥"}
	if err := quick.Check(func(prefix, mid string, pIdx, eIdx uint8, nURLs uint8) bool {
		var sb strings.Builder
		sb.WriteString(emojis[int(eIdx)%len(emojis)])
		sb.WriteString(prefix)
		cnt := int(nURLs%4) + 1
		for i := range cnt {
			u := fmt.Sprintf("https://docs.example.com/path-%d/page_%d", i, int(pIdx)+i)
			p := puncts[(int(pIdx)+i)%len(puncts)]
			sb.WriteString(" (" + u + p + " " + mid + " ")
		}
		text := sb.String()
		runes := []rune(text)
		anns := SearchAnnotations(text)
		if len(anns) < cnt {
			return false
		}
		prevEnd := 0
		for _, a := range anns {
			start, ok1 := a["start_index"].(int)
			end, ok2 := a["end_index"].(int)
			u, ok3 := a["url"].(string)
			if !ok1 || !ok2 || !ok3 || start < prevEnd || start >= end || end > len(runes) {
				return false
			}
			if string(runes[start:end]) != u {
				return false
			}
			for _, bad := range puncts {
				if strings.HasSuffix(u, bad) {
					return false
				}
			}
			prevEnd = end
		}
		return true
	}, &quick.Config{MaxCount: 600}); err != nil {
		t.Fatal(err)
	}
}

// TestFormalInvariantI5_SearchStreamChunkSplitInvariance formally verifies Invariant I5b:
// Arbitrary chunk boundaries (including 1-rune splits inside \ue200...\ue201 private-use
// citation markers and whitespace runs before CJK/ASCII punctuation) produce identical
// output to batch CleanSearchText(full).
func TestFormalInvariantI5_SearchStreamChunkSplitInvariance(t *testing.T) {
	if err := quick.Check(func(a, label, b string, splits []uint8) bool {
		clean := func(s string) string {
			return strings.NewReplacer("\ue200", "", "\ue201", "", "\ue202", "").Replace(s)
		}
		a, label, b = clean(a), strings.TrimSpace(clean(label)), clean(b)
		if label == "" {
			label = "Wiki"
		}
		full := a + " \ue200url\ue202" + label + "\ue202https://example.org/item\ue201 。 " + b
		runes := []rune(full)
		var stream SearchStream
		var got strings.Builder
		pos := 0
		for idx := 0; pos < len(runes); idx++ {
			step := 1
			if len(splits) > 0 {
				step = int(splits[idx%len(splits)]%7) + 1
			}
			end := min(len(runes), pos+step)
			got.WriteString(stream.Push(string(runes[pos:end])))
			pos = end
		}
		return got.String() == CleanSearchText(full)
	}, &quick.Config{MaxCount: 600}); err != nil {
		t.Fatal(err)
	}
}

// TestFormalInvariantI6_ToolXMLRoundTripAndUnclosedTagSafety formally verifies Invariant I6:
//  1. JSON and XML tool arguments containing raw `<`, `>`, `&` round-trip through
//     ParseToolCalls without XML parse failure or corruption.
//  2. Unclosed or malformed `<tool_call>` / `<function_call>` / `<invoke>` tags
//     never trigger negative slice bounds (`rem[best:]` when `best == -1`) or panics.
//  3. VisibleToolText removes all tool-call blocks while preserving prose prefix/suffix.
func TestFormalInvariantI6_ToolXMLRoundTripAndUnclosedTagSafety(t *testing.T) {
	// 1. JSON argument round-trip with arbitrary `<`, `>`, `&` characters.
	if err := quick.Check(func(expr, proseBefore, proseAfter string) bool {
		safeText := func(s string) string {
			for _, tag := range []string{"<tool_calls", "</tool_calls>", "<tool_call>", "</tool_call>", "<function_call>", "</function_call>", "<invoke>", "</invoke>", "</parameters>", "<parameters>"} {
				s = strings.ReplaceAll(s, tag, "")
			}
			return s
		}
		expr, proseBefore, proseAfter = safeText(expr), safeText(proseBefore), safeText(proseAfter)
		payload := M{"query": "a < b && c > d: " + expr, "count": float64(3)}
		rawJSON, _ := json.Marshal(payload)
		msg := proseBefore + "<tool_calls><tool_call><tool_name>run_sql</tool_name><parameters>" + string(rawJSON) + "</parameters></tool_call></tool_calls>" + proseAfter
		calls := ParseToolCalls(msg)
		if len(calls) != 1 || calls[0].Name != "run_sql" || !reflect.DeepEqual(calls[0].Arguments, payload) {
			return false
		}
		vis := VisibleToolText(msg)
		return vis == strings.TrimSpace(proseBefore+proseAfter)
	}, &quick.Config{MaxCount: 500}); err != nil {
		t.Fatal(err)
	}

	// 2. XML sub-element parameter fallback over W3C XML 1.0 valid Char domain,
	// plus explicit counterexample verification for XML 1.0 illegal control char U+0004.
	if badCalls := ParseToolCalls("<tool_call><name>eval</name><parameters><expr>bad\x04char</expr></parameters></tool_call>"); len(badCalls) != 0 {
		t.Fatalf("expected XML 1.0 illegal control char U+0004 counterexample to be rejected by XML parser, got %#v", badCalls)
	}
	if err := quick.Check(func(val string) bool {
		val = strings.Map(func(r rune) rune {
			if r == 0x09 || r == 0x0A || r == 0x0D || (r >= 0x20 && r <= 0xD7FF) || (r >= 0xE000 && r <= 0xFFFD) || (r >= 0x10000 && r <= 0x10FFFF) {
				return r
			}
			return -1
		}, val)
		val = strings.NewReplacer("<", " < ", ">", " > ", "</", " ").Replace(val)
		xmlMsg := "<tool_call><name>eval</name><parameters><expr>x < 10 & y > 2 " + val + "</expr></parameters></tool_call>"
		calls := ParseToolCalls(xmlMsg)
		return len(calls) == 1 && calls[0].Name == "eval" && strings.Contains(fmt.Sprint(calls[0].Arguments["expr"]), "x < 10 & y > 2")
	}, &quick.Config{MaxCount: 300}); err != nil {
		t.Fatal(err)
	}

	// 3. Adversarial malformed / unclosed tag fuzzing (regression test for best == -1 slice bounds panic).
	fragments := []string{"<tool_calls>", "</tool_calls>", "<tool_call>", "</tool_call>", "<invoke>", "<parameters>", "a<b", "&amp;", "plain"}
	if err := quick.Check(func(picks []uint8) bool {
		var sb strings.Builder
		for _, p := range picks {
			sb.WriteString(fragments[int(p)%len(fragments)])
		}
		_ = ParseToolCalls(sb.String())
		_ = VisibleToolText(sb.String())
		return true
	}, &quick.Config{MaxCount: 600}); err != nil {
		t.Fatal(err)
	}
}

// TestProperty_WithToolPromptChoiceInvariant verifies `tool_choice: "none"` never
// injects tool definitions while forced string/object tool choices never panic.
func TestProperty_WithToolPromptChoiceInvariant(t *testing.T) {
	tools := []any{M{"type": "function", "function": M{"name": "lookup", "description": "find item", "parameters": M{"type": "object"}}}}
	if err := quick.Check(func(userMsg, forcedName string, mode uint8) bool {
		cleanName := strings.Map(func(r rune) rune {
			if (r >= 'a' && r <= 'z') || r == '_' {
				return r
			}
			return -1
		}, strings.ToLower(forcedName))
		if cleanName == "" {
			cleanName = "lookup"
		}
		base := []M{{"role": "user", "content": userMsg}}
		// Mode "none" must return messages unmodified without tool XML instructions.
		noneOut := WithToolPrompt(base, tools, "none")
		if len(noneOut) != 1 || noneOut[0]["content"] != userMsg {
			return false
		}
		var choice any
		switch mode % 3 {
		case 0:
			choice = cleanName
		case 1:
			choice = M{"type": "function", "function": M{"name": cleanName}}
		default:
			choice = "required"
		}
		out := WithToolPrompt(base, tools, choice)
		return len(out) >= 2 && strings.Contains(fmt.Sprint(out[0]["content"]), "tool_calls")
	}, &quick.Config{MaxCount: 300}); err != nil {
		t.Fatal(err)
	}
}
