package protocol

import (
	"cmp"
	"encoding/json"
	"encoding/xml"
	"fmt"
	"github.com/basketikun/chatgpt2api/internal/config"
	"html"
	"regexp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

var searchURLPattern, callTags = regexp.MustCompile(`https?://[^\s)]+`), []string{"tool_call", "function_call", "invoke"}

type (
	M            = map[string]any
	SearchStream struct {
		ann, space     strings.Builder
		inAnn, started bool
	}
	ToolCall struct {
		Name      string
		Arguments M
	}
	toolXMLParameters struct {
		Text   string `xml:",chardata"`
		Values []struct {
			XMLName xml.Name
			Text    string `xml:",chardata"`
		} `xml:",any"`
	}
)

func iff[T any](ok bool, a, b T) T   { return config.Iff(ok, a, b) }
func do(ok bool, fns ...func())      { config.Do(ok, fns...) }
func each[T any](in []T, fn func(T)) { config.Each(in, fn) }
func toolRes(id, v any) string {
	s := ""
	switch x := v.(type) {
	case nil:
	case string:
		s = x
	case []any:
		s = cmp.Or(contentText(x), fmt.Sprint(v))
	case M:
		b, _ := json.Marshal(x)
		s = string(b)
	default:
		s = fmt.Sprint(v)
	}
	return "Tool result " + strVal(id) + ": " + s
}
func CleanSearchText(t string) string { var s SearchStream; return s.Push(t) }
func ResponseSearchRequested(b M) bool {
	return SearchRequested(b["tools"]) || SearchRequested([]any{b["tool_choice"]})
}
func HasUnsupportedTools(tools any, allow map[string]bool) bool {
	items, _ := tools.([]any)
	return slices.ContainsFunc(items, func(r any) bool { m, ok := r.(M); return ok && !allow[strVal(m["type"])] })
}
func SearchRequested(tools any) bool {
	items, _ := tools.([]any)
	return slices.ContainsFunc(items, func(r any) bool { m, _ := r.(M); return strings.Contains(strVal(m["type"]), "web_search") })
}
func WebSearchRequested(b M) bool {
	_, ok := b["web_search_options"].(M)
	m := strVal(b["model"])
	return ok || ResponseSearchRequested(b) || slices.ContainsFunc([]string{"gpt-4o-search-preview", "gpt-4o-mini-search-preview", "gpt-5-search-api"}, func(p string) bool { return m == p || strings.HasPrefix(m, p+"-") })
}
func MessagesFromInput(input, instructions any) []M {
	var out, t = ([]M)(nil), ""
	config.Steps(func() { t = contentText(instructions) }, func() { do(t != "", func() { out = append(out, M{"role": "system", "content": t}) }) })
	add := func(it M) {
		if (it["type"]) == ("function_call_output") {
			out = append(out, M{"role": "user", "content": toolRes(it["call_id"], it["output"])})
		} else if (it["type"]) == ("function_call") {
			out = append(out, M{"role": "assistant", "content": formatToolXML(strVal(it["name"]), it["arguments"])})
		} else {
			out = append(out, M{"role": firstStr(it["role"], "user"), "content": iff[any](it["content"] == nil, []any{it}, it["content"])})
		}
	}
	isPart := func(raw any) bool {
		m, ok := raw.(M)
		k := strVal(m["type"])
		return ok && (k == "input_text" || k == "output_text" || k == "input_image" || k == "image_url" || k == "image")
	}
	switch v := input.(type) {
	case string:
		out = append(out, M{"role": "user", "content": v})
	case []any:
		config.Alt(len(v) > 0 && !slices.ContainsFunc(v, func(r any) bool { return !isPart(r) }), func() { out = append(out, M{"role": "user", "content": v}) }, func() { each(v, func(r any) { it, ok := r.(M); do(ok, func() { add(it) }) }) })
	case M:
		add(v)
	}
	return out
}
func NormalizeChatMessages(messages []M) []M {
	out := make([]M, 0, len(messages))
	for _, m := range messages {
		calls, ok := m["tool_calls"].([]any)
		if m["role"] == "tool" {
			out = append(out, M{"role": "user", "content": toolRes(m["tool_call_id"], m["content"])})
		} else if ok && len(calls) > 0 {
			var sb strings.Builder
			sb.WriteString(contentText(m["content"]))
			for _, raw := range calls {
				var tc, fn, nm, args = M(nil), M(nil), "", any(nil)
				config.Steps(func() { tc, _ = raw.(M); fn, _ = tc["function"].(M); nm = firstStr(fn["name"], tc["name"]) }, func() { args = iff(fn["arguments"] != nil, fn["arguments"], tc["arguments"]) }, func() { do(nm != "", func() { sb.WriteString(formatToolXML(nm, args)) }) })
			}
			out = append(out, M{"role": firstStr(m["role"], "assistant"), "content": sb.String()})
		} else {
			out = append(out, iff(m["content"] == nil, M{"role": firstStr(m["role"], "user"), "content": ""}, m))
		}
	}
	return out
}
func AnthropicMessages(messages, system any) []M {
	out := MessagesFromInput(messages, system)
	for _, m := range out {
		parts, ok := m["content"].([]any)
		do(ok, func() {
			m["content"] = config.MapTo(parts, func(raw any) any {
				b, _ := raw.(M)
				return config.Lazy(b["type"] == "tool_use", func() any { return M{"type": "text", "text": formatToolXML(strVal(b["name"]), b["input"])} }, config.Lazy(b["type"] == "tool_result", func() any { return M{"type": "text", "text": toolRes(b["tool_use_id"], b["content"])} }, raw))
			})
		})
	}
	return out
}
func SearchQuery(messages []M) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i]["role"] == "user" {
			return contentText(messages[i]["content"])
		}
	}
	return ""
}
func contentText(value any) string {
	if s, ok := value.(string); ok {
		return s
	}
	var sb strings.Builder
	items, _ := value.([]any)
	each(items, func(raw any) { p, _ := raw.(M); t, ok := p["text"].(string); do(ok, func() { sb.WriteString(t) }) })
	return sb.String()
}
func strVal(v any) string {
	s, ok := v.(string)
	return iff(v == nil, "", config.Lazy(!ok, func() string { return fmt.Sprint(v) }, s))
}
func firstStr(vals ...any) string {
	for _, v := range vals {
		s := strVal(v)
		if s != "" {
			return s
		}
	}
	return ""
}
func formatToolXML(name string, args any) string {
	var s, ok, raw, _v0 = "", false, "", false
	config.Steps(func() { s, ok = args.(string); raw = iff(ok && strings.TrimSpace(s) != "", s, "{}") }, func() { _v0 = !ok && args != nil }, func() { do(_v0, func() { b, err := json.Marshal(args); config.Set(err == nil, &raw, string(b)) }) })
	return "<tool_calls><tool_call><tool_name>" + name + "</tool_name><parameters>" + raw + "</parameters></tool_call></tool_calls>"
}
func (s *SearchStream) Push(chunk string) string {
	if !s.inAnn && s.space.Len() == 0 && chunk != "" && !strings.ContainsRune(chunk, '\ue200') && strings.IndexFunc(chunk, unicode.IsSpace) < 0 {
		s.started = true
		return chunk
	}
	var out strings.Builder
	emit := func(r rune) {
		if unicode.IsSpace(r) {
			if s.started {
				s.space.WriteRune(r)
			}
			return
		}
		if s.space.Len() > 0 {
			sp := s.space.String()
			if strings.ContainsRune(".,;:!?。，；：！？、", r) {
				sp = strings.TrimRight(sp, " \t\n\f\r")
			}
			out.WriteString(sp)
			s.space.Reset()
		}
		out.WriteRune(r)
		s.started = true
	}
	for _, r := range chunk {
		if s.inAnn {
			if r == '\ue201' {
				for _, c := range searchLabel(s.ann.String()) {
					emit(c)
				}
				s.ann.Reset()
				s.inAnn = false
			} else {
				s.ann.WriteRune(r)
			}
		} else if r == '\ue200' {
			s.ann.Reset()
			s.inAnn = true
		} else {
			emit(r)
		}
	}
	return out.String()
}
func searchLabel(body string) string {
	kind, args, _ := strings.Cut(body, "\ue202")
	if strings.EqualFold(strings.TrimSpace(kind), "url") {
		var label, tail, link = "", "", ""
		config.Steps(func() { label, tail, _ = strings.Cut(args, "\ue202"); link, _, _ = strings.Cut(tail, "\ue202") }, func() { label, link = strings.TrimSpace(label), strings.TrimSpace(link) })
		return iff(label == "", link, iff(strings.HasPrefix(link, "http://") || strings.HasPrefix(link, "https://"), label+" ("+link+")", label))
	}
	for part := range strings.SplitSeq(args, "\ue202") {
		part = strings.TrimSpace(part)
		low := strings.ToLower(part)
		if part != "" && !strings.HasPrefix(low, "turn") && !strings.HasPrefix(low, "source") && strings.IndexFunc(part, func(r rune) bool { return r < '0' || r > '9' }) >= 0 {
			return part
		}
	}
	return ""
}
func SearchAnnotations(text string) []M {
	out, prev, offset := []M{}, 0, 0
	for _, idx := range searchURLPattern.FindAllStringIndex(text, -1) {
		link := strings.TrimRight(text[idx[0]:idx[1]], ".,;:!?。，；：！？、>]\"'")
		if link != "" && link != "http://" && link != "https://" {
			start := offset + utf8.RuneCountInString(text[prev:idx[0]])
			prev, offset = idx[0]+len(link), start+utf8.RuneCountInString(link)
			out = append(out, M{"start_index": start, "end_index": offset, "url": link, "title": link})
		}
	}
	return out
}
func WithToolPrompt(messages []M, tools, choice any) []M {
	var items, ok, cm, blocks, cs, mt, ctype, forced, must, req, _v6, _v7 = ([]any)(nil), false, M(nil), strings.Builder{}, "", "", "", "", false, "", "", ""
	config.Steps(func() { items, ok = tools.([]any); cm, _ = choice.(M) })
	return config.Lazy1(!ok || len(items) == 0 || choice == "none" || cm["type"] == "none", func() []M { return messages }, func() []M {
		for _, raw := range items {
			var t, fn, nm, enc, line, _v0, _v1, _v2, _v3, _v4, _v5 = M(nil), M(nil), "", ([]byte)(nil), "", any(nil), false, any(nil), "", "", ""
			config.Steps(func() { t, _ = raw.(M); fn, _ = t["function"].(M); nm = firstStr(fn["name"], t["name"]) }, func() { _v1 = fn["parameters"] != nil; _v2 = fn["parameters"] }, func() { _v0 = iff(_v1, _v2, iff(t["parameters"] != nil, t["parameters"], t["input_schema"])) }, func() { enc, _ = json.Marshal(_v0) }, func() { _v5 = "Tool: " + nm + "\nDescription: " + firstStr(fn["description"], t["description"]) }, func() { _v4 = _v5 + "\nParameters: "; _v3 = _v4 + string(enc); line = _v3 + "\n" }, func() { do(nm != "", func() { blocks.WriteString(line) }) })
		}
		return config.Lazy1(blocks.Len() == 0, func() []M { return messages }, func() []M {
			config.Steps(func() { cs, _ = choice.(string); mt, _ = cm["type"].(string) })
			fn, _ := cm["function"].(M)
			config.Steps(func() { ctype, forced = cmp.Or(cs, mt), firstStr(fn["name"], cm["name"]) }, func() { must = ctype == "any" || ctype == "tool" || ctype == "function" || ctype == "required" }, func() { _v7 = "You must call one or more provided tools." }, func() { _v6 = _v7 + iff(forced != "", " Call tool: "+forced+".", "") }, func() { req = iff(must, _v6, "Use a provided tool whenever it matches the request.") })
			return append([]M{{"role": "system", "content": "The client provides these tools:\n" + blocks.String() + req + "\nTo call tools, output only: <tool_calls><tool_call><tool_name>NAME</tool_name><parameters><PARAM>VALUE</PARAM></parameters></tool_call></tool_calls>"}}, messages...)
		})
	})
}
func ParseToolCalls(text string) []ToolCall {
	type xmlCall struct {
		ToolName   string            `xml:"tool_name"`
		Name       string            `xml:"name"`
		Function   string            `xml:"function"`
		Parameters toolXMLParameters `xml:"parameters"`
		Input      toolXMLParameters `xml:"input"`
		Arguments  toolXMLParameters `xml:"arguments"`
	}
	fixInner := func(s string) string {
		t := strings.TrimSpace(s)
		return config.Lazy1(strings.HasPrefix(t, "{"), func() string { return html.EscapeString(html.UnescapeString(t)) }, func() string {
			var sb strings.Builder
			for rem := t; strings.HasPrefix(rem, "<") && !strings.HasPrefix(rem, "</"); {
				var k, rest, ok, val, after, ok2, _v0 = "", "", false, "", "", false, ""
				config.Steps(func() { k, rest, ok = strings.Cut(rem[1:], ">"); val, after, ok2 = strings.Cut(rest, "</"+k+">") })
				if !ok || !ok2 || k == "" || strings.ContainsAny(k, " \t\r\n/<>") {
					return s
				}
				config.Steps(func() { _v0 = "<" + k + ">" + html.EscapeString(html.UnescapeString(val)) + "</" + k + ">" }, func() { sb.WriteString(_v0); rem = strings.TrimSpace(after) })
				if rem == "" {
					return sb.String()
				}
			}
			return s
		})
	}
	out := []ToolCall{}
	for rem := text; rem != ""; {
		var best, tag, end, chunk, name, params, args, _v0, _v1, _v2 = 0, "", 0, "", "", toolXMLParameters{}, M(nil), (func() int)(nil), false, (func())(nil)
		best, tag = -1, ""
		for _, t := range callTags {
			i := strings.Index(rem, "<"+t+">")
			do(i >= 0 && (best < 0 || i < best), func() { best, tag = i, t })
		}
		config.Steps(func() { _v0 = func() int { return strings.Index(rem[best:], "</"+tag+">") } }, func() { end = config.Lazy(best >= 0, _v0, -1) })
		if best < 0 || end < 0 {
			break
		}
		config.Steps(func() { chunk = rem[best : best+end+len(tag)+3]; rem = rem[best+end+len(tag)+3:] })
		for _, p := range []string{"parameters", "input", "arguments"} {
			open, closeT := "<"+p+">", "</"+p+">"
			var sb strings.Builder
			for {
				head, rest, ok := strings.Cut(chunk, open)
				if !ok {
					sb.WriteString(chunk)
					break
				}
				inner, tail, ok := strings.Cut(rest, closeT)
				if !ok {
					sb.WriteString(head + open + rest)
					break
				}
				config.Steps(func() { sb.WriteString(head + open + fixInner(inner) + closeT); chunk = tail })
			}
			chunk = sb.String()
		}
		var raw xmlCall
		config.Steps(func() { name = ""; _v1 = xml.Unmarshal([]byte(chunk), &raw) == nil }, func() { _v2 = func() { name = strings.TrimSpace(cmp.Or(raw.ToolName, raw.Name, raw.Function)) } }, func() { do(_v1, _v2) })
		if name == "" {
			continue
		}
		params = raw.Parameters
		for _, a := range []toolXMLParameters{raw.Input, raw.Arguments} {
			config.Set(strings.TrimSpace(params.Text) == "" && len(params.Values) == 0, &params, a)
		}
		args = M{}
		if json.Unmarshal([]byte(strings.TrimSpace(params.Text)), &args) != nil || args == nil {
			args = M{}
			for _, p := range params.Values {
				var v any
				args[p.XMLName.Local] = iff[any](json.Unmarshal([]byte(p.Text), &v) == nil, v, p.Text)
			}
		}
		out = append(out, ToolCall{Name: name, Arguments: args})
	}
	return out
}
func VisibleToolText(text string) string {
	if i := strings.Index(text, "<tool_calls"); i >= 0 {
		j := strings.Index(text[i:], "</tool_calls>")
		return config.Lazy(j >= 0, func() string { return VisibleToolText(text[:i] + text[i+j+len("</tool_calls>"):]) }, text[:i])
	}
	for _, tag := range callTags {
		open, closeT := "<"+tag+">", "</"+tag+">"
		i := strings.Index(text, open)
		if i >= 0 {
			j := strings.Index(text[i:], closeT)
			if j >= 0 && len(ParseToolCalls(text[i:i+j+len(closeT)])) > 0 {
				return VisibleToolText(text[:i] + text[i+j+len(closeT):])
			}
		}
	}
	return text
}
