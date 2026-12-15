package handler

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/gin-gonic/gin"
)

var (
	handlerLogMu     sync.Mutex
	handlerLogOutput io.Writer
)

var imageParameterFields = map[string]bool{
	"image":    true,
	"image[]":  true,
	"images":   true,
	"images[]": true,
	"mask":     true,
	"mask[]":   true,
	"b64_json": true,
	"base64":   true,
	"data":     true,
}

const redacted = "[REDACTED]"

var imageFieldNormalizer = strings.NewReplacer("-", "", "_", "", ".", "", "[", "", "]", "")

func privateImageField(name string) bool {
	key := strings.ToLower(strings.TrimSpace(name))
	key = imageFieldNormalizer.Replace(key)
	return key == "key" || key == "auth" || key == "sig" || strings.Contains(key, "authorization") ||
		strings.Contains(key, "cookie") || strings.Contains(key, "token") || strings.Contains(key, "apikey") ||
		strings.Contains(key, "password") || strings.Contains(key, "secret") || strings.Contains(key, "signature")
}

func summarizeImageParameter(value any, fieldName string) any {
	if privateImageField(fieldName) {
		return redacted
	}
	switch typed := value.(type) {
	case map[string]any:
		result := make(map[string]any, len(typed))
		for key, item := range typed {
			result[key] = summarizeImageParameter(item, key)
		}
		return result
	case []any:
		result := make([]any, 0, len(typed))
		for _, item := range typed {
			result = append(result, summarizeImageParameter(item, fieldName))
		}
		return result
	case []string:
		result := make([]any, 0, len(typed))
		for _, item := range typed {
			result = append(result, summarizeImageParameter(item, fieldName))
		}
		return result
	case string:
		stripped := strings.TrimSpace(typed)
		prefix := strings.ToLower(stripped[:min(len(stripped), 11)])
		if strings.HasPrefix(prefix, "data:image/") {
			header, _, _ := strings.Cut(stripped[:min(len(stripped), 64)], ",")
			mediaType, _, _ := strings.Cut(header, ";")
			return map[string]any{
				"type":       "data_url",
				"media_type": mediaType,
				"length":     len(stripped),
			}
		}
		if strings.HasPrefix(prefix, "http://") || strings.HasPrefix(prefix, "https://") {
			u, err := url.Parse(stripped)
			if err != nil {
				return redacted
			}
			u.User, u.RawQuery, u.Fragment, u.ForceQuery = nil, "", "", false
			return u.String()
		}
		lowerField := strings.ToLower(fieldName)
		if imageParameterFields[lowerField] || lowerField == "image_url" {
			return map[string]any{
				"type":   "inline_image_data",
				"length": len(stripped),
			}
		}
		if len(stripped) > 4096 {
			return map[string]any{"type": "text", "length": len(stripped)}
		}
		return typed
	default:
		return value
	}
}

func requestHeaders(r *http.Request) map[string]any {
	headers := make(map[string]any, len(r.Header))
	for name, values := range r.Header {
		switch http.CanonicalHeaderKey(name) {
		case "Accept", "Accept-Encoding", "Content-Type", "Content-Length", "User-Agent":
		default:
			if privateImageField(name) {
				headers[name] = redacted
			}
			continue
		}
		switch len(values) {
		case 0:
			continue
		case 1:
			headers[name] = values[0]
		default:
			headers[name] = append([]string(nil), values...)
		}
	}
	return headers
}

func requestQueryParams(rawQuery string) [][]string {
	if rawQuery == "" {
		return [][]string{}
	}
	parts := strings.Split(rawQuery, "&")
	items := make([][]string, 0, len(parts))
	for _, part := range parts {
		if part == "" {
			continue
		}
		rawKey, rawVal, _ := strings.Cut(part, "=")
		key, err := url.QueryUnescape(rawKey)
		if err != nil {
			key = rawKey
		}
		val, err := url.QueryUnescape(rawVal)
		if err != nil {
			val = rawVal
		}
		if privateImageField(key) {
			val = redacted
		}
		items = append(items, []string{key, val})
	}
	return items
}

func requestClientHostPort(r *http.Request) (string, any) {
	if r.RemoteAddr == "" {
		return "", nil
	}
	host, portStr, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr, nil
	}
	if port, convErr := strconv.Atoi(portStr); convErr == nil {
		return host, port
	}
	return host, nil
}

func logImageRequest(r *http.Request, parameters any, files []map[string]any) {
	if r == nil {
		return
	}
	host, port := requestClientHostPort(r)
	payload := map[string]any{
		"event":        "image_generation_incoming_request",
		"method":       r.Method,
		"path":         r.URL.Path,
		"client_host":  host,
		"client_port":  port,
		"query_params": requestQueryParams(r.URL.RawQuery),
		"headers":      requestHeaders(r),
		"parameters":   parameters,
	}
	if len(files) > 0 {
		payload["files"] = files
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(payload); err != nil {
		return
	}
	line := strings.TrimRight(buf.String(), "\r\n")
	handlerLogMu.Lock()
	out := handlerLogOutput
	handlerLogMu.Unlock()
	if out != nil {
		fmt.Fprintln(out, line)
		return
	}
	log.Println(line)
}

func logImageJSONRequest(c *gin.Context, body map[string]any) {
	if c == nil {
		return
	}
	if body == nil {
		logImageRequest(c.Request, map[string]any{}, nil)
		return
	}
	logImageRequest(c.Request, summarizeImageParameter(body, ""), nil)
}

func logImageMultipartRequest(r *http.Request) {
	parameters := make(map[string]any, len(r.MultipartForm.Value))
	for name, values := range r.MultipartForm.Value {
		if len(values) == 1 {
			parameters[name] = summarizeImageParameter(values[0], name)
		} else {
			parameters[name] = summarizeImageParameter(values, name)
		}
	}
	fileKeys := make([]string, 0, len(r.MultipartForm.File))
	for key := range r.MultipartForm.File {
		fileKeys = append(fileKeys, key)
	}
	sort.Strings(fileKeys)
	var files []map[string]any
	for _, field := range fileKeys {
		for _, hdr := range r.MultipartForm.File[field] {
			files = append(files, map[string]any{
				"field": field, "filename": hdr.Filename,
				"content_type": hdr.Header.Get("Content-Type"), "size": hdr.Size,
			})
		}
	}
	logImageRequest(r, parameters, files)
}
