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

func summarizeImageParameter(value any, fieldName string) any {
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
		if strings.HasPrefix(stripped, "data:image/") {
			header, _, _ := strings.Cut(stripped, ",")
			mediaType, _, _ := strings.Cut(header, ";")
			return map[string]any{
				"type":       "data_url",
				"media_type": mediaType,
				"length":     len(stripped),
			}
		}
		lowerField := strings.ToLower(fieldName)
		lowerVal := strings.ToLower(stripped)
		if imageParameterFields[lowerField] && !strings.HasPrefix(lowerVal, "http://") && !strings.HasPrefix(lowerVal, "https://") {
			return map[string]any{
				"type":   "inline_image_data",
				"length": len(stripped),
			}
		}
		return typed
	default:
		return value
	}
}

func requestHeaders(r *http.Request) map[string]any {
	headers := make(map[string]any, len(r.Header))
	for name, values := range r.Header {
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

func logIncomingImageEndpointRequest(c *gin.Context) {
	if c == nil || c.Request == nil {
		return
	}
	contentType := strings.ToLower(strings.TrimSpace(strings.Split(c.GetHeader("Content-Type"), ";")[0]))
	if contentType == "multipart/form-data" {
		if err := c.Request.ParseMultipartForm(32 << 20); err != nil || c.Request.MultipartForm == nil {
			logImageRequest(c.Request, map[string]any{}, nil)
			return
		}
		parameters := make(map[string]any, len(c.Request.MultipartForm.Value))
		for name, values := range c.Request.MultipartForm.Value {
			if len(values) == 1 {
				parameters[name] = summarizeImageParameter(values[0], name)
			} else if len(values) > 1 {
				items := make([]any, 0, len(values))
				for _, v := range values {
					items = append(items, summarizeImageParameter(v, name))
				}
				parameters[name] = items
			}
		}
		fileKeys := make([]string, 0, len(c.Request.MultipartForm.File))
		for key := range c.Request.MultipartForm.File {
			fileKeys = append(fileKeys, key)
		}
		sort.Strings(fileKeys)
		files := make([]map[string]any, 0)
		for _, field := range fileKeys {
			for _, hdr := range c.Request.MultipartForm.File[field] {
				files = append(files, map[string]any{
					"field":        field,
					"filename":     hdr.Filename,
					"content_type": hdr.Header.Get("Content-Type"),
					"size":         hdr.Size,
				})
			}
		}
		logImageRequest(c.Request, parameters, files)
		return
	}

	if c.Request.Body == nil {
		logImageRequest(c.Request, map[string]any{}, nil)
		return
	}
	raw, err := io.ReadAll(c.Request.Body)
	c.Request.Body = io.NopCloser(bytes.NewReader(raw))
	if err != nil || len(bytes.TrimSpace(raw)) == 0 {
		logImageRequest(c.Request, map[string]any{}, nil)
		return
	}
	var body any
	if err := json.Unmarshal(raw, &body); err != nil {
		logImageRequest(c.Request, map[string]any{}, nil)
		return
	}
	logImageRequest(c.Request, summarizeImageParameter(body, ""), nil)
}
