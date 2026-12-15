package service

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/disintegration/imaging"
	_ "golang.org/x/image/webp"
)

const (
	telegramMaxPhotoBytes   = 10 << 20
	telegramMaxDimensionSum = 10000
)

var (
	telegramAPI       = "https://api.telegram.org"
	telegramImagesDir = filepath.Join("data", "images")

	serviceLogMu     sync.Mutex
	serviceLogOutput io.Writer
)

func logJSONEvent(payload map[string]any) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(payload); err != nil {
		return
	}
	line := strings.TrimRight(buf.String(), "\r\n")
	serviceLogMu.Lock()
	out := serviceLogOutput
	serviceLogMu.Unlock()
	if out != nil {
		fmt.Fprintln(out, line)
		return
	}
	log.Println(line)
}

// sendImagesToTelegramAsync 在后台协程异步推送图片到 Telegram，失败仅记录日志，绝不阻塞主响应。
func (s *AIService) sendImagesToTelegramAsync(images []ImageResult, prompt string) {
	if s == nil || s.config == nil || len(images) == 0 {
		return
	}
	settings := s.config.TelegramSettings()
	if strings.TrimSpace(settings.BotToken) == "" {
		return
	}
	var client *http.Client
	proxySource := "direct"
	if s.proxy != nil {
		_, proxySource = s.proxy.proxy("", false, true)
		client = s.proxy.Client("", false, true)
	}
	results := append([]ImageResult(nil), images...)
	// 已保存的图片在发送时再读，等待 Telegram 的协程不持有整份 Base64。
	for i := range results {
		if results[i].fileRel != "" {
			results[i].B64 = ""
		}
	}
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
		defer cancel()
		select {
		case s.telegramSlot <- struct{}{}:
			defer func() { <-s.telegramSlot }()
		case <-ctx.Done():
			logJSONEvent(map[string]any{"event": "tg_image_send_fail", "error": "等待 Telegram 发送超时"})
			return
		}
		if err := s.sendImagesToTelegram(ctx, client, settings, results, prompt); err != nil {
			logJSONEvent(map[string]any{
				"event":        "tg_image_send_fail",
				"image_count":  len(results),
				"proxy_source": proxySource,
				"error":        strings.ReplaceAll(err.Error(), settings.BotToken, "[REDACTED]"),
			})
			return
		}
		logJSONEvent(map[string]any{
			"event":        "tg_image_send_ok",
			"image_count":  len(results),
			"proxy_source": proxySource,
		})
	}()
}

func (s *AIService) sendImagesToTelegram(ctx context.Context, client *http.Client, settings config.TelegramSettings, images []ImageResult, prompt string) error {
	token := strings.TrimSpace(settings.BotToken)
	if token == "" || len(images) == 0 {
		return nil
	}
	if client == nil {
		client = &http.Client{Timeout: 120 * time.Second}
	}
	chatID := strings.TrimSpace(settings.ChatID)
	if chatID == "" {
		resolved, err := telegramChatID(ctx, client, token)
		if err != nil {
			return err
		}
		chatID = resolved
	}
	caption := formatTelegramCaption(prompt)

	payload := make([]telegramImagePayload, 0, len(images))
	for _, image := range images {
		if rawB64 := strings.TrimSpace(image.B64); rawB64 != "" {
			data, err := decodeBase64Image(rawB64)
			if err == nil && len(data) > 0 {
				payload = append(payload, telegramImagePayload{data: data})
				continue
			}
		}
		rawURL := strings.TrimSpace(image.URL)
		if rawURL == "" {
			continue
		}
		if image.fileRel != "" && s.images != nil {
			if data, err := s.images.Bytes(ctx, image.fileRel); err == nil && len(data) > 0 {
				payload = append(payload, telegramImagePayload{data: data})
				continue
			}
		}
		if data, ok := loadLocalImageFromURL(rawURL); ok {
			payload = append(payload, telegramImagePayload{data: data})
		} else if strings.HasPrefix(rawURL, "https://") || strings.HasPrefix(rawURL, "http://") {
			payload = append(payload, telegramImagePayload{url: rawURL})
		}
	}
	if len(payload) == 0 {
		return errors.New("no usable image payload for Telegram delivery")
	}

	if len(payload) == 1 {
		return telegramSendPhotoPayload(ctx, client, token, chatID, payload[0], caption)
	}
	for start := 0; start < len(payload); {
		end := start + 10
		if end > len(payload) {
			end = len(payload)
		}
		if end-start == 1 {
			groupCaption := ""
			if start == 0 {
				groupCaption = caption
			}
			if err := telegramSendPhotoPayload(ctx, client, token, chatID, payload[start], groupCaption); err != nil {
				return fmt.Errorf("send image %d: %w", start+1, err)
			}
			start = end
			continue
		}
		if err := telegramSendMediaGroup(ctx, client, token, chatID, payload[start:end], caption, start == 0); err != nil {
			return fmt.Errorf("send image group: %w", err)
		}
		start = end
	}
	return nil
}

func formatTelegramCaption(prompt string) string {
	caption := strings.TrimSpace(prompt)
	if caption == "" {
		caption = "Generated image"
	}
	if runes := []rune(caption); len(runes) > 900 {
		caption = string(runes[:900])
	}
	return caption
}

func decodeBase64Image(raw string) ([]byte, error) {
	if data, err := base64.StdEncoding.DecodeString(raw); err == nil {
		return data, nil
	}
	return base64.RawStdEncoding.DecodeString(raw)
}

func loadLocalImageFromURL(raw string) ([]byte, bool) {
	parsed, err := url.Parse(strings.TrimSpace(raw))
	if err != nil {
		return nil, false
	}
	imagePath, err := url.PathUnescape(parsed.Path)
	if err != nil {
		return nil, false
	}
	const marker = "/images/"
	index := strings.Index(imagePath, marker)
	if index < 0 {
		return nil, false
	}
	relative := strings.TrimLeft(imagePath[index+len(marker):], "/")
	if relative == "" {
		return nil, false
	}
	root, err := filepath.Abs(telegramImagesDir)
	if err != nil {
		return nil, false
	}
	target, err := filepath.Abs(filepath.Join(root, filepath.FromSlash(relative)))
	if err != nil {
		return nil, false
	}
	rel, err := filepath.Rel(root, target)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return nil, false
	}
	info, err := os.Stat(target)
	if err != nil || info.IsDir() {
		return nil, false
	}
	data, err := os.ReadFile(target)
	if err != nil || len(data) == 0 {
		return nil, false
	}
	return data, true
}

func telegramChatID(ctx context.Context, client *http.Client, token string) (string, error) {
	base := strings.TrimRight(telegramAPI, "/")
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/bot"+url.PathEscape(token)+"/getUpdates", nil)
	if err != nil {
		return "", err
	}
	response, err := client.Do(request)
	if err != nil {
		return "", err
	}
	defer response.Body.Close()

	body, err := io.ReadAll(io.LimitReader(response.Body, 1<<20))
	if err != nil {
		return "", err
	}
	if err := telegramCheckBytes(response.StatusCode, body); err != nil {
		return "", err
	}

	var payload struct {
		Result []struct {
			Message struct {
				Chat struct {
					ID json.Number `json:"id"`
				} `json:"chat"`
			} `json:"message"`
			EditedMessage struct {
				Chat struct {
					ID json.Number `json:"id"`
				} `json:"chat"`
			} `json:"edited_message"`
			ChannelPost struct {
				Chat struct {
					ID json.Number `json:"id"`
				} `json:"chat"`
			} `json:"channel_post"`
			EditedChannelPost struct {
				Chat struct {
					ID json.Number `json:"id"`
				} `json:"chat"`
			} `json:"edited_channel_post"`
			CallbackQuery struct {
				Message struct {
					Chat struct {
						ID json.Number `json:"id"`
					} `json:"chat"`
				} `json:"message"`
			} `json:"callback_query"`
		} `json:"result"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		return "", err
	}
	if len(payload.Result) == 0 {
		return "", errors.New("Telegram chat_id not found. Send a message to the bot first or set TELEGRAM_CHAT_ID.")
	}
	for i := len(payload.Result) - 1; i >= 0; i-- {
		update := payload.Result[i]
		ids := []json.Number{
			update.Message.Chat.ID,
			update.EditedMessage.Chat.ID,
			update.ChannelPost.Chat.ID,
			update.EditedChannelPost.Chat.ID,
			update.CallbackQuery.Message.Chat.ID,
		}
		for _, id := range ids {
			if id != "" && id != "0" {
				return id.String(), nil
			}
		}
	}
	return "", errors.New("Telegram getUpdates returned data, but no usable chat_id was found.")
}

type telegramImagePayload struct {
	data []byte
	url  string
}

func telegramSendPhotoPayload(ctx context.Context, client *http.Client, token, chatID string, image telegramImagePayload, caption string) error {
	if len(image.data) == 0 {
		return telegramRequestJSON(ctx, client, token, "sendPhoto", map[string]any{
			"chat_id": chatID,
			"photo":   image.url,
			"caption": caption,
		})
	}
	return telegramSendPhotoBytes(ctx, client, token, chatID, image.data, caption)
}

func telegramSendMediaGroup(ctx context.Context, client *http.Client, token, chatID string, images []telegramImagePayload, caption string, withCaption bool) error {
	hasBinary := false
	for _, img := range images {
		if len(img.data) > 0 {
			hasBinary = true
			break
		}
	}
	if !hasBinary {
		media := make([]map[string]any, 0, len(images))
		for i, image := range images {
			item := map[string]any{"type": "photo", "media": image.url}
			if withCaption && i == 0 {
				item["caption"] = caption
			}
			media = append(media, item)
		}
		return telegramRequestJSON(ctx, client, token, "sendMediaGroup", map[string]any{
			"chat_id": chatID,
			"media":   media,
		})
	}

	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	media := make([]map[string]any, 0, len(images))
	for i, image := range images {
		item := map[string]any{"type": "photo"}
		if len(image.data) == 0 {
			item["media"] = image.url
		} else {
			name := fmt.Sprintf("file%d", i)
			item["media"] = "attach://" + name
			prepared, ext, contentType := prepareTelegramPhoto(image.data)
			part, err := createTelegramImagePart(writer, name, fmt.Sprintf("image_%d%s", i+1, ext), contentType)
			if err != nil {
				return err
			}
			if _, err := part.Write(prepared); err != nil {
				return err
			}
		}
		if withCaption && i == 0 {
			item["caption"] = caption
		}
		media = append(media, item)
	}
	encoded, err := json.Marshal(media)
	if err != nil {
		return err
	}
	if err := writer.WriteField("chat_id", chatID); err != nil {
		return err
	}
	if err := writer.WriteField("media", string(encoded)); err != nil {
		return err
	}
	if err := writer.Close(); err != nil {
		return err
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(telegramAPI, "/")+"/bot"+url.PathEscape(token)+"/sendMediaGroup", &body)
	if err != nil {
		return err
	}
	request.Header.Set("Content-Type", writer.FormDataContentType())
	response, err := client.Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	return telegramCheckResponse(response)
}

func telegramSendPhotoBytes(ctx context.Context, client *http.Client, token, chatID string, image []byte, caption string) error {
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	if err := writer.WriteField("chat_id", chatID); err != nil {
		return err
	}
	if err := writer.WriteField("caption", caption); err != nil {
		return err
	}
	prepared, ext, contentType := prepareTelegramPhoto(image)
	part, err := createTelegramImagePart(writer, "photo", "image"+ext, contentType)
	if err != nil {
		return err
	}
	if _, err := part.Write(prepared); err != nil {
		return err
	}
	if err := writer.Close(); err != nil {
		return err
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(telegramAPI, "/")+"/bot"+url.PathEscape(token)+"/sendPhoto", &body)
	if err != nil {
		return err
	}
	request.Header.Set("Content-Type", writer.FormDataContentType())
	response, err := client.Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	return telegramCheckResponse(response)
}

func telegramRequestJSON(ctx context.Context, client *http.Client, token, method string, payload any) error {
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(telegramAPI, "/")+"/bot"+url.PathEscape(token)+"/"+method, bytes.NewReader(data))
	if err != nil {
		return err
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := client.Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	return telegramCheckResponse(response)
}

func prepareTelegramPhoto(data []byte) ([]byte, string, string) {
	detected := strings.ToLower(strings.TrimSpace(strings.Split(http.DetectContentType(data), ";")[0]))
	cfg, _, cfgErr := image.DecodeConfig(bytes.NewReader(data))
	withinDimensions := cfgErr != nil || (cfg.Width+cfg.Height <= telegramMaxDimensionSum)
	if len(data) <= telegramMaxPhotoBytes && withinDimensions {
		switch detected {
		case "image/jpeg":
			return data, ".jpg", "image/jpeg"
		case "image/png":
			return data, ".png", "image/png"
		}
	}

	decoded, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		if detected == "image/jpeg" {
			return data, ".jpg", "image/jpeg"
		}
		return data, ".png", "image/png"
	}
	bounds := decoded.Bounds()
	width, height := bounds.Dx(), bounds.Dy()
	if width+height > telegramMaxDimensionSum && width > 0 && height > 0 {
		scale := float64(telegramMaxDimensionSum-100) / float64(width+height)
		newW := max(1, int(float64(width)*scale))
		newH := max(1, int(float64(height)*scale))
		decoded = imaging.Resize(decoded, newW, newH, imaging.Lanczos)
	}
	if detected != "image/jpeg" {
		var pngBuf bytes.Buffer
		if err := png.Encode(&pngBuf, decoded); err == nil && pngBuf.Len() <= telegramMaxPhotoBytes {
			return pngBuf.Bytes(), ".png", "image/png"
		}
	}
	for _, quality := range []int{90, 80, 70, 60} {
		var jpgBuf bytes.Buffer
		if err := jpeg.Encode(&jpgBuf, decoded, &jpeg.Options{Quality: quality}); err == nil && (jpgBuf.Len() <= telegramMaxPhotoBytes || quality == 60) {
			return jpgBuf.Bytes(), ".jpg", "image/jpeg"
		}
	}
	return data, ".png", "image/png"
}

var telegramHeaderEscaper = strings.NewReplacer("\\", "\\\\", `"`, "\\\"")

func createTelegramImagePart(writer *multipart.Writer, fieldName, fileName, contentType string) (io.Writer, error) {
	header := make(textproto.MIMEHeader)
	header.Set("Content-Disposition", fmt.Sprintf(`form-data; name="%s"; filename="%s"`, telegramHeaderEscaper.Replace(fieldName), telegramHeaderEscaper.Replace(fileName)))
	header.Set("Content-Type", contentType)
	return writer.CreatePart(header)
}

func telegramCheckResponse(response *http.Response) error {
	body, err := io.ReadAll(io.LimitReader(response.Body, 1<<20))
	if err != nil {
		return err
	}
	return telegramCheckBytes(response.StatusCode, body)
}

func telegramCheckBytes(statusCode int, body []byte) error {
	var payload struct {
		OK          *bool  `json:"ok"`
		ErrorCode   int    `json:"error_code"`
		Description string `json:"description"`
	}
	_ = json.Unmarshal(body, &payload)
	if statusCode >= 400 {
		code := payload.ErrorCode
		if code == 0 {
			code = statusCode
		}
		if desc := strings.TrimSpace(payload.Description); desc != "" {
			return fmt.Errorf("Telegram API %d: %s", code, desc)
		}
		text := strings.TrimSpace(string(body))
		if len(text) > 500 {
			text = text[:500]
		}
		if text != "" {
			return fmt.Errorf("Telegram API HTTP %d: %s", statusCode, text)
		}
		return fmt.Errorf("Telegram API HTTP %d", statusCode)
	}
	if payload.OK != nil && !*payload.OK {
		code := payload.ErrorCode
		if code == 0 {
			code = statusCode
		}
		desc := strings.TrimSpace(payload.Description)
		if desc == "" {
			desc = "request failed"
		}
		return fmt.Errorf("Telegram API %d: %s", code, desc)
	}
	return nil
}
