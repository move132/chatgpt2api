package handler

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"strings"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/repository"
	"github.com/basketikun/chatgpt2api/internal/service"
	chatgpt "github.com/basketikun/chatgpt2api/internal/upstream"
	"github.com/gin-gonic/gin"
)

type localImageResolver struct {
	uploads *service.UploadService
	images  *service.ImageService
	config  *config.Config
}

func newLocalImageResolver(uploads *service.UploadService, images *service.ImageService, cfg *config.Config) *localImageResolver {
	if uploads == nil && images == nil {
		return nil
	}
	return &localImageResolver{uploads: uploads, images: images, config: cfg}
}

func (r *localImageResolver) sameHost(c *gin.Context, host string) bool {
	if host == "" {
		return false
	}
	if c != nil && c.Request != nil && strings.EqualFold(host, c.Request.Host) {
		return true
	}
	if r != nil && r.config != nil {
		if parsed, err := url.Parse(r.config.Snapshot().BaseURL); err == nil && parsed.Host != "" && strings.EqualFold(host, parsed.Host) {
			return true
		}
	}
	return false
}

func (r *localImageResolver) basePathPrefix() string {
	if r == nil || r.config == nil {
		return ""
	}
	parsed, err := url.Parse(strings.TrimSpace(r.config.Snapshot().BaseURL))
	if err != nil {
		return ""
	}
	prefix := strings.TrimRight(parsed.Path, "/")
	if prefix == "" || !strings.HasPrefix(prefix, "/") {
		return ""
	}
	return prefix
}

func (r *localImageResolver) resolve(c *gin.Context, reference imageReference) (decodedImage, bool, error) {
	value := strings.TrimSpace(reference.Value)
	var imagePath string
	isRelative := strings.HasPrefix(value, "/")
	if isRelative {
		parsed, err := url.Parse(value)
		if err != nil {
			return decodedImage{}, true, errors.New("invalid local image URL")
		}
		imagePath = parsed.Path
	} else if strings.HasPrefix(value, "http://") || strings.HasPrefix(value, "https://") {
		parsed, err := url.Parse(value)
		if err != nil || !r.sameHost(c, parsed.Host) {
			return decodedImage{}, false, nil
		}
		imagePath = parsed.Path
	} else {
		return decodedImage{}, false, nil
	}
	if prefix := r.basePathPrefix(); prefix != "" {
		if local, ok := strings.CutPrefix(imagePath, prefix); ok && (strings.HasPrefix(local, "/api/uploads/") || strings.HasPrefix(local, "/images/")) {
			imagePath = local
		}
	}

	if strings.HasPrefix(imagePath, "/api/uploads/") {
		if r == nil || r.uploads == nil {
			return decodedImage{}, true, errors.New("参考图服务不可用")
		}
		ownerID := optionalOwnerID(c)
		if ownerID == "" {
			return decodedImage{}, true, service.ErrUnauthorized
		}
		name := strings.TrimPrefix(imagePath, "/api/uploads/")
		data, mimeType, err := r.uploads.Read(ownerID, name)
		if err != nil {
			return decodedImage{}, true, errors.New("参考图不存在或已过期")
		}
		filename := reference.Name
		if filename == "" {
			filename = name
		}
		return decodedImage{Data: data, Name: filename, MIME: mimeType}, true, nil
	}

	if strings.HasPrefix(imagePath, "/images/") {
		if r == nil || r.images == nil {
			if isRelative {
				return decodedImage{}, true, errors.New("参考图不存在或已过期")
			}
			return decodedImage{}, false, nil
		}
		rel := strings.TrimPrefix(imagePath, "/images/")
		reqCtx := context.Background()
		if c != nil && c.Request != nil {
			reqCtx = c.Request.Context()
		}
		data, err := r.images.Bytes(reqCtx, rel)
		if err != nil {
			return decodedImage{}, true, errors.New("参考图不存在或已过期")
		}
		mimeType := service.ContentType(rel)
		if !strings.HasPrefix(mimeType, "image/") {
			mimeType = http.DetectContentType(data)
		}
		filename := reference.Name
		if filename == "" {
			filename = path.Base(rel)
			if filename == "." || filename == "/" || filename == "" {
				filename = "image" + imageExtension(mimeType)
			}
		}
		return decodedImage{Data: data, Name: filename, MIME: mimeType}, true, nil
	}

	// 旧会话的 JPEG 裸 Base64 以 /9j/ 开头，留给原解码器处理。
	if isRelative && !strings.HasPrefix(value, "/9j/") {
		return decodedImage{}, true, errors.New("unsupported local image URL")
	}
	return decodedImage{}, false, nil
}

func optionalOwnerID(c *gin.Context) string {
	if c == nil {
		return ""
	}
	if value, ok := c.Get("identity"); ok {
		if item, ok := value.(service.Identity); ok {
			return item.ID
		}
	}
	return ""
}

func decodeImageForContext(c *gin.Context, reference imageReference, resolver *localImageResolver) (decodedImage, error) {
	if image, handled, err := resolver.resolve(c, reference); handled {
		return image, err
	}
	reqCtx := context.Background()
	if c != nil && c.Request != nil {
		reqCtx = c.Request.Context()
	}
	return decodeImage(reqCtx, reference)
}

func handleUploadPost(uploads *service.UploadService) gin.HandlerFunc {
	return func(c *gin.Context) {
		header, err := c.FormFile("file")
		if err != nil {
			var maxErr *http.MaxBytesError
			if errors.As(err, &maxErr) {
				writeError(c, http.StatusRequestEntityTooLarge, service.ErrUploadTooLarge)
				return
			}
			header, err = c.FormFile("image")
			if err != nil {
				if errors.As(err, &maxErr) {
					writeError(c, http.StatusRequestEntityTooLarge, service.ErrUploadTooLarge)
					return
				}
				writeError(c, http.StatusBadRequest, errors.New("请上传图片文件"))
				return
			}
		}
		if header.Size > service.MaxReferenceImageBytes {
			writeError(c, http.StatusRequestEntityTooLarge, service.ErrUploadTooLarge)
			return
		}
		file, err := header.Open()
		if err != nil {
			writeError(c, http.StatusBadRequest, err)
			return
		}
		defer file.Close()
		data, err := io.ReadAll(io.LimitReader(file, service.MaxReferenceImageBytes+1))
		if err != nil {
			writeError(c, http.StatusBadRequest, err)
			return
		}
		item, err := uploads.Save(identity(c).ID, data)
		if err != nil {
			switch {
			case errors.Is(err, service.ErrUploadTooLarge):
				writeError(c, http.StatusRequestEntityTooLarge, err)
			case errors.Is(err, service.ErrEmptyUpload), errors.Is(err, service.ErrInvalidImage):
				writeError(c, http.StatusBadRequest, err)
			case errors.Is(err, service.ErrUnauthorized):
				writeError(c, http.StatusUnauthorized, err)
			default:
				writeError(c, http.StatusInternalServerError, err)
			}
			return
		}
		c.JSON(http.StatusOK, item)
	}
}

func handleUploadGet(uploads *service.UploadService) gin.HandlerFunc {
	return func(c *gin.Context) {
		name := strings.TrimPrefix(c.Param("name"), "/")
		filePath, contentType, err := uploads.Path(identity(c).ID, name)
		if err != nil {
			if errors.Is(err, service.ErrUnauthorized) {
				writeError(c, http.StatusUnauthorized, err)
				return
			}
			if errors.Is(err, repository.ErrNotFound) || errors.Is(err, service.ErrInvalidUploadName) {
				writeError(c, http.StatusNotFound, errors.New("图片不存在"))
				return
			}
			writeError(c, http.StatusInternalServerError, err)
			return
		}
		file, err := os.Open(filePath)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				writeError(c, http.StatusNotFound, errors.New("图片不存在"))
				return
			}
			writeError(c, http.StatusInternalServerError, err)
			return
		}
		defer file.Close()
		info, err := file.Stat()
		if err != nil || info.IsDir() {
			writeError(c, http.StatusNotFound, errors.New("图片不存在"))
			return
		}
		c.Header("Content-Type", contentType)
		c.Header("Cache-Control", "private, max-age=31536000, immutable")
		c.Header("X-Content-Type-Options", "nosniff")
		c.Header("Vary", "Authorization")
		http.ServeContent(c.Writer, c.Request, name, info.ModTime(), file)
	}
}

type AccountResponse struct {
	AccessToken         string  `json:"access_token"`
	RefreshToken        string  `json:"refresh_token"`
	IDToken             string  `json:"id_token"`
	Email               *string `json:"email"`
	UserID              *string `json:"user_id"`
	AccountID           string  `json:"account_id"`
	Type                string  `json:"type"`
	IsCodex             bool    `json:"is_codex"`
	Status              string  `json:"status"`
	Quota               int     `json:"quota"`
	Proxy               string  `json:"proxy"`
	Remaining           int     `json:"remaining"`
	ResetAfter          *string `json:"reset_after"`
	Success             int     `json:"success"`
	Fail                int     `json:"fail"`
	LastUsedAt          *string `json:"last_used_at"`
	LastRefreshAt       *string `json:"last_refresh_at"`
	LastError           *string `json:"last_error"`
	CreatedAt           string  `json:"created_at"`
	ImageInflight       int     `json:"image_inflight"`
	UploadInflight      int     `json:"upload_inflight"`
	EffectiveStatus     string  `json:"effective_status"`
	CooldownKind        string  `json:"cooldown_kind"`
	ImageCooldownUntil  *string `json:"image_cooldown_until"`
	UploadCooldownUntil *string `json:"upload_cooldown_until"`
	CooldownReason      *string `json:"cooldown_reason"`
	DailyImageCount     int     `json:"daily_image_count"`
	DailyImageDate      string  `json:"daily_image_date"`
	DailyImageLimit     int     `json:"daily_image_limit"`
}

type accountView struct {
	mode       string
	dailyLimit int
	now        time.Time
}

func makeAccountView(accounts *service.AccountService) accountView {
	if accounts == nil || !accounts.DynamicScheduling() {
		return accountView{mode: "static"}
	}
	return accountView{mode: "dynamic", dailyLimit: accounts.DailyLimit(), now: time.Now().UTC()}
}

func unixToRFC3339Ptr(ts int64, nowUnix int64) *string {
	if ts <= nowUnix || ts <= 1 {
		return nil
	}
	s := time.Unix(ts, 0).UTC().Format(time.RFC3339)
	return &s
}

func (v accountView) response(item repository.Account) AccountResponse {
	resp := AccountResponse{
		AccessToken:     item.AccessToken,
		RefreshToken:    item.RefreshToken,
		IDToken:         item.IDToken,
		Email:           item.Email,
		UserID:          item.UserID,
		AccountID:       item.AccountID,
		Type:            item.Type,
		IsCodex:         item.IsCodex,
		Status:          item.Status,
		Quota:           item.Quota,
		Proxy:           item.Proxy,
		Remaining:       item.Remaining,
		ResetAfter:      item.ResetAfter,
		Success:         item.Success,
		Fail:            item.Fail,
		LastUsedAt:      item.LastUsedAt,
		LastRefreshAt:   item.LastRefreshAt,
		LastError:       item.LastError,
		CreatedAt:       item.CreatedAt,
		ImageInflight:   item.ImageInflight,
		EffectiveStatus: item.Status,
	}
	if v.mode == "dynamic" {
		resp.EffectiveStatus, resp.CooldownKind = item.EffectiveStatus(v.dailyLimit, v.now)
		resp.UploadInflight = item.UploadInflight
		resp.ImageCooldownUntil = unixToRFC3339Ptr(item.ImageCooldownUntil, v.now.Unix())
		resp.UploadCooldownUntil = unixToRFC3339Ptr(item.UploadCooldownUntil, v.now.Unix())
		resp.CooldownReason = item.CooldownReason
		resp.DailyImageCount = item.TodayImageCount(v.now)
		resp.DailyImageDate = repository.ShanghaiDay(v.now)
		resp.DailyImageLimit = v.dailyLimit
	}
	return resp
}

func (v accountView) responses(items []repository.Account) []AccountResponse {
	out := make([]AccountResponse, 0, len(items))
	for _, it := range items {
		out = append(out, v.response(it))
	}
	return out
}

func accountActionError(err error) error {
	if errors.Is(err, chatgpt.ErrTokenInvalidated) {
		return errors.New("账号令牌已失效，请重新登录或导入凭证")
	}
	return err
}
