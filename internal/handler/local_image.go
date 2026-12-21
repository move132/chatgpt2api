package handler

import (
	"context"
	"errors"
	"net/http"
	"net/url"
	"path"
	"strings"

	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/basketikun/chatgpt2api/internal/service"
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
		ctx := context.Background()
		if c != nil && c.Request != nil {
			ctx = c.Request.Context()
		}
		data, err := r.images.Bytes(ctx, rel)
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
	ctx := context.Background()
	if c != nil && c.Request != nil {
		ctx = c.Request.Context()
	}
	return decodeImage(ctx, reference)
}
