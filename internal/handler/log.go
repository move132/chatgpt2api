package handler

import (
	"net/http"
	"strings"
	"time"

	"github.com/basketikun/chatgpt2api/internal/repository"
	"github.com/basketikun/chatgpt2api/internal/service"
	"github.com/gin-gonic/gin"
)

type LogHandler struct{ service *service.LogService }

func NewLogHandler(service *service.LogService) *LogHandler { return &LogHandler{service: service} }
func (h *LogHandler) RegisterRoutes(router *gin.RouterGroup) {
	router.GET("/logs", h.list)
	router.POST("/logs/delete", h.deleteMany)
}
func (h *LogHandler) list(c *gin.Context) {
	page, size := intQuery(c.Query("page"), 1), intQuery(c.Query("page_size"), 20)
	page, size = max(page, 1), min(max(size, 1), 100)
	items, total, err := h.service.List(c.Request.Context(), c.Query("start_date"), c.Query("end_date"), strings.TrimSpace(c.Query("status")), page, size)
	now := time.Now().UTC()
	result := make([]LogResponse, 0, len(items))
	for _, item := range items {
		result = append(result, toLogResponse(item, now))
	}
	writeResult(c, gin.H{"items": result, "total": total, "page": page, "page_size": size, "server_time": now}, err)
}
func (h *LogHandler) deleteMany(c *gin.Context) {
	var body DeleteLogsRequest
	if err := c.ShouldBindJSON(&body); err != nil {
		writeError(c, http.StatusBadRequest, err)
		return
	}
	removed, err := h.service.Delete(c.Request.Context(), body.IDs)
	writeResult(c, gin.H{"removed": removed}, err)
}
func toLogResponse(item repository.Log, now time.Time) LogResponse {
	res := LogResponse{ID: item.ID, Time: item.Time, Summary: item.Summary, Detail: item.Detail}
	if status, _ := item.Detail["status"].(string); status == "running" {
		var elapsed int64
		if !item.Time.IsZero() {
			elapsed = max(int64(0), now.Sub(item.Time).Milliseconds())
		}
		if recorded := int64(item.DurationMS); recorded > elapsed {
			elapsed = recorded
		}
		res.ElapsedMS = &elapsed
	}
	return res
}

type LogResponse struct {
	ID        string         `json:"id"`
	Time      time.Time      `json:"time"`
	Summary   string         `json:"summary"`
	Detail    map[string]any `json:"detail"`
	ElapsedMS *int64         `json:"elapsed_ms,omitempty"`
}
type DeleteLogsRequest struct {
	IDs []string `json:"ids"`
}
