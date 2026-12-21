package service

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/basketikun/chatgpt2api/internal/repository"
	chatgpt "github.com/basketikun/chatgpt2api/internal/upstream"
)

// QueryMemory 查询指定账号在 ChatGPT 官网的记忆开关状态。
func (s *AccountService) QueryMemory(ctx context.Context, token string) (chatgpt.MemorySettings, repository.Account, error) {
	var settings chatgpt.MemorySettings
	item, err := s.withAccountBackend(ctx, token, func(client *chatgpt.OpenAIBackendAPI) error {
		var callErr error
		settings, callErr = client.MemorySettings(ctx)
		return callErr
	})
	return settings, item, err
}

var ErrMemoryStateMismatch = errors.New("记忆设置未生效")

// SetMemoryEnabled 开启或关闭指定账号在 ChatGPT 官网的记忆开关，并回读确认真实状态。
func (s *AccountService) SetMemoryEnabled(ctx context.Context, token string, enabled bool) (chatgpt.MemorySettings, repository.Account, error) {
	var settings chatgpt.MemorySettings
	item, err := s.withAccountBackend(ctx, token, func(client *chatgpt.OpenAIBackendAPI) error {
		if err := client.SetMemoryEnabled(ctx, enabled); err != nil {
			return err
		}
		var readErr error
		settings, readErr = client.MemorySettings(ctx)
		if readErr != nil {
			return fmt.Errorf("回读记忆状态失败: %w", readErr)
		}
		if settings.MemoryEnabled != enabled {
			state := "关闭"
			if settings.MemoryEnabled {
				state = "开启"
			}
			return fmt.Errorf("%w，回读状态为%s", ErrMemoryStateMismatch, state)
		}
		return nil
	})
	return settings, item, err
}

// ClearConversations 清空指定账号在 ChatGPT 官网的全部历史聊天记录。
func (s *AccountService) ClearConversations(ctx context.Context, token string) (repository.Account, error) {
	return s.withAccountBackend(ctx, token, func(client *chatgpt.OpenAIBackendAPI) error {
		return client.ClearConversations(ctx)
	})
}

// refreshTokenForEmail 按邮箱串行刷新，区分认证失败与临时网络错误。
func (s *AccountService) refreshTokenForEmail(ctx context.Context, email string, failedToken string, force bool, expiryWindow time.Duration) (string, bool, error) {
	if email == "" {
		return "", false, repository.ErrNotFound
	}
	mu := s.emailLock(email)
	mu.Lock()
	defer mu.Unlock()

	current, err := s.repo.AccountByEmail(ctx, email)
	if err != nil {
		return "", false, err
	}
	// 并发去重：若另一协程已完成刷新，直接复用新 token。
	if failedToken != "" && current.AccessToken != failedToken {
		return current.AccessToken, false, nil
	}
	if !force && expiryWindow > 0 && !tokenExpiresWithin(current.AccessToken, expiryWindow) {
		return current.AccessToken, false, nil
	}
	if current.RefreshToken == "" {
		return current.AccessToken, force, errors.New("账号未配置 refresh_token")
	}
	claims := tokenClaims(current.AccessToken)
	clientID, _ := claims["client_id"].(string)
	if clientID == "" {
		s.recordRefreshError(ctx, current.AccessToken, "refresh token failed: missing client_id")
		return current.AccessToken, force, errors.New("refresh token failed: missing client_id")
	}
	authBase := openAIAuthBase
	if s.oauthBaseURL != "" {
		authBase = s.oauthBaseURL
	}
	form := url.Values{"grant_type": {"refresh_token"}, "refresh_token": {current.RefreshToken}, "client_id": {clientID}}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, authBase+"/oauth/token", strings.NewReader(form.Encode()))
	if err != nil {
		return current.AccessToken, false, err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("User-Agent", openAIUserAgent)
	response, err := s.proxy.Client(current.Proxy, false, false).Do(req)
	if err != nil {
		s.recordRefreshError(ctx, current.AccessToken, err.Error())
		return current.AccessToken, false, err
	}
	defer response.Body.Close()
	body, err := io.ReadAll(response.Body)
	if err != nil {
		s.recordRefreshError(ctx, current.AccessToken, err.Error())
		return current.AccessToken, false, err
	}
	result := map[string]any{}
	_ = json.Unmarshal(body, &result)
	newToken, _ := result["access_token"].(string)
	if response.StatusCode != http.StatusOK || newToken == "" {
		detail, _ := result["error_description"].(string)
		if detail == "" {
			detail, _ = result["error"].(string)
		}
		if detail == "" {
			detail, _ = result["message"].(string)
		}
		if detail == "" {
			detail = string(body)
		}
		detail = truncateRunes(detail, 300)
		errMsg := fmt.Sprintf("oauth_refresh_http_%d: %s", response.StatusCode, detail)
		s.recordRefreshError(ctx, current.AccessToken, errMsg)
		lowerDetail := strings.ToLower(detail)
		definitive := response.StatusCode == http.StatusBadRequest || response.StatusCode == http.StatusUnauthorized ||
			(response.StatusCode == http.StatusForbidden && (strings.Contains(lowerDetail, "invalid_grant") || strings.Contains(lowerDetail, "invalid_token") || strings.Contains(lowerDetail, "revoked") || strings.Contains(lowerDetail, "refresh_token")))
		return current.AccessToken, definitive, errors.New(errMsg)
	}
	updated := current
	updated.AccessToken = newToken
	if value, _ := result["refresh_token"].(string); value != "" {
		updated.RefreshToken = value
	}
	if value, _ := result["id_token"].(string); value != "" {
		updated.IDToken = value
	}
	// 同步新 token 里的套餐、user_id、account_id、codex 声明（非破坏性，保留原邮箱防意外覆盖）。
	prevEmail := updated.Email
	prevType := updated.Type
	prevAcctID := updated.AccountID
	// 仅在新凭据未声明套餐时沿用已核实的套餐，明确的 free 表示已降级。
	if err := applyTokenClaimsWithDefaultPlan(&updated, prevType); err != nil {
		updated.Email = prevEmail
		updated.Type = prevType
		updated.AccountID = prevAcctID
	} else {
		if updated.Email == nil {
			updated.Email = prevEmail
		}
		if updated.AccountID == "" {
			updated.AccountID = prevAcctID
		}
	}
	updated.LastRefreshAt = stringPointer(time.Now().UTC().Format(time.RFC3339))
	updated.LastError = nil
	saved, _, err := s.repo.ReplaceAccountTokenIfMatches(ctx, current.ID, current.AccessToken, updated)
	if err != nil {
		s.recordRefreshError(ctx, current.AccessToken, err.Error())
		return current.AccessToken, false, err
	}
	return saved.AccessToken, false, nil
}

func (s *AccountService) newBackendAPI(item repository.Account, token string) *chatgpt.OpenAIBackendAPI {
	accountID := strings.TrimSpace(item.AccountID)
	if accountID == "" {
		accountID = tokenAccountID(token)
	}
	client := chatgpt.NewOpenAIBackendAPI(token, item.Proxy, s.proxy, s.proxy.config).WithAccountID(accountID)
	if s.backendBaseURL != "" {
		client.WithBaseURL(s.backendBaseURL)
	}
	return client
}

// withAccountBackend 在 401 后最多重试一次。临时网络异常不会改变账号状态。
func (s *AccountService) withAccountBackend(ctx context.Context, token string, fn func(client *chatgpt.OpenAIBackendAPI) error) (repository.Account, error) {
	email := tokenEmail(token)
	if email == "" {
		return repository.Account{}, repository.ErrNotFound
	}
	// 先按邮箱确认是否需要刷新，后续始终使用数据库中的最新账号。
	_, _, _ = s.refreshTokenForEmail(ctx, email, "", false, 24*time.Hour)
	item, err := s.repo.AccountByEmail(ctx, email)
	if err != nil {
		return repository.Account{}, err
	}
	active := item.AccessToken

	client := s.newBackendAPI(item, active)
	err = fn(client)
	if err != nil && invalidTokenError(err) {
		refreshed, authFailed, refreshErr := s.refreshTokenForEmail(ctx, email, active, true, 0)
		if refreshErr == nil && refreshed != "" && refreshed != active {
			item, err = s.repo.AccountByEmail(ctx, email)
			if err != nil {
				return repository.Account{}, err
			}
			active = refreshed
			client = s.newBackendAPI(item, active)
			err = fn(client)
		} else if !authFailed {
			// 刷新遇代理/网络抖动，不标记账号异常
			if refreshErr != nil {
				return repository.Account{}, refreshErr
			}
			return repository.Account{}, err
		}
	}
	if err != nil {
		if invalidTokenError(err) {
			s.MarkInvalidIfTokenMatches(ctx, item.ID, active, err.Error())
		}
		return repository.Account{}, err
	}
	return item, nil
}

func tokenAccountID(token string) string {
	auth, _ := tokenClaims(token)["https://api.openai.com/auth"].(map[string]any)
	accountID, _ := auth["chatgpt_account_id"].(string)
	return strings.TrimSpace(accountID)
}

func truncateRunes(s string, limit int) string {
	runes := []rune(s)
	if len(runes) <= limit {
		return s
	}
	return string(runes[:limit])
}
