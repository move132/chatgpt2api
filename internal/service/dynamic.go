package service

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/basketikun/chatgpt2api/internal/repository"
	chatgpt "github.com/basketikun/chatgpt2api/internal/upstream"
)

var (
	ErrInvalidAccountStatus      = errors.New("账号状态无效")
	ErrMemoryStateMismatch       = errors.New("记忆设置未生效")
	ErrDynamicSchedulingDisabled = errors.New("仅动态调度模式支持解除冷却")
)

func stringPointer(s string) *string { return &s }

func truncateRunes(s string, limit int) string {
	runes := []rune(s)
	if len(runes) <= limit {
		return s
	}
	return string(runes[:limit])
}

func validateAccountStatus(status any, dynamic bool) error {
	switch status {
	case "正常", "异常", "禁用":
		return nil
	case "限流":
		if !dynamic {
			return nil
		}
	}
	if dynamic {
		return fmt.Errorf("%w，动态模式仅支持正常、异常或禁用", ErrInvalidAccountStatus)
	}
	return fmt.Errorf("%w，静态模式仅支持正常、限流、异常或禁用", ErrInvalidAccountStatus)
}

func tokenExpiresWithin(token string, window time.Duration) bool {
	expiry, _ := tokenClaims(token)["exp"].(float64)
	return expiry > 0 && time.Until(time.Unix(int64(expiry), 0)) <= window
}

func tokenAccountID(token string) string {
	auth, _ := tokenClaims(token)["https://api.openai.com/auth"].(map[string]any)
	accountID, _ := auth["chatgpt_account_id"].(string)
	return strings.TrimSpace(accountID)
}

func refreshKeepaliveAnchor(item repository.Account) time.Time {
	if item.LastRefreshAt != nil {
		if t := fileTime(*item.LastRefreshAt); !t.IsZero() {
			return t
		}
	}
	if iat, _ := tokenClaims(item.AccessToken)["iat"].(float64); iat > 0 {
		return time.Unix(int64(iat), 0)
	}
	return fileTime(item.CreatedAt)
}

func refreshKeepaliveDue(item repository.Account, now time.Time) bool {
	anchor := refreshKeepaliveAnchor(item)
	return anchor.IsZero() || !anchor.Add(3*24*time.Hour).After(now)
}

// WithUpstreamBaseURLs 允许在测试中覆盖 ChatGPT 后端与 OAuth 刷新服务地址。
func (s *AccountService) WithUpstreamBaseURLs(backendBaseURL string, oauthBaseURL string) *AccountService {
	s.backendBaseURL = strings.TrimRight(strings.TrimSpace(backendBaseURL), "/")
	s.oauthBaseURL = strings.TrimRight(strings.TrimSpace(oauthBaseURL), "/")
	return s
}

func (s *AccountService) emailLock(email string) *sync.Mutex {
	key := strings.ToLower(strings.TrimSpace(email))
	s.locksMu.Lock()
	defer s.locksMu.Unlock()
	if s.locks == nil {
		s.locks = map[string]*sync.Mutex{}
	}
	mu, ok := s.locks[key]
	if !ok {
		mu = &sync.Mutex{}
		s.locks[key] = mu
	}
	return mu
}

func (s *AccountService) recordRefreshError(ctx context.Context, token string, msg string) {
	email := tokenEmail(token)
	if email == "" {
		return
	}
	_, _ = s.repo.UpdateAccount(ctx, email, M{"last_error": redactProxy(msg)})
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
	prevEmail := updated.Email
	prevType := updated.Type
	prevAcctID := updated.AccountID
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

// withAccountBackend 在 401 后最多重试一次。临时网络异常不会改变账号状态。
func (s *AccountService) withAccountBackend(ctx context.Context, token string, fn func(client *chatgpt.OpenAIBackendAPI) error) (repository.Account, error) {
	email := tokenEmail(token)
	if email == "" {
		return repository.Account{}, repository.ErrNotFound
	}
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

func (s *AccountService) RefreshTokenAfter401(ctx context.Context, lease repository.ImageLease) (string, bool, error) {
	if lease.Email == "" {
		return "", true, errors.New("账号缺少邮箱信息")
	}
	return s.refreshTokenForEmail(ctx, lease.Email, lease.AccessToken, true, 0)
}

// RefreshAfterUnauthorized 仅对确定的认证失败返回 true，调用方据此决定是否标记账号。
func (s *AccountService) RefreshAfterUnauthorized(ctx context.Context, token string) (string, bool, error) {
	return s.refreshTokenForEmail(ctx, tokenEmail(token), token, true, 0)
}

// MarkInvalidIfTokenMatches 仅当数据库中该账号仍持有失效的 failedToken 时才执行删除/标异常，
// 防止并发旧 401 响应破坏刚刚刷新或重新导入的新凭据。
func (s *AccountService) MarkInvalidIfTokenMatches(ctx context.Context, id int64, failedToken string, reason string) {
	if s.proxy != nil && s.proxy.config != nil && s.proxy.config.Snapshot().Account.AutoRemoveInvalid {
		_ = s.repo.DeleteAccountIfTokenMatches(ctx, id, failedToken)
		return
	}
	_, _ = s.repo.MarkAccountAbnormalIfTokenMatches(ctx, id, failedToken, redactProxy(reason))
}

// DynamicScheduling 空配置及老配置保持静态额度模式。
func (s *AccountService) DynamicScheduling() bool {
	return s.proxy != nil && s.proxy.config != nil && s.proxy.config.Snapshot().Image.SchedulingMode == "dynamic"
}

func (s *AccountService) DailyLimit() int {
	if s.proxy == nil || s.proxy.config == nil {
		return 0
	}
	image := s.proxy.config.Snapshot().Image
	if image.SchedulingMode != "dynamic" {
		return 0
	}
	return max(0, image.AccountDailyLimit)
}

// PrepareImageScheduling 只有明确切换到动态模式才将旧版的“限流”状态转为可探活的账号。
func (s *AccountService) PrepareImageScheduling(ctx context.Context) error {
	s.schedulingMu.Lock()
	defer s.schedulingMu.Unlock()
	if !s.DynamicScheduling() {
		return nil
	}
	return s.repo.RecoverLegacyLimitedAccounts(ctx)
}

func (s *AIService) PrepareImageScheduling(ctx context.Context) error {
	if s.accounts == nil {
		return nil
	}
	return s.accounts.PrepareImageScheduling(ctx)
}

func (s *AccountService) ClearCooldown(ctx context.Context, token string) (repository.Account, error) {
	if !s.DynamicScheduling() {
		return repository.Account{}, ErrDynamicSchedulingDisabled
	}
	return s.repo.ClearAccountCooldown(ctx, tokenEmail(token))
}

func (s *AccountService) ImageCapacity(ctx context.Context, routes []string, plans []string, needUpload bool) (int, error) {
	now := time.Now().UTC()
	filter := repository.ImageSelectFilter{
		Routes:     routes,
		Plans:      plans,
		NeedUpload: needUpload,
		DailyLimit: s.DailyLimit(),
		NowUnix:    now.Unix(),
		Today:      repository.ShanghaiDay(now),
	}
	return s.repo.ImageCapacity(ctx, filter, max(1, s.proxy.config.Snapshot().Image.AccountConcurrency))
}

func (s *AccountService) EarliestImageRecovery(ctx context.Context, routes []string, plans []string, needUpload bool) (int64, error) {
	now := time.Now().UTC()
	filter := repository.ImageSelectFilter{
		Routes:     routes,
		Plans:      plans,
		NeedUpload: needUpload,
		DailyLimit: s.DailyLimit(),
		NowUnix:    now.Unix(),
		Today:      repository.ShanghaiDay(now),
	}
	return s.repo.EarliestImageRecovery(ctx, filter)
}

func (s *AccountService) checkImageAuthorization(ctx context.Context, filter repository.ImageSelectFilter) error {
	if !filter.HasRestriction() {
		return nil
	}
	authorized, err := s.repo.HasAuthorizedImageAccount(ctx, filter)
	if err != nil || authorized {
		return err
	}
	return &ImageError{
		Err:    errors.New("no available image account for authorized plans/routes"),
		Status: http.StatusForbidden,
		Type:   "permission_error",
		Code:   "no_authorized_image_account",
	}
}

// 刷新后重新核对套餐。线路变化时必须重新分配，避免沿用旧线路的上传并发计数。
func (s *AccountService) refreshedLeaseAccount(ctx context.Context, lease repository.ImageLease, plans []string) (repository.Account, bool, error) {
	current, err := s.repo.AccountByID(ctx, lease.AccountID)
	if err != nil {
		return repository.Account{}, false, err
	}
	valid := current.Status == "正常" && current.IsCodex == lease.IsCodex && (len(plans) == 0 || slices.Contains(plans, current.Type))
	return current, valid, nil
}

// AcquireImageLease 在动态模式下按冷却状态、上传限制和日上限分配账号。
func (s *AccountService) AcquireImageLease(ctx context.Context, routes []string, plans []string, needUpload bool, excludedIDs []int64) (repository.ImageLease, error) {
	const maxWaitTicks = 15
	image := s.proxy.config.Snapshot().Image
	concurrency := max(1, image.AccountConcurrency)
	dailyLimit := max(0, image.AccountDailyLimit)

	for waits := 0; ; {
		now := time.Now().UTC()
		filter := repository.ImageSelectFilter{
			Routes:      routes,
			Plans:       plans,
			NeedUpload:  needUpload,
			DailyLimit:  dailyLimit,
			NowUnix:     now.Unix(),
			Today:       repository.ShanghaiDay(now),
			ExcludedIDs: excludedIDs,
		}
		lease, acquired, err := s.repo.AcquireDynamicImageAccount(ctx, filter, concurrency)
		if err != nil {
			return repository.ImageLease{}, err
		}
		if acquired {
			if tokenExpiresWithin(lease.AccessToken, 5*time.Minute) {
				if next, _, refreshErr := s.refreshTokenForEmail(ctx, lease.Email, "", false, 5*time.Minute); refreshErr == nil && next != "" && next != lease.AccessToken {
					updated, valid, err := s.refreshedLeaseAccount(ctx, lease, plans)
					if !valid {
						s.FinishImageLease(ctx, lease, repository.ImageOutcome{Kind: repository.ImageOutcomeReleaseOnly})
						if err != nil {
							return repository.ImageLease{}, err
						}
						continue
					}
					lease.AccessToken, lease.AccountIDHeader = updated.AccessToken, updated.AccountID
					lease.Type, lease.Proxy = updated.Type, updated.Proxy
				}
			}
			return lease, nil
		}

		available, err := s.repo.DynamicImageAccountAvailable(ctx, filter)
		if err != nil {
			return repository.ImageLease{}, err
		}
		if !available {
			authFilter := filter
			authFilter.ExcludedIDs = nil
			if err := s.checkImageAuthorization(ctx, authFilter); err != nil {
				return repository.ImageLease{}, err
			}
			retryAfter, _ := s.repo.EarliestImageRecovery(ctx, authFilter)
			msg := "no available image quota"
			if retryAfter > 0 {
				msg = fmt.Sprintf("no available image quota (earliest account recovers in %ds)", retryAfter)
			}
			return repository.ImageLease{}, &ImageError{
				Err:        errors.New(msg),
				Status:     http.StatusTooManyRequests,
				Type:       "insufficient_quota",
				Code:       "insufficient_quota",
				RetryAfter: int(retryAfter),
			}
		}

		waits++
		if waits > maxWaitTicks {
			return repository.ImageLease{}, &ImageError{
				Err:        errors.New("all image accounts are currently busy"),
				Status:     http.StatusTooManyRequests,
				Type:       "rate_limit_error",
				Code:       "rate_limit_exceeded",
				RetryAfter: 5,
			}
		}
		select {
		case <-ctx.Done():
			return repository.ImageLease{}, ctx.Err()
		case <-time.After(time.Second):
		}
	}
}

func (s *AccountService) FinishImageLease(ctx context.Context, lease repository.ImageLease, outcome repository.ImageOutcome) {
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	if _, err := s.repo.FinishImageLease(ctx, lease, outcome); err != nil {
		log.Printf("图片账号租约结算失败 (account=%s kind=%d): %v", lease.Email, outcome.Kind, err)
	}
}

func (s *AccountService) RefreshScheduled(ctx context.Context) error {
	if s.DynamicScheduling() {
		return s.refreshDynamicScheduled(ctx)
	}
	items, err := repository.All[Acc](s.repo.DB(ctx).Order("id"))
	if err != nil {
		return err
	}
	now := time.Now().UTC()
	expiring := map[string]bool{}
	checks := []string{}
	keepalive := []repository.Account{}
	for _, item := range items {
		if item.Status == "正常" || item.Status == "限流" {
			checks = append(checks, item.AccessToken)
			if tokenExpiresWithin(item.AccessToken, 24*time.Hour) && item.RefreshToken != "" {
				expiring[item.AccessToken] = true
			}
		}
		if item.RefreshToken != "" && item.Status != "禁用" && refreshKeepaliveDue(item, now) {
			keepalive = append(keepalive, item)
		}
	}
	if len(checks) > 0 {
		s.Refresh(ctx, checks)
	}
	sort.Slice(keepalive, func(i, j int) bool {
		return refreshKeepaliveAnchor(keepalive[i]).Before(refreshKeepaliveAnchor(keepalive[j]))
	})
	count := 0
	for _, item := range keepalive {
		if count == 3 {
			break
		}
		if expiring[item.AccessToken] {
			continue
		}
		_, _ = s.RefreshToken(ctx, item.AccessToken, true)
		count++
	}
	return nil
}

// 动态模式只刷新临期账号、定期保活并低频同步套餐。
func (s *AccountService) refreshDynamicScheduled(ctx context.Context) error {
	items, err := repository.All[Acc](s.repo.DB(ctx).Order("id"))
	if err != nil {
		return err
	}
	now := time.Now().UTC()
	expiring := []repository.Account{}
	keepalive := []repository.Account{}
	after := s.planSyncAfter.Load()
	var firstFree, nextFree int64
	for _, item := range items {
		if item.Email == nil || item.Status == "禁用" {
			continue
		}
		if item.RefreshToken != "" && tokenExpiresWithin(item.AccessToken, 24*time.Hour) {
			expiring = append(expiring, item)
		} else if item.RefreshToken != "" && refreshKeepaliveDue(item, now) {
			keepalive = append(keepalive, item)
		}
		if item.Status == "正常" && item.Type == "free" {
			if firstFree == 0 {
				firstFree = item.ID
			}
			if nextFree == 0 && item.ID > after {
				nextFree = item.ID
			}
		}
	}
	for _, item := range expiring {
		_, _, _ = s.refreshTokenForEmail(ctx, *item.Email, "", false, 24*time.Hour)
	}
	sort.Slice(keepalive, func(i, j int) bool {
		return refreshKeepaliveAnchor(keepalive[i]).Before(refreshKeepaliveAnchor(keepalive[j]))
	})
	count := 0
	for _, item := range keepalive {
		if count == 3 {
			break
		}
		_, _, _ = s.refreshTokenForEmail(ctx, *item.Email, item.AccessToken, true, 0)
		count++
	}
	if nextFree == 0 {
		nextFree = firstFree
	}
	if nextFree != 0 {
		s.planSyncAfter.Store(nextFree)
		item, err := s.repo.AccountByID(ctx, nextFree)
		if err != nil || item.Status != "正常" || item.Type != "free" {
			return nil
		}
		plan, acctID, err := s.newBackendAPI(item, item.AccessToken).AccountPlan(ctx)
		if err == nil && plan != "" && (plan != item.Type || (acctID != "" && item.AccountID == "")) {
			_, _ = s.repo.RecordAccountHealthCheck(ctx, item.ID, plan, acctID, 0, "", nil)
		}
	}
	return nil
}

// 每张图片不重复分配同一账号，所有换号共用配置中的重试次数。
func (s *AIService) generateDynamicWithRetry(ctx context.Context, request ImageRequest, callLog *CallLog, index, retries int) (ImageResult, error) {
	ctx = chatgpt.WithDynamicImageScheduling(ctx)
	var excluded []int64
	var retryAfter int
	var lastFailure error
	for {
		if err := ctx.Err(); err != nil {
			return ImageResult{}, err
		}
		result, id, switched, retry, err := s.generateDynamicImage(ctx, request, callLog, index, excluded)
		if err == nil {
			return result, nil
		}
		var imageErr *ImageError
		if errors.As(err, &imageErr) && imageErr.Status == http.StatusTooManyRequests {
			// 仅因本次重试排除了所有账号时，应保留最后一次真实的上游故障。
			if id == 0 && imageErr.Code == "insufficient_quota" && lastFailure != nil {
				return ImageResult{}, lastFailure
			}
			if imageErr.RetryAfter > 0 && (retryAfter == 0 || imageErr.RetryAfter < retryAfter) {
				retryAfter = imageErr.RetryAfter
			} else if imageErr.RetryAfter == 0 {
				imageErr.RetryAfter = retryAfter
			}
		}
		if !retry || id == 0 || ctx.Err() != nil || len(excluded) >= retries {
			return ImageResult{}, err
		}
		lastFailure = nil
		if imageErr != nil && imageErr.Status >= http.StatusInternalServerError && !switched {
			lastFailure = err
		}
		excluded = append(excluded, id)
		callLog.Add("更换账号重试", map[string]any{"position": index, "attempt": len(excluded), "error": err.Error()})
	}
}

// 取到账号后，无论上游调用、保存还是并行请求取消，都只结算一次。
func (s *AIService) generateDynamicImage(ctx context.Context, request ImageRequest, callLog *CallLog, index int, excluded []int64) (ImageResult, int64, bool, bool, error) {
	routes := []string{"web", "codex"}
	var plans []string
	if callLog != nil {
		routes, plans = callLog.identity.Routes, callLog.identity.Plans
	}
	lease, err := s.accounts.AcquireImageLease(ctx, routes, plans, len(request.Images) > 0, excluded)
	if err != nil {
		imageErr := newImageError(err)
		if imageErr.Code == "no_authorized_image_account" {
			callLog.Add("无符合该密钥授权套餐/线路的可用账号", map[string]any{"position": index, "plans": plans, "routes": routes})
		}
		return ImageResult{}, 0, false, false, imageErr
	}
	outcome := repository.ImageOutcome{Kind: repository.ImageOutcomeFail}
	defer func() {
		if ctx.Err() != nil && outcome.Kind == repository.ImageOutcomeFail {
			outcome.Kind = repository.ImageOutcomeReleaseOnly
		}
		s.accounts.FinishImageLease(ctx, lease, outcome)
	}()
	account := repository.Account{ID: lease.AccountID, AccountID: lease.AccountIDHeader, Email: &lease.Email, AccessToken: lease.AccessToken, Proxy: lease.Proxy, IsCodex: lease.IsCodex}
	codex := account.IsCodex && (len(routes) == 0 || slices.Contains(routes, "codex"))
	cfg := s.config.Snapshot()
	data, cid, err := s.requestImage(ctx, request, callLog, index, account, codex, cfg)
	if err != nil && cid == "" && invalidTokenError(err) && ctx.Err() == nil {
		next, authFailed, refreshErr := s.accounts.RefreshTokenAfter401(ctx, lease)
		if refreshErr == nil && next != "" && next != account.AccessToken {
			updated, valid, checkErr := s.accounts.refreshedLeaseAccount(ctx, lease, plans)
			if !valid {
				outcome.Kind = repository.ImageOutcomeReleaseOnly
				if checkErr != nil {
					return ImageResult{}, account.ID, false, false, newImageError(checkErr)
				}
				return ImageResult{}, account.ID, true, true, newImageError(errors.New("账号套餐、线路或状态已变更，需重新分配"))
			}
			account = updated
			data, cid, err = s.requestImage(ctx, request, callLog, index, account, codex, cfg)
			authFailed = cid == "" && invalidTokenError(err)
		}
		if err != nil && cid == "" && invalidTokenError(err) {
			if authFailed {
				s.accounts.MarkInvalidIfTokenMatches(ctx, account.ID, account.AccessToken, err.Error())
			}
			imageErr := newImageError(err)
			imageErr.AccountEmail = lease.Email
			return ImageResult{}, account.ID, authFailed, true, imageErr
		}
	}
	if err != nil {
		decision := dynamicImageDecision(err, time.Now().UTC())
		if decision.Matched {
			if decision.OutcomeKind != 0 {
				outcome = repository.ImageOutcome{Kind: decision.OutcomeKind, CooldownUntil: decision.CooldownUntil, DefaultBackoffs: decision.DefaultBackoffs, Reason: decision.Reason}
			}
			imageErr := &ImageError{Err: err, Status: decision.HTTPStatus, Type: decision.ErrorType, Code: decision.ErrorCode, AccountEmail: lease.Email, ConversationID: cid, RetryAfter: decision.RetryAfterSecs}
			return ImageResult{}, account.ID, decision.OutcomeKind != 0, decision.Retryable, imageErr
		}
		imageErr := newImageError(err)
		imageErr.ConversationID, imageErr.AccountEmail = cid, lease.Email
		// 已经创建的会话或已开始的 Codex 流不能因取图失败而重复生成。
		var httpErr *chatgpt.UpstreamHTTPError
		var genErr *chatgpt.ImageGenerationError
		retryable := cid == "" && !errors.As(err, &genErr) && imageRetryable(imageErr) && (!codex || errors.As(err, &httpErr))
		return ImageResult{}, account.ID, false, retryable, imageErr
	}
	result, err := s.saveGeneratedImage(ctx, request, callLog, index, data)
	if err != nil {
		imageErr := newImageError(err)
		imageErr.ConversationID, imageErr.AccountEmail = cid, lease.Email
		return ImageResult{}, account.ID, false, false, imageErr
	}
	outcome.Kind = repository.ImageOutcomeSuccess
	return result, account.ID, false, false, nil
}

func dynamicImageDecision(err error, now time.Time) UpstreamLimitDecision {
	var gen *chatgpt.ImageGenerationError
	isGen := errors.As(err, &gen)
	policy := UpstreamLimitDecision{Matched: true, HTTPStatus: http.StatusBadRequest, ErrorType: "invalid_request_error", ErrorCode: "content_policy_violation"}
	if isGen && (gen.PolicyViolation || chatgpt.IsContentPolicyMessage(gen.Error())) {
		return policy
	}
	if decision := ClassifyUpstreamLimitError(err, now); decision.Matched || !isGen {
		return decision
	}
	text := ClassifyAssistantNoImageText(gen.Error(), now)
	switch text.Kind {
	case AssistantTextContentPolicy:
		return policy
	case AssistantTextTechnicalError:
		return UpstreamLimitDecision{Matched: true, HTTPStatus: http.StatusBadGateway, ErrorType: "server_error", ErrorCode: "upstream_error", Retryable: true}
	case AssistantTextImageQuota, AssistantTextImageRateLimit:
		decision := UpstreamLimitDecision{Matched: true, OutcomeKind: repository.ImageOutcomeImageCooldown, CooldownUntil: text.CooldownUntil, DefaultBackoffs: text.DefaultBackoffs, Reason: text.Reason, HTTPStatus: http.StatusTooManyRequests, Retryable: true, RetryAfterSecs: text.RetryAfterSecs}
		if text.Kind == AssistantTextImageQuota {
			decision.ErrorType, decision.ErrorCode = "insufficient_quota", "insufficient_quota"
		} else {
			decision.ErrorType, decision.ErrorCode = "rate_limit_error", "rate_limit_exceeded"
		}
		return decision
	}
	return UpstreamLimitDecision{}
}

func applyTokenClaimsWithDefaultPlan(item *Acc, fallback string) (err error) {
	var claims, auth, prof, ok = M(nil), M(nil), M(nil), false
	run(&err, func() {
		claims, err = parseJWTClaims(item.AccessToken)
		if err == nil {
			item.IsCodex = claims["client_id"] == codexClientID
		}
	}, func() {
		auth, ok = claims["https://api.openai.com/auth"].(M)
		if !ok {
			err = errors.New("access_token 缺少账号声明")
		}
	}, func() {
		plan := strings.ToLower(strings.TrimSpace(strFromMap(auth, "chatgpt_plan_type")))
		if plan == "" {
			plan = cmp.Or(strings.ToLower(strings.TrimSpace(fallback)), "free")
		}
		item.Type = plan
		item.AccountID = cmp.Or(strFromMap(auth, "chatgpt_account_id"), item.AccountID)
		if u, okU := auth["chatgpt_user_id"].(string); okU {
			item.UserID = &u
		}
		prof, _ = claims["https://api.openai.com/profile"].(M)
		if em := strings.TrimSpace(strFromMap(prof, "email")); em != "" {
			item.Email = &em
		}
		if item.Email == nil || strings.TrimSpace(*item.Email) == "" {
			err = errors.New("access_token 缺少邮箱声明")
		}
	})
	return err
}
