package service

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/basketikun/chatgpt2api/internal/repository"
	chatgpt "github.com/basketikun/chatgpt2api/internal/upstream"
)

const codexClientID = "app_EMoamEEZ73f0CkXaXp7hrann"

type AccountService struct {
	repo           *repository.Repository
	proxy          *ProxyService
	backendBaseURL string
	oauthBaseURL   string
	schedulingMu   sync.RWMutex // 切换动态模式时，等静态额度的数据库写入完成后再迁移
	planSyncAfter  atomic.Int64
	locksMu        sync.Mutex
	locks          map[string]*sync.Mutex
}

func NewAccountService(repo *repository.Repository, proxy *ProxyService) *AccountService {
	return &AccountService{repo: repo, proxy: proxy, locks: map[string]*sync.Mutex{}}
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

func (s *AccountService) List(ctx context.Context, page int, pageSize int, query string, accountType string, status string) ([]repository.Account, int64, []string, error) {
	if s.DynamicScheduling() {
		return s.repo.AccountPageWithLimit(ctx, page, pageSize, query, accountType, status, s.DailyLimit(), time.Now().UTC())
	}
	return s.repo.AccountPage(ctx, page, pageSize, query, accountType, status)
}

var ErrInvalidAccountStatus = errors.New("账号状态无效")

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

func (s *AccountService) Add(ctx context.Context, items []repository.Account) (int, int, int, []map[string]string, error) {
	now := time.Now().UTC().Format(time.RFC3339)
	deduped := make(map[string]repository.Account, len(items))
	for _, item := range items {
		if err := applyTokenClaims(&item); err != nil {
			return 0, 0, 0, nil, err
		}
		current, err := s.repo.AccountByEmail(ctx, *item.Email)
		if err == nil {
			item = mergeImportedAccount(current, item)
		} else if !errors.Is(err, repository.ErrNotFound) {
			return 0, 0, 0, nil, err
		}
		if item.CreatedAt == "" {
			item.CreatedAt = now
		}
		if item.Status == "" {
			item.Status = "正常"
		}
		if err := validateAccountStatus(item.Status, s.DynamicScheduling()); err != nil {
			return 0, 0, 0, nil, err
		}
		if item.Type == "" {
			item.Type = "free"
		}
		deduped[*item.Email] = item
	}
	items = items[:0]
	for _, item := range deduped {
		items = append(items, item)
	}
	s.schedulingMu.RLock()
	save := s.repo.SaveAccounts
	if s.DynamicScheduling() {
		save = s.repo.SaveDynamicAccounts
	}
	added, skipped, err := save(ctx, items)
	s.schedulingMu.RUnlock()
	if err != nil {
		return 0, 0, 0, nil, err
	}
	refreshed, refreshErrors := s.Refresh(ctx, itemTokens(items))
	return added, skipped, refreshed, refreshErrors, nil
}

func (s *AccountService) Delete(ctx context.Context, tokens []string) (int64, error) {
	emails := make([]string, 0, len(tokens))
	for _, token := range tokens {
		emails = append(emails, tokenEmail(token))
	}
	return s.repo.DeleteAccounts(ctx, emails)
}

func (s *AccountService) Update(ctx context.Context, token string, values map[string]any) (repository.Account, error) {
	s.schedulingMu.RLock()
	defer s.schedulingMu.RUnlock()
	if status, ok := values["status"]; ok {
		if err := validateAccountStatus(status, s.DynamicScheduling()); err != nil {
			return repository.Account{}, err
		}
	}
	if quota, ok := values["quota"].(int); ok {
		if quota < 0 {
			return repository.Account{}, errors.New("额度不能为负数")
		}
		values["remaining"] = quota
	}
	return s.repo.UpdateAccount(ctx, tokenEmail(token), values)
}

func (s *AccountService) Summary(ctx context.Context) (map[string]int64, error) {
	if s.DynamicScheduling() {
		return s.repo.AccountSummaryWithLimit(ctx, s.DailyLimit(), time.Now().UTC())
	}
	return s.repo.AccountSummary(ctx)
}

func (s *AccountService) Account(ctx context.Context, token string) (repository.Account, error) {
	return s.repo.AccountByEmail(ctx, tokenEmail(token))
}

func (s *AccountService) MarkTextUsed(ctx context.Context, token string) error {
	err := s.repo.TouchAccount(ctx, tokenEmail(token), time.Now().UTC().Format(time.RFC3339))
	if errors.Is(err, repository.ErrNotFound) {
		return nil
	}
	return err
}

func (s *AccountService) TextTokenForModel(ctx context.Context, excluded map[string]bool, accountTypes map[string]bool, model string) (string, error) {
	var types []string
	if accountTypes != nil {
		types = make([]string, 0, len(accountTypes))
		for accountType, allowed := range accountTypes {
			if allowed {
				types = append(types, accountType)
			}
		}
		if len(types) == 0 {
			return "", fmt.Errorf("model %q is not available to any active account", model)
		}
	}
	emails := make([]string, 0, len(excluded))
	for token := range excluded {
		emails = append(emails, tokenEmail(token))
	}
	item, err := s.repo.NextTextAccount(ctx, types, emails)
	if errors.Is(err, repository.ErrNotFound) {
		return "", fmt.Errorf("model %q is not available to any active account", model)
	}
	if err != nil {
		return "", err
	}
	return s.refreshToken(ctx, item, false)
}

func (s *AccountService) RefreshToken(ctx context.Context, token string, force bool) (string, error) {
	email := tokenEmail(token)
	if email == "" {
		return "", repository.ErrNotFound
	}
	failedToken := ""
	if force {
		failedToken = token
	}
	next, _, err := s.refreshTokenForEmail(ctx, email, failedToken, force, 24*time.Hour)
	if next != "" {
		return next, nil
	}
	return token, err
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

func (s *AccountService) RefreshQuota(ctx context.Context, token string) (repository.Account, error) {
	return s.remoteInfo(ctx, token)
}

func (s *AccountService) RecordTextError(ctx context.Context, token string, err error) {
	s.recordRefreshError(ctx, token, err.Error())
}

func (s *AccountService) ImageToken(ctx context.Context, routes []string, plans []string) (string, error) {
	attempted := map[string]bool{}
	for attempts := 0; attempts < 20; {
		concurrency := max(1, s.proxy.config.Snapshot().Image.AccountConcurrency)
		selected, acquired, err := s.repo.AcquireImageAccount(ctx, routes, plans, concurrency, attempted)
		if err != nil {
			return "", err
		}
		if !acquired {
			available, err := s.repo.ImageAccountAvailable(ctx, routes, plans, attempted)
			if err != nil {
				return "", err
			}
			if !available {
				if err := s.checkImageAuthorization(ctx, repository.ImageSelectFilter{Routes: routes, Plans: plans}); err != nil {
					return "", err
				}
				return "", fmt.Errorf("当前没有可用图片额度（已尝试 %d 个账号）", len(attempted))
			}
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(time.Second):
				continue
			}
		}
		attempts++
		attempted[*selected.Email] = true
		account, err := s.refreshAccountInfo(ctx, selected.AccessToken, false)
		if err == nil && account.Status == "正常" && account.Quota > 0 && (account.IsCodex || slices.Contains(routes, "web")) && (len(plans) == 0 || slices.Contains(plans, account.Type)) {
			return account.AccessToken, nil
		}
		// 取消请求时仍须归还已领取的名额，否则账号会一直满载。
		if err := s.repo.ReleaseImageAccountByID(context.WithoutCancel(ctx), selected.ID); err != nil {
			return "", err
		}
		if err := ctx.Err(); err != nil {
			return "", err
		}
	}
	return "", fmt.Errorf("当前没有可用图片额度（已尝试 %d 个账号）", len(attempted))
}

func (s *AccountService) ReleaseImageToken(ctx context.Context, token string, success bool) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	s.schedulingMu.RLock()
	defer s.schedulingMu.RUnlock()
	if err := s.repo.ReleaseImageAccount(ctx, tokenEmail(token), success, time.Now().UTC().Format(time.RFC3339), !s.DynamicScheduling()); err != nil {
		log.Printf("归还图片并发名额失败: %v", err)
	}
}

func (s *AccountService) Refresh(ctx context.Context, tokens []string) (int, []map[string]string) {
	refreshed, failures := 0, []map[string]string{}
	var mu sync.Mutex
	var wait sync.WaitGroup
	slots := make(chan struct{}, 8)
	for _, token := range tokens {
		slots <- struct{}{}
		wait.Add(1)
		go func(token string) {
			defer wait.Done()
			defer func() { <-slots }()
			item, err := s.remoteInfo(ctx, token)
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				failures = append(failures, map[string]string{"token": tokenID(token), "error": err.Error()})
			} else if item.AccessToken != "" {
				refreshed++
			}
		}(token)
	}
	wait.Wait()
	return refreshed, failures
}

func (s *AccountService) RefreshAll(ctx context.Context) (int, []map[string]string, error) {
	items, err := s.repo.Accounts(ctx)
	if err != nil {
		return 0, nil, err
	}
	refreshed, failures := s.Refresh(ctx, itemTokens(items))
	return refreshed, failures, nil
}

func (s *AccountService) RefreshScheduled(ctx context.Context) error {
	if s.DynamicScheduling() {
		return s.refreshDynamicScheduled(ctx)
	}
	items, err := s.repo.Accounts(ctx)
	if err != nil {
		return err
	}
	now := time.Now().UTC()
	checks, keepalive, expiring := []string{}, []repository.Account{}, map[string]bool{}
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
	sort.Slice(keepalive, func(i int, j int) bool {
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
		s.refreshToken(ctx, item, true)
		count++
	}
	return nil
}

func (s *AccountService) refreshToken(ctx context.Context, item repository.Account, force bool) (string, error) {
	return s.RefreshToken(ctx, item.AccessToken, force)
}

func (s *AccountService) remoteInfo(ctx context.Context, token string) (repository.Account, error) {
	return s.refreshAccountInfo(ctx, token, s.DynamicScheduling())
}

func (s *AccountService) refreshAccountInfo(ctx context.Context, token string, dynamic bool) (repository.Account, error) {
	var remaining int
	var resetAfter string
	var client *chatgpt.OpenAIBackendAPI
	item, err := s.withAccountBackend(ctx, token, func(active *chatgpt.OpenAIBackendAPI) error {
		client = active
		var err error
		remaining, resetAfter, err = client.QuotaInfo(ctx)
		return err
	})
	if err != nil {
		return repository.Account{}, err
	}
	if dynamic {
		planType, accountID, planErr := client.AccountPlan(ctx)
		if planErr != nil {
			planErr = fmt.Errorf("套餐查询失败，%w", planErr)
		}
		updated, saveErr := s.repo.RecordAccountHealthCheck(ctx, item.ID, planType, accountID, remaining, resetAfter, planErr)
		return updated, errors.Join(planErr, saveErr)
	}
	// 只在落库时加锁。等待上游响应期间可能已经切换到动态模式。
	s.schedulingMu.RLock()
	defer s.schedulingMu.RUnlock()
	if s.DynamicScheduling() {
		return s.repo.RecordAccountHealthCheck(ctx, item.ID, "", "", remaining, resetAfter, nil)
	}
	return s.repo.RecordStaticQuota(ctx, item.ID, remaining, resetAfter)
}

func itemTokens(items []repository.Account) []string {
	result := make([]string, 0, len(items))
	for _, item := range items {
		result = append(result, item.AccessToken)
	}
	return result
}
func tokenClaims(token string) map[string]any {
	parts := strings.Split(token, ".")
	if len(parts) != 3 {
		return map[string]any{}
	}
	data, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return map[string]any{}
	}
	result := map[string]any{}
	json.Unmarshal(data, &result)
	return result
}
func tokenEmail(token string) string {
	profile, _ := tokenClaims(token)["https://api.openai.com/profile"].(map[string]any)
	email, _ := profile["email"].(string)
	return email
}
func tokenID(token string) string {
	if len(token) < 12 {
		return "token"
	}
	return token[:6] + "..." + token[len(token)-4:]
}
func stringPointer(value string) *string { return &value }

func (s *AccountService) recordRefreshError(ctx context.Context, token string, message string) {
	s.repo.UpdateAccount(ctx, tokenEmail(token), map[string]any{"last_error": message})
}

func (s *AccountService) RemoveInvalid(ctx context.Context, token string) {
	email := tokenEmail(token)
	if email == "" {
		return
	}
	item, err := s.repo.AccountByEmail(ctx, email)
	if err != nil {
		return
	}
	s.MarkInvalidIfTokenMatches(ctx, item.ID, token, "")
}

// MarkInvalidIfTokenMatches 仅当数据库中该账号仍持有失效的 failedToken 时才执行删除/标异常，
// 防止并发旧 401 响应破坏刚刚刷新或重新导入的新凭据。
func (s *AccountService) MarkInvalidIfTokenMatches(ctx context.Context, id int64, failedToken string, reason string) {
	if s.proxy.config.Snapshot().Account.AutoRemoveInvalid {
		_ = s.repo.DeleteAccountIfTokenMatches(ctx, id, failedToken)
		return
	}
	_, _ = s.repo.MarkAccountAbnormalIfTokenMatches(ctx, id, failedToken, reason)
}

func invalidTokenError(err error) bool {
	if err == nil {
		return false
	}
	var upstreamError *chatgpt.UpstreamHTTPError
	return errors.Is(err, chatgpt.ErrTokenInvalidated) || errors.As(err, &upstreamError) && upstreamError.StatusCode == http.StatusUnauthorized
}

func tokenExpiresWithin(token string, window time.Duration) bool {
	expiry, _ := tokenClaims(token)["exp"].(float64)
	return expiry > 0 && time.Until(time.Unix(int64(expiry), 0)) <= window
}

func refreshKeepaliveAnchor(item repository.Account) time.Time {
	if item.LastRefreshAt != nil {
		if parsed, err := accountTime(*item.LastRefreshAt); err == nil {
			return parsed
		}
	}
	issued, _ := tokenClaims(item.AccessToken)["iat"].(float64)
	if issued > 0 {
		return time.Unix(int64(issued), 0)
	}
	if parsed, err := accountTime(item.CreatedAt); err == nil {
		return parsed
	}
	return time.Time{}
}

func accountTime(value string) (time.Time, error) {
	if parsed, err := time.Parse(time.RFC3339, value); err == nil {
		return parsed, nil
	}
	return time.Parse("2006-01-02 15:04:05", value)
}

func refreshKeepaliveDue(item repository.Account, now time.Time) bool {
	anchor := refreshKeepaliveAnchor(item)
	return anchor.IsZero() || !anchor.Add(3*24*time.Hour).After(now)
}

func mergeImportedAccount(current repository.Account, incoming repository.Account) repository.Account {
	if incoming.RefreshToken == "" {
		incoming.RefreshToken = current.RefreshToken
	}
	if incoming.IDToken == "" {
		incoming.IDToken = current.IDToken
	}
	if incoming.Email == nil {
		incoming.Email = current.Email
	}
	if incoming.UserID == nil {
		incoming.UserID = current.UserID
	}
	if incoming.AccountID == "" {
		incoming.AccountID = current.AccountID
	}
	if incoming.Type == "" {
		incoming.Type = current.Type
	}
	if incoming.Status == "" {
		incoming.Status = current.Status
	}
	if incoming.Quota == 0 {
		incoming.Quota = current.Quota
	}
	if incoming.Proxy == "" {
		incoming.Proxy = current.Proxy
	}
	if incoming.Remaining == 0 {
		incoming.Remaining = current.Remaining
	}
	if incoming.ResetAfter == nil {
		incoming.ResetAfter = current.ResetAfter
	}
	if incoming.Success == 0 {
		incoming.Success = current.Success
	}
	if incoming.Fail == 0 {
		incoming.Fail = current.Fail
	}
	if incoming.LastUsedAt == nil {
		incoming.LastUsedAt = current.LastUsedAt
	}
	if incoming.LastRefreshAt == nil {
		incoming.LastRefreshAt = current.LastRefreshAt
	}
	if incoming.LastError == nil {
		incoming.LastError = current.LastError
	}
	if incoming.ImageInflight == 0 {
		incoming.ImageInflight = current.ImageInflight
	}
	if incoming.CreatedAt == "" {
		incoming.CreatedAt = current.CreatedAt
	}
	incoming.ID = current.ID
	return incoming
}

func applyTokenClaims(item *repository.Account) error {
	return applyTokenClaimsWithDefaultPlan(item, "free")
}

func applyTokenClaimsWithDefaultPlan(item *repository.Account, fallback string) error {
	parts := strings.Split(item.AccessToken, ".")
	if len(parts) != 3 {
		return errors.New("access_token 声明格式不正确")
	}
	payload, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return err
	}
	var claims map[string]any
	if json.Unmarshal(payload, &claims) != nil {
		return errors.New("access_token 声明解析失败")
	}
	item.IsCodex = claims["client_id"] == codexClientID
	auth, ok := claims["https://api.openai.com/auth"].(map[string]any)
	if !ok {
		return errors.New("access_token 缺少账号声明")
	}
	plan, _ := auth["chatgpt_plan_type"].(string)
	plan = strings.ToLower(strings.TrimSpace(plan))
	if plan == "" {
		plan = defaultString(fallback, "free")
	}
	item.Type = plan
	if auth != nil {
		if value, ok := auth["chatgpt_user_id"].(string); ok {
			item.UserID = &value
		}
		if value, ok := auth["chatgpt_account_id"].(string); ok {
			item.AccountID = value
		}
	}
	if profile, ok := claims["https://api.openai.com/profile"].(map[string]any); ok {
		if value, ok := profile["email"].(string); ok {
			item.Email = &value
		}
	}
	if item.Email == nil || strings.TrimSpace(*item.Email) == "" {
		return errors.New("access_token 缺少邮箱声明")
	}
	return nil
}
