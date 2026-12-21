package service

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net/http"
	"slices"
	"sort"
	"time"

	"github.com/basketikun/chatgpt2api/internal/repository"
)

// 空配置及老配置保持静态额度模式。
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

var ErrDynamicSchedulingDisabled = errors.New("仅动态调度模式支持解除冷却")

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

// 动态模式只刷新临期账号、定期保活并低频同步套餐。
func (s *AccountService) refreshDynamicScheduled(ctx context.Context) error {
	items, err := s.repo.Accounts(ctx)
	if err != nil {
		return err
	}
	now := time.Now().UTC()
	expiring := []repository.Account{}
	keepalive := []repository.Account{}
	// 账号按 ID 升序返回。只保留下一位待检查账号与回到队首时所需的 ID。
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
	// 每轮最多同步 1 个标记为 free 的正常号，自动修正升级 Plus 后旧 JWT 遗留的套餐标签（非致命）。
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
