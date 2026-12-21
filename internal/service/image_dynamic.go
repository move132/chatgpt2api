package service

import (
	"context"
	"errors"
	"net/http"
	"slices"
	"time"

	"github.com/basketikun/chatgpt2api/internal/repository"
	chatgpt "github.com/basketikun/chatgpt2api/internal/upstream"
)

// 只有明确切换到动态模式才将旧版的“限流”状态转为可探活的账号。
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

// 每张图片不重复分配同一账号，所有换号共用配置中的重试次数。
func (s *AIService) generateDynamicWithRetry(ctx context.Context, request ImageRequest, log *CallLog, index, retries int) (ImageResult, error) {
	ctx = chatgpt.WithDynamicImageScheduling(ctx)
	var excluded []int64
	var retryAfter int
	var lastFailure error
	for {
		if err := ctx.Err(); err != nil {
			return ImageResult{}, err
		}
		result, id, switched, retry, err := s.generateDynamicImage(ctx, request, log, index, excluded)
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
		log.Add("更换账号重试", map[string]any{"position": index, "attempt": len(excluded), "error": err.Error()})
	}
}

// 取到账号后，无论上游调用、保存还是并行请求取消，都只结算一次。
func (s *AIService) generateDynamicImage(ctx context.Context, request ImageRequest, log *CallLog, index int, excluded []int64) (ImageResult, int64, bool, bool, error) {
	routes := []string{"web", "codex"}
	var plans []string
	if log != nil {
		routes, plans = log.identity.Routes, log.identity.Plans
	}
	lease, err := s.accounts.AcquireImageLease(ctx, routes, plans, len(request.Images) > 0, excluded)
	if err != nil {
		imageErr := newImageError(err)
		if imageErr.Code == "no_authorized_image_account" {
			log.Add("无符合该密钥授权套餐/线路的可用账号", map[string]any{"position": index, "plans": plans, "routes": routes})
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
	data, cid, err := s.requestImage(ctx, request, log, index, account, codex, cfg)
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
			data, cid, err = s.requestImage(ctx, request, log, index, account, codex, cfg)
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
	result, err := s.saveGeneratedImage(ctx, request, log, index, data)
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
