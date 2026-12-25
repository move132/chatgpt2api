package repository

import (
	"context"
	"slices"
	"strings"
	"time"

	"gorm.io/gorm"
)

// ShanghaiZone 固定东八区，避免 scratch 容器缺少 tzdata 文件导致 LoadLocation 失败。
var ShanghaiZone = time.FixedZone("Asia/Shanghai", 8*3600)

func ShanghaiDay(t time.Time) string {
	return t.In(ShanghaiZone).Format("2006-01-02")
}

func NextShanghaiMidnightUnix(t time.Time) int64 {
	local := t.In(ShanghaiZone)
	next := time.Date(local.Year(), local.Month(), local.Day()+1, 0, 0, 0, 0, ShanghaiZone)
	return next.Unix()
}

type ImageSelectFilter struct {
	Routes      []string
	Plans       []string
	NeedUpload  bool
	DailyLimit  int
	NowUnix     int64
	Today       string
	ExcludedIDs []int64
}

func (f ImageSelectFilter) normalized() ImageSelectFilter {
	if f.NowUnix == 0 {
		now := time.Now().UTC()
		f.NowUnix = now.Unix()
		if f.Today == "" {
			f.Today = ShanghaiDay(now)
		}
	} else if f.Today == "" {
		f.Today = ShanghaiDay(time.Unix(f.NowUnix, 0).UTC())
	}
	return f
}

func (f ImageSelectFilter) webRoute() bool {
	return len(f.Routes) == 0 || slices.Contains(f.Routes, "web")
}

func (f ImageSelectFilter) codexRoute() bool {
	return len(f.Routes) == 0 || slices.Contains(f.Routes, "codex")
}

// HasRestriction 判断筛选条件是否对套餐或线路施加了限制（非无限制全池访问）。
func (f ImageSelectFilter) HasRestriction() bool {
	return len(f.Plans) > 0 || !f.webRoute()
}

func (f ImageSelectFilter) accountUsesUpload(isCodex bool) bool {
	return f.NeedUpload && !(isCodex && f.codexRoute())
}

// ImageLease 表示一次原子抢占得到的生图租约及抢占瞬间的冷却快照。
type ImageLease struct {
	AccountID          int64
	Email              string
	AccessToken        string
	AccountIDHeader    string
	Proxy              string
	Type               string
	IsCodex            bool
	UsesUpload         bool
	ImageProbing       bool
	UploadProbing      bool
	SnapImageCooldown  int64
	SnapUploadCooldown int64
	AcquiredAt         int64
}

type ImageOutcomeKind int

const (
	ImageOutcomeReleaseOnly ImageOutcomeKind = iota
	ImageOutcomeSuccess
	ImageOutcomeFail
	ImageOutcomeImageCooldown
	ImageOutcomeUploadCooldown
)

type ImageOutcome struct {
	Kind            ImageOutcomeKind
	CooldownUntil   int64           // UTC unix seconds; 0 表示按 DefaultBackoffs 与 streak 计算
	DefaultBackoffs []time.Duration // CooldownUntil==0 时使用的阶梯退避
	Reason          string
	Now             time.Time
}

// eligibleImageAccounts 是 AcquireDynamicImageAccount / DynamicImageAccountAvailable / ImageCapacity 唯一共享的资格条件构造器。
func eligibleImageAccounts(db *gorm.DB, filter ImageSelectFilter) *gorm.DB {
	filter = filter.normalized()
	q := db.Where("status = ? AND email IS NOT NULL AND email <> '' AND image_cooldown_until <= ?", "正常", filter.NowUnix)
	if !filter.webRoute() {
		q = q.Where("is_codex = ?", true)
	}
	if len(filter.Plans) > 0 {
		q = q.Where("type IN ?", filter.Plans)
	}
	if len(filter.ExcludedIDs) > 0 {
		q = q.Where("id NOT IN ?", filter.ExcludedIDs)
	}
	if filter.NeedUpload {
		if filter.codexRoute() {
			q = q.Where("(is_codex = ? OR upload_cooldown_until <= ?)", true, filter.NowUnix)
		} else {
			q = q.Where("upload_cooldown_until <= ?", filter.NowUnix)
		}
	}
	if filter.DailyLimit > 0 {
		q = q.Where("(COALESCE(daily_image_date, '') <> ? OR daily_image_count < ?)", filter.Today, filter.DailyLimit)
	}
	return q
}

// 候选查询和实际领取使用同一组并发、探活和当日余量条件。
func claimableImageAccounts(tx *gorm.DB, filter ImageSelectFilter, concurrency int) *gorm.DB {
	db := eligibleImageAccounts(tx.Model(&Account{}), filter).
		Where("image_inflight < ? AND (image_cooldown_until = 0 OR image_inflight = 0)", concurrency)
	if filter.NeedUpload {
		if filter.codexRoute() {
			db = db.Where("(is_codex = ? OR upload_cooldown_until = 0 OR upload_inflight = 0)", true)
		} else {
			db = db.Where("(upload_cooldown_until = 0 OR upload_inflight = 0)")
		}
	}
	if filter.DailyLimit > 0 {
		// 当天尚无完成记录时，同样要将已领取的并发名额计入上限。
		db = db.Where("image_inflight + CASE WHEN daily_image_date = ? THEN daily_image_count ELSE 0 END < ?", filter.Today, filter.DailyLimit)
	}
	return db
}

// AcquireDynamicImageAccount 在事务外查询候选，事务内先抢占名额再读取同一行。
// 先写后读避免 SQLite 读锁升级，也保证并发导入不会在领取与读取之间更换账号信息。
func (r *Repository) AcquireDynamicImageAccount(ctx context.Context, filter ImageSelectFilter, concurrency int) (ImageLease, bool, error) {
	filter = filter.normalized()
	concurrency = max(1, concurrency)
	db := r.db.WithContext(ctx)
	var candidates []struct {
		ID                  int64
		IsCodex             bool
		ImageCooldownUntil  int64
		UploadCooldownUntil int64
	}
	if err := claimableImageAccounts(db, filter, concurrency).
		Select("id", "is_codex", "image_cooldown_until", "upload_cooldown_until").
		Order("image_inflight ASC, COALESCE(last_used_at, '') ASC, id ASC").
		Limit(100).
		Find(&candidates).Error; err != nil {
		return ImageLease{}, false, err
	}

	nowStr := time.Unix(filter.NowUnix, 0).UTC().Format(time.RFC3339)
	for _, c := range candidates {
		usesUpload := filter.accountUsesUpload(c.IsCodex)
		imgProbing := c.ImageCooldownUntil > 0
		upProbing := usesUpload && c.UploadCooldownUntil > 0

		updates := map[string]any{
			"image_inflight": gorm.Expr("image_inflight + 1"),
			"last_used_at":   nowStr,
		}
		if usesUpload {
			updates["upload_inflight"] = gorm.Expr("upload_inflight + 1")
		}

		var item Account
		err := db.Transaction(func(tx *gorm.DB) error {
			result := claimableImageAccounts(tx, filter, concurrency).
				Where("id = ? AND is_codex = ? AND image_cooldown_until = ? AND upload_cooldown_until = ?", c.ID, c.IsCodex, c.ImageCooldownUntil, c.UploadCooldownUntil).
				Updates(updates)
			if result.Error != nil || result.RowsAffected == 0 {
				return result.Error
			}
			return tx.Select("id", "email", "access_token", "account_id", "proxy", "type", "is_codex").
				First(&item, c.ID).Error
		})
		if err != nil {
			return ImageLease{}, false, err
		}
		if item.ID == 0 || item.Email == nil {
			continue
		}
		return ImageLease{
			AccountID:          item.ID,
			Email:              *item.Email,
			AccessToken:        item.AccessToken,
			AccountIDHeader:    item.AccountID,
			Proxy:              item.Proxy,
			Type:               item.Type,
			IsCodex:            item.IsCodex,
			UsesUpload:         usesUpload,
			ImageProbing:       imgProbing,
			UploadProbing:      upProbing,
			SnapImageCooldown:  c.ImageCooldownUntil,
			SnapUploadCooldown: c.UploadCooldownUntil,
			AcquiredAt:         filter.NowUnix,
		}, true, nil
	}
	return ImageLease{}, false, nil
}

// DynamicImageAccountAvailable 判断是否还有未排除且满足冷却/线路/套餐/日上限资格的账号（含当前满并发但可等待的账号）。
func (r *Repository) DynamicImageAccountAvailable(ctx context.Context, filter ImageSelectFilter) (bool, error) {
	db := eligibleImageAccounts(r.db.WithContext(ctx).Model(&Account{}), filter)
	result := db.Select("id").Limit(1).Find(&Account{})
	return result.RowsAffected > 0, result.Error
}

// HasAuthorizedImageAccount 仅检查套餐和线路。静态限流、动态冷却和每日上限都属于额度不足。
func (r *Repository) HasAuthorizedImageAccount(ctx context.Context, filter ImageSelectFilter) (bool, error) {
	q := r.db.WithContext(ctx).Model(&Account{}).Where("status IN ? AND email IS NOT NULL AND email <> ''", []string{"正常", "限流"})
	if !filter.webRoute() {
		q = q.Where("is_codex = ?", true)
	}
	if len(filter.Plans) > 0 {
		q = q.Where("type IN ?", filter.Plans)
	}
	var count int64
	if err := q.Count(&count).Error; err != nil {
		return false, err
	}
	return count > 0, nil
}

// ImageCapacity 计算当前可立即承接生图的总并发容量（健康账号按 per 计算，过期探活账号按 1 计算）。
// 数据库异常时显式返回 error，绝不伪装成 0 容量。
func (r *Repository) ImageCapacity(ctx context.Context, filter ImageSelectFilter, per int) (int, error) {
	filter = filter.normalized()
	per = max(1, per)
	var rows []struct {
		IsCodex             bool
		ImageInflight       int
		UploadInflight      int
		ImageCooldownUntil  int64
		UploadCooldownUntil int64
		DailyImageDate      string
		DailyImageCount     int
	}
	if err := eligibleImageAccounts(r.db.WithContext(ctx).Model(&Account{}), filter).
		Select("is_codex", "image_inflight", "upload_inflight", "image_cooldown_until", "upload_cooldown_until", "daily_image_date", "daily_image_count").
		Find(&rows).Error; err != nil {
		return 0, err
	}
	total := 0
	for _, row := range rows {
		capPerAccount := per - row.ImageInflight
		if row.ImageCooldownUntil > 0 {
			capPerAccount = min(capPerAccount, 1-row.ImageInflight)
		}
		if filter.accountUsesUpload(row.IsCodex) && row.UploadCooldownUntil > 0 {
			capPerAccount = min(capPerAccount, 1-row.UploadInflight)
		}
		if filter.DailyLimit > 0 {
			used := 0
			if row.DailyImageDate == filter.Today {
				used = row.DailyImageCount
			}
			capPerAccount = min(capPerAccount, filter.DailyLimit-used-row.ImageInflight)
		}
		if capPerAccount > 0 {
			total += capPerAccount
		}
	}
	return total, nil
}

// EarliestImageRecovery 计算所有匹配线路与套餐的正常账号中，最早可恢复生图的剩余秒数：
// 单账号恢复时刻 = MAX(生图冷却截止, 适用上传冷却截止, 适用每日上限重置时刻)；
// 全池恢复时刻   = MIN(各账号恢复时刻)。
func (r *Repository) EarliestImageRecovery(ctx context.Context, filter ImageSelectFilter) (int64, error) {
	filter = filter.normalized()
	q := r.db.WithContext(ctx).Model(&Account{}).Where("status = ? AND email IS NOT NULL AND email <> ''", "正常")
	if !filter.webRoute() {
		q = q.Where("is_codex = ?", true)
	}
	if len(filter.Plans) > 0 {
		q = q.Where("type IN ?", filter.Plans)
	}
	var rows []struct {
		IsCodex             bool
		ImageCooldownUntil  int64
		UploadCooldownUntil int64
		DailyImageDate      string
		DailyImageCount     int
	}
	if err := q.Select("is_codex", "image_cooldown_until", "upload_cooldown_until", "daily_image_date", "daily_image_count").Find(&rows).Error; err != nil {
		return 0, err
	}
	var earliest int64
	midnight := NextShanghaiMidnightUnix(time.Unix(filter.NowUnix, 0).UTC())
	for _, row := range rows {
		readyAt := filter.NowUnix
		if row.ImageCooldownUntil > readyAt {
			readyAt = row.ImageCooldownUntil
		}
		if filter.accountUsesUpload(row.IsCodex) && row.UploadCooldownUntil > readyAt {
			readyAt = row.UploadCooldownUntil
		}
		if filter.DailyLimit > 0 && row.DailyImageDate == filter.Today && row.DailyImageCount >= filter.DailyLimit {
			if midnight > readyAt {
				readyAt = midnight
			}
		}
		if readyAt > filter.NowUnix {
			if earliest == 0 || readyAt < earliest {
				earliest = readyAt
			}
		}
	}
	if earliest <= filter.NowUnix {
		return 0, nil
	}
	return max(int64(1), earliest-filter.NowUnix), nil
}

// FinishImageLease 原子释放租约并按抢占快照结算结果（先写后读避免 SQLite DEFERRED 锁升级）：
// - 普通在途成功绝不清除并发兄弟刚写入的新冷却；
// - 仅当本次是对应维度的探活请求且 DB 冷却时间戳仍等于抢占快照时，才清零该维度冷却与连败。
func (r *Repository) FinishImageLease(ctx context.Context, lease ImageLease, outcome ImageOutcome) (Account, error) {
	if outcome.Now.IsZero() {
		outcome.Now = time.Now().UTC()
	}
	nowUnix := outcome.Now.Unix()
	nowStr := outcome.Now.UTC().Format(time.RFC3339)

	var a Account
	err := r.db.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
		dec := map[string]any{
			"image_inflight": gorm.Expr("CASE WHEN image_inflight > 0 THEN image_inflight - 1 ELSE 0 END"),
		}
		if lease.UsesUpload {
			dec["upload_inflight"] = gorm.Expr("CASE WHEN upload_inflight > 0 THEN upload_inflight - 1 ELSE 0 END")
		}
		res := tx.Model(&Account{}).Where("id = ? AND image_inflight > 0", lease.AccountID).Updates(dec)
		if res.Error != nil {
			return res.Error
		}
		if err := tx.Where("id = ?", lease.AccountID).First(&a).Error; err != nil {
			return err
		}
		if res.RowsAffected == 0 {
			return nil
		}

		switch outcome.Kind {
		case ImageOutcomeReleaseOnly:
			return nil

		case ImageOutcomeSuccess:
			a.Success++
			a.LastUsedAt = &nowStr
			today := ShanghaiDay(outcome.Now)
			if a.DailyImageDate == today {
				a.DailyImageCount++
			} else {
				a.DailyImageDate = today
				a.DailyImageCount = 1
			}
			// 仅当本次是探活且冷却快照未被覆盖时清零冷却；在途并发成功绝不冲掉兄弟刚写入的新冷却。
			if lease.ImageProbing && a.ImageCooldownUntil == lease.SnapImageCooldown {
				a.ImageCooldownUntil = 0
				a.ImageCooldownStreak = 0
			} else if a.ImageCooldownUntil == 0 {
				a.ImageCooldownStreak = 0
			}
			if lease.UsesUpload {
				if lease.UploadProbing && a.UploadCooldownUntil == lease.SnapUploadCooldown {
					a.UploadCooldownUntil = 0
					a.UploadCooldownStreak = 0
				} else if a.UploadCooldownUntil == 0 {
					a.UploadCooldownStreak = 0
				}
			}
			if a.ImageCooldownUntil == 0 && a.UploadCooldownUntil == 0 {
				a.CooldownReason = nil
			}

		case ImageOutcomeImageCooldown:
			a.Fail++
			a.LastUsedAt = &nowStr
			// 按冷却窗口去重连败次数，避免同一批在途并发请求同时撞 429 瞬间把退避顶满。
			if a.ImageCooldownUntil == 0 || a.ImageCooldownUntil <= lease.AcquiredAt {
				a.ImageCooldownStreak++
			}
			until := outcome.CooldownUntil
			if until <= nowUnix {
				until = nowUnix + int64(pickBackoff(outcome.DefaultBackoffs, a.ImageCooldownStreak, 5*time.Minute).Seconds())
			}
			if until > a.ImageCooldownUntil {
				a.ImageCooldownUntil = until
			}
			if reason := truncateReason(outcome.Reason); reason != "" {
				a.CooldownReason = &reason
			}

		case ImageOutcomeUploadCooldown:
			a.Fail++
			a.LastUsedAt = &nowStr
			if a.UploadCooldownUntil == 0 || a.UploadCooldownUntil <= lease.AcquiredAt {
				a.UploadCooldownStreak++
			}
			until := outcome.CooldownUntil
			if until <= nowUnix {
				until = nowUnix + int64(pickBackoff(outcome.DefaultBackoffs, a.UploadCooldownStreak, 5*time.Minute).Seconds())
			}
			if until > a.UploadCooldownUntil {
				a.UploadCooldownUntil = until
			}
			if reason := truncateReason(outcome.Reason); reason != "" {
				a.CooldownReason = &reason
			}

		case ImageOutcomeFail:
			a.Fail++
			a.LastUsedAt = &nowStr
			// 探活期若遇普通网络/上游瞬时失败，增加 15 秒探活抖动防止紧循环空转，同时保留待探活语义。
			const probeJitterSecs = 15
			if lease.ImageProbing && a.ImageCooldownUntil == lease.SnapImageCooldown {
				a.ImageCooldownUntil = nowUnix + probeJitterSecs
			}
			if lease.UploadProbing && a.UploadCooldownUntil == lease.SnapUploadCooldown {
				a.UploadCooldownUntil = nowUnix + probeJitterSecs
			}
		}

		return tx.Model(&a).Select(
			"success", "fail", "last_used_at",
			"daily_image_date", "daily_image_count",
			"image_cooldown_until", "upload_cooldown_until",
			"cooldown_reason", "image_cooldown_streak", "upload_cooldown_streak",
		).Updates(&a).Error
	})
	return a, err
}

// RecordAccountHealthCheck 供手动刷新/导入检查调用：更新认证健康状态与订阅类型，
// 绝不因上游失真的 120 计数覆盖正在生效的运行时冷却或锁死账号。
func (r *Repository) RecordAccountHealthCheck(ctx context.Context, id int64, planType string, accountID string, upstreamRemaining int, resetAfter string, planErr error) (Account, error) {
	var a Account
	var lastError *string
	if planErr != nil {
		message := truncateReason(planErr.Error())
		lastError = &message
	}
	err := r.db.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
		if err := tx.Model(&Account{}).Where("id = ?", id).Update("last_error", lastError).Error; err != nil {
			return err
		}
		if err := tx.Where("id = ?", id).First(&a).Error; err != nil {
			return err
		}
		updates := map[string]any{}
		if a.Status == "异常" || a.Status == "限流" {
			updates["status"] = "正常"
		}
		if planErr == nil && planType != "" && (a.AccountID == "" || accountID == a.AccountID) {
			updates["type"] = strings.ToLower(strings.TrimSpace(planType))
		}
		if planErr == nil && accountID != "" && a.AccountID == "" {
			updates["account_id"] = strings.TrimSpace(accountID)
		}
		if upstreamRemaining > 0 {
			updates["quota"] = upstreamRemaining
			updates["remaining"] = upstreamRemaining
		}
		if resetAfter != "" {
			updates["reset_after"] = resetAfter
		}
		if err := tx.Model(&a).Updates(updates).Error; err != nil {
			return err
		}
		return tx.Where("id = ?", id).First(&a).Error
	})
	return a, err
}

func pickBackoff(steps []time.Duration, streak int, fallback time.Duration) time.Duration {
	if len(steps) == 0 {
		return fallback
	}
	idx := streak - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(steps) {
		idx = len(steps) - 1
	}
	return steps[idx]
}

func truncateReason(s string) string {
	s = strings.TrimSpace(s)
	runes := []rune(s)
	if len(runes) <= 240 {
		return s
	}
	return string(runes[:240])
}
