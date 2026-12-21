package repository

import (
	"context"
	"errors"
	"slices"
	"time"

	"gorm.io/gorm"
)

type Account struct {
	ID                   int64   `gorm:"primaryKey"`
	AccessToken          string  `gorm:"type:text;not null"`
	RefreshToken         string  `gorm:"type:text;not null"`
	IDToken              string  `gorm:"type:text;not null"`
	Email                *string `gorm:"size:255;uniqueIndex"`
	UserID               *string `gorm:"size:255"`
	AccountID            string  `gorm:"size:255;not null"`
	Type                 string  `gorm:"size:64;not null;default:free"`
	IsCodex              bool    `gorm:"not null;default:false"`
	Status               string  `gorm:"size:32;not null;default:正常"`
	Quota                int     `gorm:"not null;default:0"`
	Proxy                string  `gorm:"type:text;not null"`
	Remaining            int     `gorm:"not null;default:0"`
	ResetAfter           *string `gorm:"size:64"`
	Success              int     `gorm:"not null;default:0"`
	Fail                 int     `gorm:"not null;default:0"`
	LastUsedAt           *string `gorm:"size:32"`
	LastRefreshAt        *string `gorm:"size:32"`
	LastError            *string `gorm:"type:text"`
	CreatedAt            string  `gorm:"size:32;not null"`
	ImageInflight        int     `gorm:"not null;default:0"`
	UploadInflight       int     `gorm:"not null;default:0"`
	ImageCooldownUntil   int64   `gorm:"not null;default:0"` // UTC unix seconds; 0=none, 1=expired probe sentinel
	UploadCooldownUntil  int64   `gorm:"not null;default:0"` // UTC unix seconds; 0=none
	CooldownReason       *string `gorm:"size:255"`
	ImageCooldownStreak  int     `gorm:"not null;default:0"`
	UploadCooldownStreak int     `gorm:"not null;default:0"`
	DailyImageDate       string  `gorm:"size:16;not null;default:''"` // Asia/Shanghai YYYY-MM-DD
	DailyImageCount      int     `gorm:"not null;default:0"`
}

func (Account) TableName() string { return "accounts" }

// EffectiveStatus 计算账号当前对外的运行态展示（持久状态仅保留 正常/异常/禁用）。
func (a Account) EffectiveStatus(dailyLimit int, now time.Time) (string, string) {
	if a.Status != "正常" {
		return a.Status, ""
	}
	nowUnix := now.Unix()
	today := ShanghaiDay(now)
	imgCool := a.ImageCooldownUntil > nowUnix
	upCool := a.UploadCooldownUntil > nowUnix
	dailyHit := dailyLimit > 0 && a.DailyImageDate == today && a.DailyImageCount >= dailyLimit
	switch {
	case imgCool && upCool:
		return "生图冷却", "both"
	case imgCool:
		return "生图冷却", "image"
	case upCool:
		return "上传冷却", "upload"
	case dailyHit:
		return "达日上限", "daily_limit"
	default:
		return "正常", ""
	}
}

func (a Account) IsCoolingOrCapped(dailyLimit int, now time.Time) bool {
	if a.Status != "正常" {
		return false
	}
	_, kind := a.EffectiveStatus(dailyLimit, now)
	return kind != ""
}

func (a Account) TodayImageCount(now time.Time) int {
	if a.DailyImageDate == ShanghaiDay(now) {
		return a.DailyImageCount
	}
	return 0
}

func (r *Repository) AccountPage(ctx context.Context, page int, pageSize int, query string, accountType string, status string) ([]Account, int64, []string, error) {
	db := r.db.WithContext(ctx).Model(&Account{})
	if query != "" {
		operator := "LIKE"
		if r.db.Dialector.Name() == "postgres" {
			operator = "ILIKE"
		}
		db = db.Where("email "+operator+" ?", "%"+query+"%")
	}
	if accountType != "" {
		db = db.Where("type = ?", accountType)
	}
	if status != "" {
		db = db.Where("status = ?", status)
	}
	var total int64
	if err := db.Count(&total).Error; err != nil {
		return nil, 0, nil, err
	}
	var items []Account
	if err := db.Order("id").Offset((page - 1) * pageSize).Limit(pageSize).Find(&items).Error; err != nil {
		return nil, 0, nil, err
	}
	var types []string
	if err := r.db.WithContext(ctx).Model(&Account{}).Distinct().Order("type").Pluck("type", &types).Error; err != nil {
		return nil, 0, nil, err
	}
	return items, total, types, nil
}

func (r *Repository) AccountPageWithLimit(ctx context.Context, page int, pageSize int, query string, accountType string, status string, dailyLimit int, now time.Time) ([]Account, int64, []string, error) {
	db := r.db.WithContext(ctx).Model(&Account{})
	if query != "" {
		operator := "LIKE"
		if r.db.Dialector.Name() == "postgres" {
			operator = "ILIKE"
		}
		db = db.Where("email "+operator+" ?", "%"+query+"%")
	}
	if accountType != "" {
		db = db.Where("type = ?", accountType)
	}
	nowUnix := now.Unix()
	today := ShanghaiDay(now)
	switch status {
	case "":
	case "限流", "冷却中":
		if dailyLimit > 0 {
			db = db.Where(
				"status = ? AND (image_cooldown_until > ? OR upload_cooldown_until > ? OR (COALESCE(daily_image_date, '') = ? AND daily_image_count >= ?))",
				"正常", nowUnix, nowUnix, today, dailyLimit,
			)
		} else {
			db = db.Where("status = ? AND (image_cooldown_until > ? OR upload_cooldown_until > ?)", "正常", nowUnix, nowUnix)
		}
	case "生图冷却":
		db = db.Where("status = ? AND image_cooldown_until > ?", "正常", nowUnix)
	case "上传冷却":
		db = db.Where("status = ? AND image_cooldown_until <= ? AND upload_cooldown_until > ?", "正常", nowUnix, nowUnix)
	case "达日上限":
		if dailyLimit > 0 {
			db = db.Where("status = ? AND COALESCE(daily_image_date, '') = ? AND daily_image_count >= ?", "正常", today, dailyLimit)
		} else {
			db = db.Where("1 = 0")
		}
	case "正常":
		if dailyLimit > 0 {
			db = db.Where(
				"status = ? AND image_cooldown_until <= ? AND upload_cooldown_until <= ? AND (COALESCE(daily_image_date, '') != ? OR daily_image_count < ?)",
				"正常", nowUnix, nowUnix, today, dailyLimit,
			)
		} else {
			db = db.Where("status = ? AND image_cooldown_until <= ? AND upload_cooldown_until <= ?", "正常", nowUnix, nowUnix)
		}
	default:
		db = db.Where("status = ?", status)
	}
	var total int64
	if err := db.Count(&total).Error; err != nil {
		return nil, 0, nil, err
	}
	var items []Account
	if err := db.Order("id").Offset((page - 1) * pageSize).Limit(pageSize).Find(&items).Error; err != nil {
		return nil, 0, nil, err
	}
	var types []string
	if err := r.db.WithContext(ctx).Model(&Account{}).Distinct().Order("type").Pluck("type", &types).Error; err != nil {
		return nil, 0, nil, err
	}
	return items, total, types, nil
}

func (r *Repository) Accounts(ctx context.Context) ([]Account, error) {
	var items []Account
	err := r.db.WithContext(ctx).Order("id").Find(&items).Error
	return items, err
}

func (r *Repository) AccountTypes(ctx context.Context) ([]string, error) {
	var types []string
	err := r.db.WithContext(ctx).Model(&Account{}).Distinct().Order("type").Pluck("type", &types).Error
	return types, err
}

func (r *Repository) AccountTypeCounts(ctx context.Context) (map[string]int64, error) {
	var rows []struct {
		Type  string
		Count int64
	}
	if err := r.db.WithContext(ctx).Model(&Account{}).Select("type, count(*) AS count").Where("status NOT IN ?", []string{"禁用", "异常"}).Group("type").Scan(&rows).Error; err != nil {
		return nil, err
	}
	result := make(map[string]int64, len(rows))
	for _, row := range rows {
		result[row.Type] = row.Count
	}
	return result, nil
}

func (r *Repository) ActiveAccounts(ctx context.Context) ([]Account, error) {
	var items []Account
	err := r.db.WithContext(ctx).Where("status NOT IN ?", []string{"禁用", "异常"}).Order("id").Find(&items).Error
	return items, err
}

// NextTextAccount 取最久未使用的可用账号；types 为 nil 表示不限套餐
func (r *Repository) NextTextAccount(ctx context.Context, types []string, excludedEmails []string) (Account, error) {
	db := r.db.WithContext(ctx).Where("access_token <> '' AND status NOT IN ?", []string{"禁用", "异常"})
	if types != nil {
		db = db.Where("type IN ?", types)
	}
	if len(excludedEmails) > 0 {
		db = db.Where("email NOT IN ?", excludedEmails)
	}
	var item Account
	if err := db.Order("COALESCE(last_used_at, '') ASC, id ASC").First(&item).Error; err != nil {
		if errors.Is(err, gorm.ErrRecordNotFound) {
			return Account{}, ErrNotFound
		}
		return Account{}, err
	}
	return item, nil
}

func (r *Repository) AccountByEmail(ctx context.Context, email string) (Account, error) {
	var item Account
	if err := r.db.WithContext(ctx).Where("email = ?", email).First(&item).Error; err != nil {
		if errors.Is(err, gorm.ErrRecordNotFound) {
			return Account{}, ErrNotFound
		}
		return Account{}, err
	}
	return item, nil
}

func (r *Repository) AccountByID(ctx context.Context, id int64) (Account, error) {
	var item Account
	if err := r.db.WithContext(ctx).First(&item, id).Error; err != nil {
		if errors.Is(err, gorm.ErrRecordNotFound) {
			return Account{}, ErrNotFound
		}
		return Account{}, err
	}
	return item, nil
}

func (r *Repository) SaveAccounts(ctx context.Context, items []Account) (int, int, error) {
	added, updated := 0, 0
	err := r.db.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
		for _, item := range items {
			var current Account
			err := tx.Where("email = ?", item.Email).First(&current).Error
			if err == nil {
				item.ID = current.ID
				// 静态模式重新导入也保留已有的动态计数，切换回来后仍按原时间恢复。
				item.UploadInflight = current.UploadInflight
				item.ImageCooldownUntil, item.UploadCooldownUntil = current.ImageCooldownUntil, current.UploadCooldownUntil
				item.ImageCooldownStreak, item.UploadCooldownStreak = current.ImageCooldownStreak, current.UploadCooldownStreak
				item.CooldownReason = current.CooldownReason
				item.DailyImageDate, item.DailyImageCount = current.DailyImageDate, current.DailyImageCount
				updated++
			} else if errors.Is(err, gorm.ErrRecordNotFound) {
				added++
			} else {
				return err
			}
			if err := tx.Save(&item).Error; err != nil {
				return err
			}
		}
		return nil
	})
	return added, updated, err
}

func (r *Repository) SaveDynamicAccounts(ctx context.Context, items []Account) (int, int, error) {
	added, updated := 0, 0
	err := r.db.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
		for _, item := range items {
			if item.Status == "" || item.Status == "限流" {
				item.Status = "正常"
			}
			var current Account
			err := tx.Where("email = ?", item.Email).First(&current).Error
			if err == nil {
				// Re-importing credentials updates tokens/metadata without wiping active cooldowns or usage counters.
				if err := tx.Model(&current).Select("access_token", "refresh_token", "id_token", "user_id", "account_id", "type", "is_codex", "proxy", "last_refresh_at", "last_error").Updates(&item).Error; err != nil {
					return err
				}
				updated++
				continue
			} else if errors.Is(err, gorm.ErrRecordNotFound) {
				added++
			} else {
				return err
			}
			if err := tx.Save(&item).Error; err != nil {
				return err
			}
		}
		return nil
	})
	return added, updated, err
}

func (r *Repository) DeleteAccounts(ctx context.Context, emails []string) (int64, error) {
	result := r.db.WithContext(ctx).Where("email IN ?", emails).Delete(&Account{})
	return result.RowsAffected, result.Error
}

func (r *Repository) UpdateAccount(ctx context.Context, email string, values map[string]any) (Account, error) {
	result := r.db.WithContext(ctx).Model(&Account{}).Where("email = ?", email).Updates(values)
	if result.Error != nil {
		return Account{}, result.Error
	}
	if result.RowsAffected == 0 {
		return Account{}, ErrNotFound
	}
	return r.AccountByEmail(ctx, email)
}

func (r *Repository) ReplaceAccountToken(ctx context.Context, email string, item Account) (Account, error) {
	values := map[string]any{
		"access_token":    item.AccessToken,
		"refresh_token":   item.RefreshToken,
		"id_token":        item.IDToken,
		"email":           item.Email,
		"user_id":         item.UserID,
		"account_id":      item.AccountID,
		"type":            item.Type,
		"is_codex":        item.IsCodex,
		"proxy":           item.Proxy,
		"last_refresh_at": item.LastRefreshAt,
		"last_error":      item.LastError,
	}
	result := r.db.WithContext(ctx).Model(&Account{}).Where("email = ?", email).Updates(values)
	if result.Error != nil {
		return Account{}, result.Error
	}
	if result.RowsAffected == 0 {
		return Account{}, ErrNotFound
	}
	return r.AccountByEmail(ctx, email)
}

// ReplaceAccountTokenIfMatches 仅当数据库当前 access_token 仍是 oldAccessToken 时写入新凭据，
// 防止并发导入或刷新被旧结果覆盖。
func (r *Repository) ReplaceAccountTokenIfMatches(ctx context.Context, id int64, oldAccessToken string, item Account) (Account, bool, error) {
	values := map[string]any{
		"access_token":    item.AccessToken,
		"refresh_token":   item.RefreshToken,
		"id_token":        item.IDToken,
		"user_id":         item.UserID,
		"account_id":      item.AccountID,
		"type":            item.Type,
		"is_codex":        item.IsCodex,
		"last_refresh_at": item.LastRefreshAt,
		"last_error":      item.LastError,
	}
	result := r.db.WithContext(ctx).Model(&Account{}).Where("id = ? AND access_token = ?", id, oldAccessToken).Updates(values)
	if result.Error != nil {
		return Account{}, false, result.Error
	}
	current, err := r.AccountByID(ctx, id)
	if err != nil {
		return Account{}, false, err
	}
	return current, result.RowsAffected > 0, nil
}

// MarkAccountAbnormalIfTokenMatches 仅当账号当前仍使用失效的 token 时标记为异常，避免旧请求覆盖新刷新的凭据。
func (r *Repository) MarkAccountAbnormalIfTokenMatches(ctx context.Context, id int64, failedToken string, lastError string) (bool, error) {
	values := map[string]any{"status": "异常"}
	if lastError != "" {
		values["last_error"] = lastError
	}
	result := r.db.WithContext(ctx).Model(&Account{}).
		Where("id = ? AND access_token = ? AND status <> ?", id, failedToken, "禁用").
		Updates(values)
	return result.RowsAffected > 0, result.Error
}

// DeleteAccountIfTokenMatches 避免已失效的旧请求误删刚刷新的账号。
func (r *Repository) DeleteAccountIfTokenMatches(ctx context.Context, id int64, token string) error {
	return r.db.WithContext(ctx).Where("id = ? AND access_token = ? AND status <> ?", id, token, "禁用").Delete(&Account{}).Error
}

func (r *Repository) TouchAccount(ctx context.Context, email string, now string) error {
	result := r.db.WithContext(ctx).Model(&Account{}).Where("email = ?", email).Update("last_used_at", now)
	if result.Error != nil {
		return result.Error
	}
	if result.RowsAffected == 0 {
		return ErrNotFound
	}
	return nil
}

func (r *Repository) imageAccounts(ctx context.Context, routes, plans []string, attempted map[string]bool) *gorm.DB {
	db := r.db.WithContext(ctx).Model(&Account{}).Where("status = ? AND quota > 0 AND email <> ''", "正常")
	if !slices.Contains(routes, "web") {
		db = db.Where("is_codex = ?", true)
	}
	if len(plans) > 0 {
		db = db.Where("type IN ?", plans)
	}
	excluded := make([]string, 0, len(attempted))
	for email, tried := range attempted {
		if tried {
			excluded = append(excluded, email)
		}
	}
	if len(excluded) > 0 {
		db = db.Where("email NOT IN ?", excluded)
	}
	return db
}

func (r *Repository) AcquireImageAccount(ctx context.Context, routes []string, plans []string, concurrency int, attempted map[string]bool) (Account, bool, error) {
	// 先过滤满载账号再分页。查询与条件更新复用同一组条件，避免并发超领。
	eligible := r.imageAccounts(ctx, routes, plans, attempted).Where("image_inflight < ?", concurrency).Session(&gorm.Session{})
	var ids []int64
	if err := eligible.Order("last_used_at ASC, id ASC").Limit(100).Pluck("id", &ids).Error; err != nil {
		return Account{}, false, err
	}
	now := time.Now().UTC().Format(time.RFC3339)
	for _, id := range ids {
		result := eligible.Where("id = ?", id).Updates(map[string]any{"image_inflight": gorm.Expr("image_inflight + 1"), "last_used_at": now})
		if result.Error != nil {
			return Account{}, false, result.Error
		}
		if result.RowsAffected > 0 {
			item, err := r.AccountByID(ctx, id)
			if err != nil {
				r.ReleaseImageAccountByID(context.WithoutCancel(ctx), id)
				return Account{}, false, err
			}
			return item, true, nil
		}
	}
	return Account{}, false, nil
}

// 满载的账号仍值得等待，已尝试的账号除外。
func (r *Repository) ImageAccountAvailable(ctx context.Context, routes []string, plans []string, attempted map[string]bool) (bool, error) {
	result := r.imageAccounts(ctx, routes, plans, attempted).Select("id").Limit(1).Find(&Account{})
	return result.RowsAffected > 0, result.Error
}

// RecordStaticQuota 保留刷新期间管理员设置的禁用状态。
func (r *Repository) RecordStaticQuota(ctx context.Context, id int64, remaining int, resetAfter string) (Account, error) {
	status := "正常"
	if remaining == 0 {
		status = "限流"
	}
	err := r.db.WithContext(ctx).Model(&Account{}).Where("id = ?", id).Updates(map[string]any{
		"quota": remaining, "remaining": remaining, "reset_after": resetAfter, "last_error": nil,
		"status": gorm.Expr("CASE WHEN status = ? THEN status ELSE ? END", "禁用", status),
	}).Error
	if err != nil {
		return Account{}, err
	}
	return r.AccountByID(ctx, id)
}

func (r *Repository) ReleaseImageAccount(ctx context.Context, email string, success bool, now string, updateStatus bool) error {
	values := map[string]any{
		"image_inflight": gorm.Expr("CASE WHEN image_inflight > 0 THEN image_inflight - 1 ELSE 0 END"),
		"last_used_at":   now,
	}
	if success {
		values["success"] = gorm.Expr("success + 1")
		values["quota"] = gorm.Expr("CASE WHEN quota > 0 THEN quota - 1 ELSE 0 END")
		values["remaining"] = gorm.Expr("CASE WHEN remaining > 0 THEN remaining - 1 ELSE 0 END")
		if updateStatus {
			values["status"] = gorm.Expr("CASE WHEN status NOT IN ? THEN status WHEN quota <= 1 THEN ? ELSE ? END", []string{"正常", "限流"}, "限流", "正常")
		}
	} else {
		values["fail"] = gorm.Expr("fail + 1")
	}
	result := r.db.WithContext(ctx).Model(&Account{}).Where("email = ?", email).Updates(values)
	if result.Error != nil {
		return result.Error
	}
	if result.RowsAffected == 0 {
		return ErrNotFound
	}
	return nil
}

func (r *Repository) ReleaseImageAccountByID(ctx context.Context, id int64) error {
	result := r.db.WithContext(ctx).Model(&Account{}).Where("id = ?", id).Update("image_inflight", gorm.Expr("CASE WHEN image_inflight > 0 THEN image_inflight - 1 ELSE 0 END"))
	return result.Error
}

func (r *Repository) ResetAccountImageInflight(ctx context.Context) error {
	return r.db.WithContext(ctx).Model(&Account{}).
		Where("image_inflight > 0 OR upload_inflight > 0").
		Updates(map[string]any{
			"image_inflight":  0,
			"upload_inflight": 0,
		}).Error
}

// RecoverLegacyLimitedAccounts 将历史版本因 120 倒扣写死为 status="限流" 的账号迁移到动态冷却体系：
// 恢复持久状态为 "正常" 并置入单并发过期探活态（image_cooldown_until=1），同时保留 quota/remaining=120 便于紧急回滚旧镜像。
// 新逻辑不再向 DB 写入 status="限流"，因此仅对历史遗留行生效。
func (r *Repository) RecoverLegacyLimitedAccounts(ctx context.Context) error {
	return r.db.WithContext(ctx).Model(&Account{}).
		Where("status = ?", "限流").
		Updates(map[string]any{
			"status":               "正常",
			"image_cooldown_until": gorm.Expr("CASE WHEN image_cooldown_until = 0 THEN 1 ELSE image_cooldown_until END"),
			"quota":                gorm.Expr("CASE WHEN quota <= 0 THEN 120 ELSE quota END"),
			"remaining":            gorm.Expr("CASE WHEN remaining <= 0 THEN 120 ELSE remaining END"),
		}).Error
}

func (r *Repository) ClearAccountCooldown(ctx context.Context, email string) (Account, error) {
	values := map[string]any{
		"image_cooldown_until":   0,
		"upload_cooldown_until":  0,
		"cooldown_reason":        nil,
		"image_cooldown_streak":  0,
		"upload_cooldown_streak": 0,
	}
	err := r.db.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
		res := tx.Model(&Account{}).Where("email = ?", email).Updates(values)
		if res.Error != nil {
			return res.Error
		}
		if res.RowsAffected == 0 {
			return ErrNotFound
		}
		return tx.Model(&Account{}).Where("email = ? AND status = ?", email, "限流").Update("status", "正常").Error
	})
	if err != nil {
		return Account{}, err
	}
	return r.AccountByEmail(ctx, email)
}

func (r *Repository) AccountSummary(ctx context.Context) (map[string]int64, error) {
	var rows []struct {
		Status string
		Count  int64
		Quota  int64
	}
	if err := r.db.WithContext(ctx).Model(&Account{}).Select("status, count(*) AS count, coalesce(sum(remaining), 0) AS quota").Group("status").Scan(&rows).Error; err != nil {
		return nil, err
	}
	var inflight int64
	if err := r.db.WithContext(ctx).Model(&Account{}).Select("coalesce(sum(image_inflight), 0)").Scan(&inflight).Error; err != nil {
		return nil, err
	}
	result := map[string]int64{"total": 0, "active": 0, "limited": 0, "abnormal": 0, "disabled": 0, "quota": 0, "inflight": inflight}
	for _, row := range rows {
		result["total"] += row.Count
		switch row.Status {
		case "正常":
			result["active"], result["quota"] = row.Count, row.Quota
		case "限流":
			result["limited"] = row.Count
		case "异常":
			result["abnormal"] = row.Count
		case "禁用":
			result["disabled"] = row.Count
		}
	}
	return result, nil
}

func (r *Repository) AccountSummaryWithLimit(ctx context.Context, dailyLimit int, now time.Time) (map[string]int64, error) {
	rows, err := r.db.WithContext(ctx).Model(&Account{}).
		Select("status", "image_inflight", "image_cooldown_until", "upload_cooldown_until", "daily_image_date", "daily_image_count", "remaining").Rows()
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	result := map[string]int64{
		"total":        0,
		"active":       0,
		"limited":      0,
		"abnormal":     0,
		"disabled":     0,
		"quota":        0,
		"inflight":     0,
		"today_images": 0,
		"daily_limit":  int64(dailyLimit),
	}
	for rows.Next() {
		var a Account
		if err := rows.Scan(&a.Status, &a.ImageInflight, &a.ImageCooldownUntil, &a.UploadCooldownUntil, &a.DailyImageDate, &a.DailyImageCount, &a.Remaining); err != nil {
			return nil, err
		}
		result["total"]++
		result["inflight"] += int64(a.ImageInflight)
		todayCount := a.TodayImageCount(now)
		result["today_images"] += int64(todayCount)
		switch a.Status {
		case "正常":
			_, kind := a.EffectiveStatus(dailyLimit, now)
			if kind != "" {
				result["limited"]++
			} else {
				result["active"]++
				if dailyLimit > 0 {
					result["quota"] += int64(max(0, dailyLimit-todayCount))
				} else {
					result["quota"] += int64(max(0, a.Remaining))
				}
			}
		case "限流":
			result["limited"]++
		case "异常":
			result["abnormal"]++
		case "禁用":
			result["disabled"]++
		}
	}
	return result, rows.Err()
}
