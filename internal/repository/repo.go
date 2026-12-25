package repository

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/basketikun/chatgpt2api/internal/config"
	"github.com/glebarez/sqlite"
	mysqlDriver "github.com/go-sql-driver/mysql"
	"gorm.io/driver/mysql"
	"gorm.io/driver/postgres"
	"gorm.io/gorm"
	"gorm.io/gorm/logger"
	"log"
	"maps"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
)

var ErrNotFound, InactiveStatuses, JobColumns = errors.New("not found"), []string{"禁用", "异常"}, []string{"import_job_id", "import_status", "import_created_at", "import_updated_at", "import_total", "import_completed", "import_added", "import_skipped", "import_refreshed", "import_failed", "import_errors"}

type (
	M          = map[string]any
	Ctx        = context.Context
	Repository struct{ db *gorm.DB }
	Account    struct {
		ID            int64   `gorm:"primaryKey" json:"-"`
		AccessToken   string  `gorm:"type:text;not null" json:"access_token"`
		RefreshToken  string  `gorm:"type:text;not null" json:"refresh_token"`
		IDToken       string  `gorm:"type:text;not null" json:"id_token"`
		Email         *string `gorm:"size:255;uniqueIndex" json:"email"`
		UserID        *string `gorm:"size:255" json:"user_id"`
		AccountID            string  `gorm:"size:255;not null" json:"account_id"`
		Type                 string  `gorm:"size:64;not null;default:free;index:idx_acc_sched,priority:2" json:"type"`
		IsCodex              bool    `gorm:"not null;default:false;index:idx_acc_sched,priority:3" json:"is_codex"`
		Status               string  `gorm:"size:32;not null;default:正常;index:idx_acc_sched,priority:1" json:"status"`
		Quota                int     `gorm:"not null;default:0" json:"quota"`
		Proxy                string  `gorm:"type:text;not null" json:"proxy"`
		Remaining            int     `gorm:"not null;default:0" json:"remaining"`
		ResetAfter           *string `gorm:"size:64" json:"reset_after"`
		Success              int     `gorm:"not null;default:0" json:"success"`
		Fail                 int     `gorm:"not null;default:0" json:"fail"`
		LastUsedAt           *string `gorm:"size:32;index:idx_acc_sched,priority:4" json:"last_used_at"`
		LastRefreshAt        *string `gorm:"size:32" json:"last_refresh_at"`
		LastError            *string `gorm:"type:text" json:"last_error"`
		CreatedAt            string  `gorm:"size:32;not null" json:"created_at"`
		ImageInflight        int     `gorm:"not null;default:0" json:"image_inflight"`
		UploadInflight       int     `gorm:"not null;default:0" json:"upload_inflight"`
		ImageCooldownUntil   int64   `gorm:"not null;default:0" json:"image_cooldown_until"`
		UploadCooldownUntil  int64   `gorm:"not null;default:0" json:"upload_cooldown_until"`
		CooldownReason       *string `gorm:"size:255" json:"cooldown_reason"`
		ImageCooldownStreak  int     `gorm:"not null;default:0" json:"image_cooldown_streak"`
		UploadCooldownStreak int     `gorm:"not null;default:0" json:"upload_cooldown_streak"`
		DailyImageDate       string  `gorm:"size:16;not null;default:''" json:"daily_image_date"`
		DailyImageCount      int     `gorm:"not null;default:0" json:"daily_image_count"`
	}
	APIKey struct {
		ID         string    `gorm:"type:varchar(32);primaryKey"`
		Name       string    `gorm:"type:varchar(255);not null;uniqueIndex:api_key_role_name"`
		Role       string    `gorm:"type:varchar(16);not null;uniqueIndex:api_key_role_name"`
		Key        string    `gorm:"type:varchar(255);not null;uniqueIndex"`
		Plan       string    `gorm:"type:varchar(1024);not null;default:free"`
		Route      string    `gorm:"type:varchar(32);not null;default:web"`
		Enabled    bool      `gorm:"not null"`
		CreatedAt  time.Time `gorm:"not null"`
		LastUsedAt *time.Time
	}
	Conversation struct {
		ID                   int64     `gorm:"primaryKey"`
		OwnerID              string    `gorm:"size:255;not null;index"`
		Title, Model         string    `gorm:"size:255;not null"`
		Type                 string    `gorm:"size:32;not null;index"`
		Messages             any       `gorm:"not null;serializer:json"`
		Extra                M         `gorm:"not null;serializer:json"`
		CreatedAt, UpdatedAt time.Time `gorm:"not null;index"`
	}
	File struct {
		ID            int64  `gorm:"primaryKey"`
		Path          string `gorm:"size:512;not null;uniqueIndex"`
		Kind          string `gorm:"size:32;not null;index"`
		Name          string `gorm:"size:255;not null"`
		Date          string `gorm:"size:10;not null;index"`
		Size          int64  `gorm:"not null"`
		ContentType   string `gorm:"size:128;not null"`
		Storage       string `gorm:"size:16;not null"`
		Local, WebDAV bool   `gorm:"not null"`
		RemoteURL     string `gorm:"type:text;not null"`
		Prompt        string `gorm:"type:text"`
		Width, Height *int
		CreatedAt     string `gorm:"size:32;not null;index"`
	}
	Log struct {
		ID         string    `gorm:"type:varchar(32);primaryKey"`
		Time       time.Time `gorm:"not null;index:idx_logs_time_status,priority:1"`
		Status     string    `gorm:"size:16;not null;default:'';index:idx_logs_time_status,priority:2"`
		Model      string    `gorm:"size:255;not null;default:''"`
		DurationMS float64   `gorm:"not null;default:0"`
		Summary    string    `gorm:"type:text;not null"`
		Detail     M         `gorm:"not null;serializer:json"`
	}
	CallSample struct {
		Time          time.Time
		Status, Model string
		DurationMS    float64
	}
	Task struct {
		ID                                     int64  `gorm:"primaryKey"`
		OwnerID                                string `gorm:"size:255;not null;index"`
		HistoryID, TurnID                      *int64 `gorm:"index"`
		Title, Model, AccountEmail             string `gorm:"size:255;not null"`
		Type, Status, Size, Quality            string `gorm:"size:32;not null;index"`
		Prompt, ConversationID, BaseURL, Error string `gorm:"type:text;not null"`
		PromptDeleted, ResultsDeleted          bool   `gorm:"not null;default:false"`
		OutputCount                            int    `gorm:"not null;default:1"`
		Progress                               string `gorm:"size:128;not null"`
		DurationMS                             *int
		InputTokens, OutputTokens, TotalTokens int       `gorm:"not null;default:0"`
		CreatedAt, UpdatedAt                   time.Time `gorm:"not null;index"`
		StartedAt, EndedAt                     *time.Time
		Results                                []TaskResult `gorm:"foreignKey:TaskID;constraint:OnDelete:CASCADE"`
	}
	TaskResult struct {
		ID                 int64  `gorm:"primaryKey"`
		TaskID             int64  `gorm:"not null;index;uniqueIndex:task_result_position"`
		Position           int    `gorm:"not null;uniqueIndex:task_result_position"`
		Type               string `gorm:"size:16;not null"`
		Name               string `gorm:"size:255;not null"`
		URL, RevisedPrompt string `gorm:"type:text;not null"`
		ContentType        string `gorm:"size:128;not null"`
		Size               int64  `gorm:"not null;default:0"`
	}
	ImportJob struct {
		ID        string `json:"job_id" gorm:"column:import_job_id;size:32;not null"`
		Status    string `json:"status" gorm:"column:import_status;size:16;not null"`
		CreatedAt string `json:"created_at" gorm:"column:import_created_at;size:40;not null"`
		UpdatedAt string `json:"updated_at" gorm:"column:import_updated_at;size:40;not null"`
		Total     int    `json:"total" gorm:"column:import_total;not null;default:0"`
		Completed int    `json:"completed" gorm:"column:import_completed;not null;default:0"`
		Added     int    `json:"added" gorm:"column:import_added;not null;default:0"`
		Skipped   int    `json:"skipped" gorm:"column:import_skipped;not null;default:0"`
		Refreshed int    `json:"refreshed" gorm:"column:import_refreshed;not null;default:0"`
		Failed    int    `json:"failed" gorm:"column:import_failed;not null;default:0"`
		Errors    []M    `json:"errors" gorm:"column:import_errors;not null;serializer:json"`
	}
	CPA struct {
		ID                 string    `gorm:"type:varchar(32);primaryKey"`
		Name               string    `gorm:"size:255;not null"`
		BaseURL, SecretKey string    `gorm:"type:text;not null"`
		ImportJob          ImportJob `gorm:"embedded"`
	}
	Sub struct {
		ID                        string    `gorm:"type:varchar(32);primaryKey"`
		Name, Email, GroupID      string    `gorm:"size:255;not null"`
		BaseURL, Password, APIKey string    `gorm:"type:text;not null"`
		ImportJob                 ImportJob `gorm:"embedded"`
	}
)

func iff[T any](ok bool, a, b T) T               { return config.Iff(ok, a, b) }
func do(ok bool, fns ...func())                  { config.Do(ok, fns...) }
func alt(ok bool, a, b func())                   { config.Alt(ok, a, b) }
func run(err *error, fns ...func())              { config.Run(err, fns...) }
func (APIKey) TableName() string                 { return "api_keys" }
func (CPA) TableName() string                    { return "cpas" }
func (j *ImportJob) AfterFind(_ *gorm.DB) error  { j.Normalize(); return nil }
func (j *ImportJob) BeforeSave(_ *gorm.DB) error { j.Normalize(); return nil }
func (r *Repository) DB(c Ctx) *gorm.DB          { return r.db.WithContext(c) }
func (r *Repository) Dialect() string            { return r.db.Dialector.Name() }
func All[T any](db *gorm.DB) ([]T, error)        { items := []T{}; return items, db.Find(&items).Error }
func (j *ImportJob) Normalize()                  { config.Set(j.Errors == nil, &j.Errors, []M{}) }
func MustAffect(res *gorm.DB) error {
	return iff(res.Error == nil && res.RowsAffected == 0, ErrNotFound, res.Error)
}
func updateTask(db *gorm.DB, it Task) error {
	return db.Model(&Task{}).Where("id = ?", it.ID).Select("*").Omit("id", "owner_id", "created_at", "Results").Updates(&it).Error
}
func First[T any](db *gorm.DB) (T, error) {
	var item T
	err := db.First(&item).Error
	return item, iff(errors.Is(err, gorm.ErrRecordNotFound), ErrNotFound, err)
}
func Open(databaseURL string) (*Repository, error) {
	var dialector, err, isMem, isSQLite, db, models = gorm.Dialector(nil), error(nil), false, false, (*gorm.DB)(nil), ([]any)(nil)
	isMem, isSQLite = false, strings.HasPrefix(databaseURL, "sqlite:///")
	if strings.HasPrefix(databaseURL, "postgresql://") || strings.HasPrefix(databaseURL, "postgres://") {
		dialector = postgres.Open(databaseURL)
	} else if strings.HasPrefix(databaseURL, "mysql://") {
		u, uerr := url.Parse(databaseURL)
		if uerr != nil {
			return nil, uerr
		}
		pw, _ := u.User.Password()
		mc := mysqlDriver.Config{User: u.User.Username(), Passwd: pw, Net: "tcp", Addr: u.Host, DBName: strings.TrimPrefix(u.Path, "/"), Params: map[string]string{}, ParseTime: true, ClientFoundRows: true, Loc: time.UTC}
		for k, vals := range u.Query() {
			if len(vals) > 0 {
				mc.Params[k] = vals[len(vals)-1]
			}
		}
		dialector = mysql.Open(mc.FormatDSN())
	} else if isSQLite {
		var p, base = "", ""
		config.Steps(func() { p = strings.TrimPrefix(databaseURL, "sqlite:///"); base, _, _ = strings.Cut(p, "?") }, func() { isMem = base == ":memory:" || strings.Contains(p, "mode=memory") }, func() { do(!isMem && base != "", func() { err = os.MkdirAll(filepath.Dir(base), 0755) }) })
		dialector = sqlite.Open(p + iff(strings.Contains(p, "?"), "&", "?") + "_txlock=immediate&_pragma=busy_timeout(10000)&_pragma=journal_mode(WAL)&_pragma=synchronous(NORMAL)&_pragma=foreign_keys(1)")
	} else {
		err = fmt.Errorf("不支持的数据库地址: %s", databaseURL)
	}
	gcfg := &gorm.Config{SkipDefaultTransaction: true, PrepareStmt: true, Logger: logger.New(log.Default(), logger.Config{SlowThreshold: 200 * time.Millisecond, LogLevel: logger.Warn, ParameterizedQueries: true, IgnoreRecordNotFoundError: true})}
	config.Steps(func() { models = []any{}; models = append(models, &Account{}); models = append(models, &APIKey{}) }, func() { models = append(models, &Conversation{}); models = append(models, &File{}) }, func() { models = append(models, &Log{}); models = append(models, &Task{}) }, func() { models = append(models, &TaskResult{}); models = append(models, &CPA{}) }, func() { models = append(models, &Sub{}) })
	run(&err, func() { db, err = gorm.Open(dialector, gcfg) }, func() {
		sdb, e := db.DB()
		err = e
		do(e == nil, func() { sdb.SetConnMaxLifetime(time.Hour) }, func() { sdb.SetMaxOpenConns(iff(isMem, 1, iff(!isSQLite, 50, 16))) }, func() { do(!isMem, func() { sdb.SetMaxIdleConns(iff(!isSQLite, 10, 8)) }) }, func() {
			alt(db.Dialector.Name() == "sqlite", func() {
				m := db.Migrator()
				for _, model := range models {
					if err != nil {
						break
					}
					if !m.HasTable(model) {
						err = m.CreateTable(model)
						continue
					}
					stmt := &gorm.Statement{DB: db}
					run(&err, func() { err = stmt.Parse(model) }, func() {
						for _, f := range stmt.Schema.Fields {
							do(err == nil && !f.IgnoreMigration && f.DBName != "" && !m.HasColumn(model, f.DBName), func() { err = m.AddColumn(model, f.Name) })
						}
						for _, idx := range stmt.Schema.ParseIndexes() {
							do(!m.HasIndex(model, idx.Name), func() { _ = m.CreateIndex(model, idx.Name) })
						}
					})
				}
			}, func() { err = db.AutoMigrate(models...) })
		}, func() { do(err != nil, func() { _ = sdb.Close() }) })
	})
	return iff(err == nil, &Repository{db: db}, nil), err
}
func (r *Repository) Close() error {
	if r == nil || r.db == nil {
		return nil
	}
	db, e := r.db.DB()
	if e != nil {
		return e
	}
	return db.Close()
}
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
func (r *Repository) AccountByID(c Ctx, id int64) (Account, error) {
	return First[Account](r.DB(c).Where("id = ?", id))
}
func (r *Repository) AccountByEmail(c Ctx, email string) (a Account, err error) {
	config.Steps(func() { err = iff(email == "", ErrNotFound, nil) }, func() { run(&err, func() { a, err = First[Account](r.DB(c).Where("email = ?", email)) }) })
	return a, err
}
func (r *Repository) AccountTypes(ctx Ctx) ([]string, error) {
	var types []string
	err := r.DB(ctx).Model(&Account{}).Distinct().Order("type").Pluck("type", &types).Error
	return types, err
}
func (r *Repository) AccountPage(ctx Ctx, page, pageSize int, query, accountType, status string) ([]Account, int64, []string, error) {
	db := r.DB(ctx).Model(&Account{})
	if query != "" {
		op := iff(r.Dialect() == "postgres", "ILIKE", "LIKE")
		db = db.Where("email "+op+" ?", "%"+query+"%")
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
	items, err := All[Account](db.Order("id").Offset((page - 1) * pageSize).Limit(pageSize))
	if err != nil {
		return nil, 0, nil, err
	}
	types, err := r.AccountTypes(ctx)
	return items, total, types, err
}
func (r *Repository) AccountPageWithLimit(ctx Ctx, page, pageSize int, query, accountType, status string, dailyLimit int, now time.Time) ([]Account, int64, []string, error) {
	db := r.DB(ctx).Model(&Account{})
	if query != "" {
		op := iff(r.Dialect() == "postgres", "ILIKE", "LIKE")
		db = db.Where("email "+op+" ?", "%"+query+"%")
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
	items, err := All[Account](db.Order("id").Offset((page - 1) * pageSize).Limit(pageSize))
	if err != nil {
		return nil, 0, nil, err
	}
	types, err := r.AccountTypes(ctx)
	return items, total, types, err
}
func (r *Repository) AccountSummary(ctx Ctx) (map[string]int64, error) {
	var rows []struct {
		Status   string
		Count    int64
		Quota    int64
		Inflight int64
	}
	if err := r.DB(ctx).Model(&Account{}).Select("status, COUNT(*) AS count, COALESCE(SUM(remaining), 0) AS quota, COALESCE(SUM(image_inflight), 0) AS inflight").Group("status").Scan(&rows).Error; err != nil {
		return nil, err
	}
	result := map[string]int64{"total": 0, "active": 0, "limited": 0, "abnormal": 0, "disabled": 0, "quota": 0, "inflight": 0}
	for _, row := range rows {
		result["total"] += row.Count
		result["inflight"] += row.Inflight
		switch row.Status {
		case "正常":
			result["active"] += row.Count
			result["quota"] += row.Quota
		case "限流":
			result["limited"] += row.Count
		case "异常":
			result["abnormal"] += row.Count
		case "禁用":
			result["disabled"] += row.Count
		}
	}
	return result, nil
}
func (r *Repository) AccountSummaryWithLimit(ctx Ctx, dailyLimit int, now time.Time) (map[string]int64, error) {
	rows, err := r.DB(ctx).Model(&Account{}).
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
func (r *Repository) SaveAccounts(ctx Ctx, items []Account) (int, int, error) {
	added, updated := 0, 0
	return added, updated, r.DB(ctx).Transaction(func(tx *gorm.DB) (err error) {
		for _, item := range items {
			run(&err, func() {
				err = iff(item.Email == nil || *item.Email == "", errors.New("account email is required"), nil)
			}, func() {
				var cur, e, nf, _v2, _v3 = Account{}, error(nil), false, error(nil), error(nil)
				config.Steps(func() { e = tx.Where("email = ?", *item.Email).First(&cur).Error }, func() { nf = errors.Is(e, gorm.ErrRecordNotFound) })
				alt(e == nil, func() {
					item.ID, item.ImageInflight, updated = cur.ID, cur.ImageInflight, updated+1
					item.UploadInflight = cur.UploadInflight
					item.ImageCooldownUntil, item.UploadCooldownUntil = cur.ImageCooldownUntil, cur.UploadCooldownUntil
					item.ImageCooldownStreak, item.UploadCooldownStreak = cur.ImageCooldownStreak, cur.UploadCooldownStreak
					item.CooldownReason = cur.CooldownReason
					item.DailyImageDate, item.DailyImageCount = cur.DailyImageDate, cur.DailyImageCount
				}, func() { do(nf, func() { added++ }) })
				config.Steps(func() { _v2 = iff(nf, nil, e) }, func() { _v3 = config.Lazy(e == nil || nf, func() error { return tx.Save(&item).Error }, nil) }, func() { err = cmp.Or(_v2, _v3) })
			})
		}
		return err
	})
}
func (r *Repository) SaveDynamicAccounts(ctx Ctx, items []Account) (int, int, error) {
	added, updated := 0, 0
	return added, updated, r.DB(ctx).Transaction(func(tx *gorm.DB) error {
		for _, item := range items {
			if item.Email == nil || *item.Email == "" {
				return errors.New("account email is required")
			}
			if item.Status == "" || item.Status == "限流" {
				item.Status = "正常"
			}
			var cur Account
			err := tx.Where("email = ?", *item.Email).First(&cur).Error
			if err == nil {
				if err := tx.Model(&cur).Select("access_token", "refresh_token", "id_token", "user_id", "account_id", "type", "is_codex", "proxy", "last_refresh_at", "last_error").Updates(&item).Error; err != nil {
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
}
func (r *Repository) ReplaceAccountTokenIfMatches(ctx Ctx, id int64, oldAccessToken string, item Account) (Account, bool, error) {
	values := M{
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
	res := r.DB(ctx).Model(&Account{}).Where("id = ? AND access_token = ?", id, oldAccessToken).Updates(values)
	if res.Error != nil {
		return Account{}, false, res.Error
	}
	cur, err := r.AccountByID(ctx, id)
	if err != nil {
		return Account{}, false, err
	}
	return cur, res.RowsAffected > 0, nil
}
func (r *Repository) MarkAccountAbnormalIfTokenMatches(ctx Ctx, id int64, failedToken, lastError string) (bool, error) {
	values := M{"status": "异常"}
	if lastError != "" {
		values["last_error"] = lastError
	}
	res := r.DB(ctx).Model(&Account{}).Where("id = ? AND access_token = ? AND status <> ?", id, failedToken, "禁用").Updates(values)
	return res.RowsAffected > 0, res.Error
}
func (r *Repository) DeleteAccountIfTokenMatches(ctx Ctx, id int64, token string) error {
	return r.DB(ctx).Where("id = ? AND access_token = ? AND status <> ?", id, token, "禁用").Delete(&Account{}).Error
}
func (r *Repository) RecordStaticQuota(ctx Ctx, id int64, remaining int, resetAfter string) (Account, error) {
	status := iff(remaining == 0, "限流", "正常")
	err := r.DB(ctx).Model(&Account{}).Where("id = ?", id).Updates(M{
		"quota": remaining, "remaining": remaining, "reset_after": resetAfter, "last_error": nil,
		"status": gorm.Expr("CASE WHEN status = ? THEN status ELSE ? END", "禁用", status),
	}).Error
	if err != nil {
		return Account{}, err
	}
	return r.AccountByID(ctx, id)
}
func (r *Repository) UpdateAccount(ctx Ctx, email string, values M) (a Account, err error) {
	var hasQ, _v0 = false, false
	config.Steps(func() { err = iff(email == "", ErrNotFound, nil); _, hasQ = values["quota"] }, func() { _v0 = hasQ && values["remaining"] == nil }, func() { do(_v0, func() { values = maps.Clone(values); values["remaining"] = values["quota"] }) })
	run(&err, func() { err = MustAffect(r.DB(ctx).Model(&Account{}).Where("email = ?", email).Updates(values)) }, func() { a, err = r.AccountByEmail(ctx, email) })
	return a, err
}
func (r *Repository) imageAccounts(ctx Ctx, routes, plans []string, attempted map[string]bool) *gorm.DB {
	var db, ex, _v0, _v1, _v7 = (*gorm.DB)(nil), ([]string)(nil), (*gorm.DB)(nil), "", (func(string, bool))(nil)
	config.Steps(func() { _v0 = r.DB(ctx).Model(&Account{}) }, func() { _v1 = "status = ? AND quota > 0 AND email IS NOT NULL AND email <> ''" }, func() { db = _v0.Where(_v1, "正常") }, func() { do(!slices.Contains(routes, "web"), func() { db = db.Where("is_codex = ?", true) }) }, func() { do(len(plans) > 0, func() { db = db.Where("type IN ?", plans) }) })
	config.Steps(func() { _v7 = func(e string, ok bool) { do(ok && e != "", func() { ex = append(ex, e) }) } }, func() { config.EachM(attempted, _v7) }, func() { do(len(ex) > 0, func() { db = db.Where("email NOT IN ?", ex) }) })
	return db
}
func (r *Repository) AcquireImageAccount(ctx Ctx, routes, plans []string, concurrency int, attempted map[string]bool) (Account, bool, error) {
	eligible := r.imageAccounts(ctx, routes, plans, attempted).Where("image_inflight < ? AND image_inflight < quota", max(1, concurrency)).Session(&gorm.Session{})
	var ids []int64
	if err := eligible.Order("COALESCE(last_used_at, '') ASC, id ASC").Limit(100).Pluck("id", &ids).Error; err != nil {
		return Account{}, false, err
	}
	now := time.Now().UTC().Format(time.RFC3339)
	for _, id := range ids {
		res := eligible.Where("id = ?", id).Updates(M{"image_inflight": gorm.Expr("image_inflight + 1"), "last_used_at": now})
		if res.Error != nil {
			return Account{}, false, res.Error
		}
		if res.RowsAffected > 0 {
			it, err := r.AccountByID(ctx, id)
			do(err != nil, func() { _ = r.ReleaseImageAccountByID(context.WithoutCancel(ctx), id) })
			return it, err == nil, err
		}
	}
	return Account{}, false, nil
}
func (r *Repository) ImageAccountAvailable(ctx Ctx, routes, plans []string, attempted map[string]bool) (bool, error) {
	res := r.imageAccounts(ctx, routes, plans, attempted).Select("id").Limit(1).Find(&Account{})
	return res.RowsAffected > 0, res.Error
}
func (r *Repository) ReleaseImageAccount(ctx Ctx, email string, success bool, now string, updateStatus ...bool) error {
	return config.Lazy1(email == "", func() error { return ErrNotFound }, func() error {
		shouldUpdateStatus := len(updateStatus) == 0 || updateStatus[0]
		vals := M{"image_inflight": gorm.Expr("CASE WHEN image_inflight > 0 THEN image_inflight - 1 ELSE 0 END"), "last_used_at": now}
		dec := func(c string) any { return gorm.Expr("CASE WHEN " + c + " > 0 THEN " + c + " - 1 ELSE 0 END") }
		stExpr := gorm.Expr("CASE WHEN status IN (?, ?) THEN status WHEN quota <= 1 THEN ? WHEN status = ? THEN ? ELSE status END", "禁用", "异常", "限流", "限流", "正常")
		alt(success, func() {
			vals["success"], vals["quota"], vals["remaining"] = gorm.Expr("success + 1"), dec("quota"), dec("remaining")
			if shouldUpdateStatus {
				vals["status"] = stExpr
			}
		}, func() { vals["fail"] = gorm.Expr("fail + 1") })
		return MustAffect(r.DB(ctx).Model(&Account{}).Where("email = ?", email).Updates(vals))
	})
}
func (r *Repository) ReleaseImageAccountByID(ctx Ctx, id int64) error {
	return r.DB(ctx).Model(&Account{}).Where("id = ?", id).Update("image_inflight", gorm.Expr("CASE WHEN image_inflight > 0 THEN image_inflight - 1 ELSE 0 END")).Error
}
func (r *Repository) ResetAccountImageInflight(ctx Ctx) error {
	return r.DB(ctx).Model(&Account{}).Where("image_inflight > 0 OR upload_inflight > 0").Updates(M{
		"image_inflight":  0,
		"upload_inflight": 0,
	}).Error
}
func (r *Repository) RecoverLegacyLimitedAccounts(ctx Ctx) error {
	return r.DB(ctx).Model(&Account{}).
		Where("status = ?", "限流").
		Updates(M{
			"status":               "正常",
			"image_cooldown_until": gorm.Expr("CASE WHEN image_cooldown_until = 0 THEN 1 ELSE image_cooldown_until END"),
			"quota":                gorm.Expr("CASE WHEN quota <= 0 THEN 120 ELSE quota END"),
			"remaining":            gorm.Expr("CASE WHEN remaining <= 0 THEN 120 ELSE remaining END"),
		}).Error
}
func (r *Repository) ClearAccountCooldown(ctx Ctx, email string) (Account, error) {
	values := M{
		"image_cooldown_until":   0,
		"upload_cooldown_until":  0,
		"cooldown_reason":        nil,
		"image_cooldown_streak":  0,
		"upload_cooldown_streak": 0,
	}
	err := r.DB(ctx).Transaction(func(tx *gorm.DB) error {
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
func (r *Repository) SaveFile(ctx Ctx, item File) error {
	var cur File
	err := r.DB(ctx).Select("id").Where("path = ?", item.Path).First(&cur).Error
	if err == nil {
		item.ID = cur.ID
		return r.DB(ctx).Model(&File{}).Where("id = ?", cur.ID).Select("*").Omit("id").Updates(&item).Error
	}
	return config.Lazy(errors.Is(err, gorm.ErrRecordNotFound), func() error { return r.DB(ctx).Create(&item).Error }, err)
}
func (r *Repository) UpdateFileStorage(ctx Ctx, item File) error {
	return r.DB(ctx).Model(&File{}).Where("path = ?", item.Path).
		Select("Storage", "Local", "WebDAV", "RemoteURL").Updates(item).Error
}
func (r *Repository) Logs(ctx Ctx, startDate, endDate, status string, page, pageSize int) (items []Log, total int64, err error) {
	var db = (*gorm.DB)(nil)
	config.Steps(func() { page, pageSize = max(1, page), max(1, pageSize); db = r.DB(ctx).Model(&Log{}) }, func() { do(startDate != "", func() { db = db.Where("time >= ?", startDate) }) })
	do(endDate != "", func() {
		var end, e, _v0 = time.Time{}, error(nil), (func())(nil)
		config.Steps(func() { end, e = time.Parse("2006-01-02", endDate); err = e }, func() { _v0 = func() { db = db.Where("time < ?", end.AddDate(0, 0, 1).Format("2006-01-02")) } }, func() { do(e == nil, _v0) })
	})
	do(status != "", func() { db = db.Where("status = ?", status) })
	run(&err, func() { err = db.Count(&total).Error }, func() { items, err = All[Log](db.Order("time DESC").Offset((page - 1) * pageSize).Limit(pageSize)) })
	return items, total, err
}
func logColumns(d M) (string, string, float64) {
	var status, model, f1, i1, i2, n, fn = "", "", float64(0), 0, int64(0), json.Number(""), float64(0)
	config.Steps(func() { status, _ = d["status"].(string); model, _ = d["model"].(string) }, func() { f1, _ = d["duration_ms"].(float64); i1, _ = d["duration_ms"].(int) }, func() { i2, _ = d["duration_ms"].(int64); n, _ = d["duration_ms"].(json.Number) }, func() { fn, _ = strconv.ParseFloat(string(n), 64) })
	return status, model, cmp.Or(f1, float64(i1), float64(i2), fn)
}
func (r *Repository) SaveLog(c Ctx, it Log) error {
	it.Status, it.Model, it.DurationMS = logColumns(it.Detail)
	return r.DB(c).Create(&it).Error
}
func (r *Repository) UpdateLog(c Ctx, id, summary string, detail M) error {
	st, m, dur := logColumns(detail)
	return MustAffect(r.DB(c).Model(&Log{}).Where("id = ?", id).Select("Summary", "Detail", "Status", "Model", "DurationMS").Updates(Log{Summary: summary, Detail: detail, Status: st, Model: m, DurationMS: dur}))
}
func (r *Repository) FailRunningLogs(ctx Ctx, started time.Time) error {
	const stage, reason = "调用中断", "服务已重启，调用中断，耗时截至最后一次进度"
	stamp := started.UTC().Format(time.RFC3339)
	var batch []Log
	return r.DB(ctx).Where("status = ?", "running").FindInBatches(&batch, 100, func(tx *gorm.DB, _ int) (err error) {
		for _, it := range batch {
			var _v8, _v9, _v10, _v11 = (*gorm.DB)(nil), (*gorm.DB)(nil), (*gorm.DB)(nil), Log{}
			var d, prev, last, te, ev, _v0, _v1 = M(nil), "", "", error(nil), ([]any)(nil), "", time.Time{}
			if !it.Time.Before(started) {
				continue
			}
			config.Steps(func() { d = iff(it.Detail == nil, M{}, it.Detail); prev, _ = d["stage"].(string) }, func() { last, _ = d["updated_at"].(string); _, te = time.Parse(time.RFC3339, last) }, func() { _v1 = it.Time.Add(time.Duration(it.DurationMS) * time.Millisecond).UTC() }, func() { _v0 = _v1.Format(time.RFC3339); config.Set(te != nil, &last, _v0) }, func() { ev, _ = d["events"].([]any) }, func() { d["events"] = append(ev, M{"message": stage, "time": last, "elapsed_ms": it.DurationMS}) })
			d["status"], d["error"], d["stage"], d["ended_at"], d["updated_at"], d["duration_ms"] = "failed", reason, stage, last, stamp, it.DurationMS
			run(&err, func() { _v10 = tx.Model(&Log{}).Where("id = ? AND status = ?", it.ID, "running") }, func() { _v9 = _v10.Select("Summary", "Status", "Detail"); _v11 = Log{} }, func() { _v11.Summary = strings.TrimSuffix(it.Summary, prev) + stage; _v11.Status = "failed" }, func() { _v11.Detail = d; _v8 = _v9.Updates(_v11); err = _v8.Error })
		}
		return err
	}).Error
}
func (r *Repository) CallSamples(ctx Ctx, start, end time.Time) ([]CallSample, error) {
	var q, raw, err, out, _v0 = (*gorm.DB)(nil), ([]CallSample)(nil), error(nil), ([]CallSample)(nil), (*gorm.DB)(nil)
	config.Steps(func() { _v0 = r.DB(ctx).Model(&Log{}).Select("time", "status", "model", "duration_ms") }, func() { q = _v0.Where("status IN ?", []string{"success", "failed", "running"}) })
	alt(r.Dialect() == "sqlite", func() { q = q.Where("time >= ? AND time <= ?", start.Add(-14*time.Hour), end.Add(14*time.Hour)) }, func() { q = q.Where("time >= ? AND time < ?", start, end) })
	config.Steps(func() { err = q.Find(&raw).Error; out = raw[:0] })
	config.Each(raw, func(s CallSample) { do(!s.Time.Before(start) && s.Time.Before(end), func() { out = append(out, s) }) })
	return out, err
}
func (r *Repository) CountActiveTasks(c Ctx, ownerID string) (int64, error) {
	var n int64
	return n, r.DB(c).Model(&Task{}).Where("owner_id = ? AND status IN ?", ownerID, []string{"queued", "running"}).Count(&n).Error
}
func (r *Repository) SaveTask(c Ctx, item Task) (Task, error) {
	return item, config.Lazy(item.ID == 0, func() error { return r.DB(c).Omit("Results").Create(&item).Error }, config.Lazy(item.ID != 0, func() error { return updateTask(r.DB(c), item) }, nil))
}
func (r *Repository) CompleteTask(c Ctx, item Task, results []TaskResult) (err error) {
	return r.DB(c).Transaction(func(tx *gorm.DB) error {
		config.EachI(results, func(i int, _ TaskResult) { results[i].TaskID = item.ID })
		run(&err, func() { err = tx.Where("task_id = ?", item.ID).Delete(&TaskResult{}).Error }, func() { do(len(results) > 0, func() { err = tx.Create(&results).Error }) }, func() { err = updateTask(tx, item) })
		return err
	})
}
