package upstream

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/url"
	"sort"
	"strconv"
	"strings"

	http "github.com/bogdanfinn/fhttp"
)

const (
	userSettingsPath         = "/backend-api/settings/user"
	accountUserSettingPath   = "/backend-api/settings/account_user_setting"
	conversationsPath        = "/backend-api/conversations"
	userSettingMemoryFeature = "m3m"
)

// WithBaseURL 允许覆盖上游基础地址（用于单元测试与隔离验证）。
func (u *OpenAIBackendAPI) WithBaseURL(baseURL string) *OpenAIBackendAPI {
	if trimmed := strings.TrimRight(strings.TrimSpace(baseURL), "/"); trimmed != "" {
		u.baseURL = trimmed
	}
	return u
}

// MemorySettings 表示 ChatGPT 官网 /backend-api/settings/user 返回的记忆开关状态。
// m3m 为记忆总开关；m3m_opted_out 为上游伴随返回的退出标记（按需保留）。
type MemorySettings struct {
	MemoryEnabled  bool  `json:"memory_enabled"`
	MemoryOptedOut *bool `json:"memory_opted_out,omitempty"`
}

// MemorySettings 查询账号在 ChatGPT 官网的记忆开关状态。
func (u *OpenAIBackendAPI) MemorySettings(ctx context.Context) (MemorySettings, error) {
	response, err := u.request(ctx, http.MethodGet, userSettingsPath, nil, nil)
	if err != nil {
		return MemorySettings{}, err
	}
	defer response.Body.Close()
	var payload struct {
		Settings struct {
			Memory         *bool `json:"m3m"`
			MemoryOptedOut *bool `json:"m3m_opted_out"`
		} `json:"settings"`
	}
	if err := json.NewDecoder(response.Body).Decode(&payload); err != nil {
		return MemorySettings{}, err
	}
	if payload.Settings.Memory == nil {
		return MemorySettings{}, errors.New("上游 settings/user 响应缺少 settings.m3m 字段")
	}
	return MemorySettings{
		MemoryEnabled:  *payload.Settings.Memory,
		MemoryOptedOut: payload.Settings.MemoryOptedOut,
	}, nil
}

// SetMemoryEnabled 开启或关闭账号在 ChatGPT 官网的记忆功能（feature=m3m，参数在 query 中且不发送请求体）。
func (u *OpenAIBackendAPI) SetMemoryEnabled(ctx context.Context, enabled bool) error {
	path := accountUserSettingPath + "?feature=" + url.QueryEscape(userSettingMemoryFeature) + "&value=" + strconv.FormatBool(enabled)
	response, err := u.request(ctx, http.MethodPatch, path, nil, nil)
	if err != nil {
		return err
	}
	response.Body.Close()
	return nil
}

// ClearConversations 清空账号在 ChatGPT 官网的全部历史聊天记录。
func (u *OpenAIBackendAPI) ClearConversations(ctx context.Context) error {
	response, err := u.request(ctx, http.MethodPatch, conversationsPath, map[string]any{"is_visible": false}, nil)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	body, err := io.ReadAll(response.Body)
	if err != nil {
		return err
	}
	if len(bytes.TrimSpace(body)) == 0 {
		return nil
	}
	var result struct {
		Success *bool `json:"success"`
	}
	if err := json.Unmarshal(body, &result); err == nil && result.Success != nil && !*result.Success {
		return errors.New("上游未确认清空全部聊天记录")
	}
	return nil
}

// AccountPlan 查询 /backend-api/accounts/check/v4-2023-04-27 获取真实订阅类型与 account_id。
func (u *OpenAIBackendAPI) AccountPlan(ctx context.Context) (string, string, error) {
	response, err := u.request(ctx, http.MethodGet, "/backend-api/accounts/check/v4-2023-04-27", nil, nil)
	if err != nil {
		return "", "", err
	}
	defer response.Body.Close()
	var payload struct {
		Accounts map[string]struct {
			Account struct {
				AccountID string `json:"account_id"`
				PlanType  string `json:"plan_type"`
			} `json:"account"`
			Entitlement struct {
				HasActiveSubscription bool `json:"has_active_subscription"`
			} `json:"entitlement"`
		} `json:"accounts"`
	}
	if err := json.NewDecoder(response.Body).Decode(&payload); err != nil {
		return "", "", err
	}
	pick := func(key string) (string, string, bool) {
		entry, ok := payload.Accounts[key]
		if !ok {
			return "", "", false
		}
		plan := strings.ToLower(strings.TrimSpace(entry.Account.PlanType))
		if plan == "" {
			return "", "", false
		}
		return plan, strings.TrimSpace(entry.Account.AccountID), true
	}
	if bound := strings.TrimSpace(u.accountID); bound != "" {
		if plan, id, ok := pick(bound); ok && (id == "" || id == bound) {
			return plan, bound, nil
		}
		// 上游有时用 default 等别名作为键，此时必须由记录内的 ID 确认工作区。
		for key, entry := range payload.Accounts {
			if strings.TrimSpace(entry.Account.AccountID) == bound {
				if plan, _, ok := pick(key); ok {
					return plan, bound, nil
				}
			}
		}
		return "", "", errors.New("上游未返回已绑定工作区的套餐信息")
	}
	if plan, id, ok := pick("default"); ok {
		return plan, id, nil
	}
	keys := make([]string, 0, len(payload.Accounts))
	for k := range payload.Accounts {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		entry := payload.Accounts[k]
		plan := strings.ToLower(strings.TrimSpace(entry.Account.PlanType))
		if plan != "" && plan != "free" && entry.Entitlement.HasActiveSubscription {
			return plan, strings.TrimSpace(entry.Account.AccountID), nil
		}
	}
	for _, k := range keys {
		if plan, id, ok := pick(k); ok {
			return plan, id, nil
		}
	}
	return "", "", errors.New("上游未返回有效账号套餐信息")
}
