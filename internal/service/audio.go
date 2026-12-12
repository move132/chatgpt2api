package service

import (
	"context"
	"time"

	"github.com/basketikun/chatgpt2api/internal/config"
	chatgpt "github.com/basketikun/chatgpt2api/internal/upstream"
)

const speechCacheTTL = 10 * time.Minute
const speechCacheMaxEntries = 32
const speechCacheMaxBytes = 4 << 20

// AudioService exposes ChatGPT 官网的语音能力（TTS / STT）为标准 OpenAI 音频接口。
type AudioService struct {
	accounts *AccountService
	logs     *LogService
	proxy    *ProxyService
	config   *config.Config
	cache    ttlCache[cachedSpeech]
}

type cachedSpeech struct {
	Data        []byte
	ContentType string
}

func NewAudioService(accounts *AccountService, logs *LogService, proxy *ProxyService, config *config.Config) *AudioService {
	return &AudioService{accounts: accounts, logs: logs, proxy: proxy, config: config}
}

type SpeechRequest struct {
	Input  string
	Voice  string
	Model  string
	Format string
}

// Speech 把文本合成为语音，返回音频字节与 Content-Type。
func (s *AudioService) Speech(ctx context.Context, request SpeechRequest, callLog *CallLog) ([]byte, string, error) {
	voice, err := chatgpt.ResolveSpeechVoice(request.Voice)
	if err != nil {
		return nil, "", err
	}
	cacheKey := request.Input + "\x00" + voice + "\x00" + request.Format
	if hit, ok := s.cache.get(cacheKey); ok {
		callLog.Add("命中语音缓存", nil)
		return hit.Data, hit.ContentType, nil
	}
	token, err := s.accounts.TextTokenForModel(ctx, nil, nil, "auto")
	if err != nil {
		return nil, "", err
	}
	account, err := s.accounts.Account(ctx, token)
	if err != nil {
		return nil, "", err
	}
	if account.Email != nil {
		callLog.Update(map[string]any{"account_email": *account.Email})
	}
	callLog.Add("已选择上游账号", map[string]any{"account_email": account.Email})
	client := chatgpt.NewOpenAIBackendAPI(token, account.Proxy, s.proxy, s.config).WithAccountID(account.AccountID)
	started := time.Now()
	data, contentType, err := client.Speak(ctx, request.Input, voice, request.Format)
	if err != nil {
		return nil, "", err
	}
	callLog.Add("上游返回音频", map[string]any{"elapsed_ms": time.Since(started).Milliseconds(), "bytes": len(data)})
	if len(data) > 0 && len(data) <= speechCacheMaxBytes {
		s.cache.put(cacheKey, cachedSpeech{Data: data, ContentType: contentType}, speechCacheTTL, speechCacheMaxEntries)
	}
	return data, contentType, nil
}

// Transcribe 把音频转写为文本。
func (s *AudioService) Transcribe(ctx context.Context, data []byte, filename string, contentType string, callLog *CallLog) (string, error) {
	token, err := s.accounts.TextTokenForModel(ctx, nil, nil, "auto")
	if err != nil {
		return "", err
	}
	account, err := s.accounts.Account(ctx, token)
	if err != nil {
		return "", err
	}
	if account.Email != nil {
		callLog.Update(map[string]any{"account_email": *account.Email})
	}
	callLog.Add("已选择上游账号", map[string]any{"account_email": account.Email})
	client := chatgpt.NewOpenAIBackendAPI(token, account.Proxy, s.proxy, s.config).WithAccountID(account.AccountID)
	return client.Transcribe(ctx, data, filename, contentType)
}
