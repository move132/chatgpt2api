package upstream

import (
	"context"
	"errors"
	"net/http"
	"time"
)

type dynamicImageSchedulingKey struct{}

// WithDynamicImageScheduling 让动态调度器接管生图前的限流重试，取图仍使用原账号。
func WithDynamicImageScheduling(ctx context.Context) context.Context {
	return context.WithValue(ctx, dynamicImageSchedulingKey{}, true)
}

func shouldRetryUpstream(ctx context.Context, err error) bool {
	if ctx.Value(dynamicImageSchedulingKey{}) == true {
		var httpErr *UpstreamHTTPError
		if errors.As(err, &httpErr) && httpErr.StatusCode == http.StatusTooManyRequests && !isPostGenerationRetrievalContext(httpErr.Context) {
			return false
		}
	}
	return isTransientUpstreamError(err)
}

// retryTransient re-runs fn until it succeeds, giving up when the failure is not
// transient or the wall clock budget is exhausted. The upstream link drops in
// bursts that can outlast a fixed attempt count, so callers budget by time.
func retryTransient(ctx context.Context, budget time.Duration, fn func() error) error {
	deadline := time.Now().Add(budget)
	for attempt := 0; ; attempt++ {
		err := fn()
		if err == nil {
			return nil
		}
		if !shouldRetryUpstream(ctx, err) || time.Now().After(deadline) {
			return err
		}
		delay := upstreamRetryBaseDelay * time.Duration(attempt+1)
		if delay > time.Duration(upstreamRetryMaxDelaySeconds*float64(time.Second)) {
			delay = time.Duration(upstreamRetryMaxDelaySeconds * float64(time.Second))
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(delay):
		}
	}
}
