package service

import (
	"maps"
	"sync"
	"time"
)

type cacheEntry[T any] struct {
	value   T
	expires time.Time
}

// The zero value is ready for use. Values are immutable once published.
type ttlCache[T any] struct {
	mu    sync.Mutex
	items map[string]cacheEntry[T]
}

func (c *ttlCache[T]) get(key string) (T, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	item, ok := c.items[key]
	if ok && time.Now().Before(item.expires) {
		return item.value, true
	}
	delete(c.items, key)
	var zero T
	return zero, false
}

func (c *ttlCache[T]) put(key string, value T, ttl time.Duration, limit int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.items == nil {
		c.items = make(map[string]cacheEntry[T])
	}
	now := time.Now()
	// Remove the replaced entry before applying the limit to the other live keys.
	maps.DeleteFunc(c.items, func(k string, entry cacheEntry[T]) bool {
		return k == key || !now.Before(entry.expires)
	})
	for len(c.items) >= max(1, limit) {
		var oldest string
		var earliest time.Time
		for k, entry := range c.items {
			if earliest.IsZero() || entry.expires.Before(earliest) {
				oldest, earliest = k, entry.expires
			}
		}
		delete(c.items, oldest)
	}
	c.items[key] = cacheEntry[T]{value: value, expires: now.Add(ttl)}
}
