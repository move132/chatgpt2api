package upstream

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
	"testing/quick"

	tls_client "github.com/bogdanfinn/tls-client"
	"github.com/bogdanfinn/tls-client/profiles"

	"github.com/basketikun/chatgpt2api/internal/config"
)

// prepareProvider 复用真实 TLS 客户端，但不走代理，便于把请求打到本地 httptest。
type prepareProvider struct{}

func (prepareProvider) TLSClient(string, bool, ...int) (tls_client.HttpClient, error) {
	return tls_client.NewHttpClient(tls_client.NewNoopLogger(), tls_client.WithTimeoutSeconds(300), tls_client.WithClientProfile(profiles.Chrome_146), tls_client.WithRandomTLSExtensionOrder())
}

func (prepareProvider) UpstreamClearance(context.Context, string) (string, map[string]string) {
	return "", nil
}

// 上游 prepare 接口最多接受 2 个 upload ID，3 个及以上会返回 422
// Invalid conversation body（#426）；正式会话消息仍然携带全部附件。
func TestPreparePayloadUploadIDs(t *testing.T) {
	prop := func(ids []string) bool {
		mimeTypes := []string{"image/png"}
		body := preparePayload("gpt-5-6", []string{"picture_v2"}, mimeTypes, ids)
		raw, ok := body["prepare_image_upload_ids"]
		got, _ := raw.([]string)
		types, _ := body["attachment_mime_types"].([]string)
		return ok == (len(ids) == 1 || len(ids) == 2) && (!ok || slices.Equal(got, ids)) && slices.Equal(types, mimeTypes)
	}
	ids := []string{"file_1", "file_2", "file_3", "file_4"}
	for i := 0; i <= len(ids); i++ {
		if !prop(ids[:i]) {
			t.Fatalf("count=%d", i)
		}
	}
	if err := quick.Check(prop, nil); err != nil {
		t.Fatal(err)
	}
}

func TestPrepareConversationOmitsUploadIDsForLargeBatches(t *testing.T) {
	var bodies []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		body := map[string]any{}
		_ = json.NewDecoder(request.Body).Decode(&body)
		bodies = append(bodies, body)
		ids, _ := body["prepare_image_upload_ids"].([]any)
		if len(ids) > 2 {
			writer.WriteHeader(http.StatusUnprocessableEntity)
			_, _ = writer.Write([]byte(`{"detail":"Invalid conversation body"}`))
			return
		}
		_, _ = writer.Write([]byte(`{"conduit_token":"conduit"}`))
	}))
	defer server.Close()

	client := NewOpenAIBackendAPI("token", "", prepareProvider{}, &config.Config{})
	client.baseURL = server.URL
	conduit, err := client.prepareConversation(context.Background(), "gpt-5-6", []string{"picture_v2"}, []string{"image/png"}, []string{"file_1", "file_2", "file_3"}, "trace")
	if err != nil {
		t.Fatalf("prepareConversation: %v", err)
	}
	if conduit != "conduit" {
		t.Fatalf("conduit = %q", conduit)
	}
	if len(bodies) != 1 {
		t.Fatalf("requests = %d", len(bodies))
	}
	if value, ok := bodies[0]["prepare_image_upload_ids"]; ok {
		t.Fatalf("prepare_image_upload_ids = %v, want omitted", value)
	}
}
