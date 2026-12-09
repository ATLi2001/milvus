package kafka

import (
	"testing"

	"github.com/cockroachdb/errors"
	"github.com/confluentinc/confluent-kafka-go/kafka"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls"
)

func TestKeepOrderOnRetry(t *testing.T) {
	for acks, want := range map[string]any{"": true, "all": true, "-1": true, "1": nil} {
		config := kafka.ConfigMap{}
		if acks != "" {
			config["acks"] = acks
		}
		keepOrderOnRetry(config)
		require.Equal(t, want, config["enable.idempotence"], "acks %q", acks)
	}
	config := kafka.ConfigMap{"enable.idempotence": false}
	keepOrderOnRetry(config)
	require.Equal(t, false, config["enable.idempotence"])
}

func TestFenceIfSequenced(t *testing.T) {
	err := errors.New("delivery failed")
	require.False(t, errors.Is(fenceIfSequenced(false, err), walimpls.ErrFenced))
	require.True(t, errors.Is(fenceIfSequenced(true, err), walimpls.ErrFenced))
}
