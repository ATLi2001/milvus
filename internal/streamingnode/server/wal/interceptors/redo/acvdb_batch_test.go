package redo

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls/impls/walimplstest"
)

// TestRedoBatch: on ErrRedo the whole batch is appended again.
func TestRedoBatch(t *testing.T) {
	r := &redoAppendInterceptor{gracefulStop: make(chan struct{})}
	begin, err := message.NewBeginTxnMessageBuilderV2().
		WithVChannel("v1").
		WithHeader(&message.BeginTxnMessageHeader{}).
		WithBody(&message.BeginTxnMessageBody{}).
		BuildMutable()
	require.NoError(t, err)
	commit, err := message.NewCommitTxnMessageBuilderV2().
		WithVChannel("v1").
		WithHeader(&message.CommitTxnMessageHeader{}).
		WithBody(&message.CommitTxnMessageBody{}).
		BuildMutable()
	require.NoError(t, err)
	msgs := []message.MutableMessage{begin, commit}

	calls := 0
	ids, err := r.DoAppendBatch(context.Background(), msgs, func(ctx context.Context, got []message.MutableMessage) ([]message.MessageID, error) {
		calls++
		require.Len(t, got, 2)
		if calls == 1 {
			return nil, ErrRedo
		}
		return []message.MessageID{walimplstest.NewTestMessageID(1), walimplstest.NewTestMessageID(2)}, nil
	})
	require.NoError(t, err)
	require.Equal(t, 2, calls)
	require.Len(t, ids, 2)
}
