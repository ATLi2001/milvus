package redo

import (
	"context"

	"github.com/cockroachdb/errors"

	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
)

var _ interceptors.InterceptorWithBatch = (*redoAppendInterceptor)(nil)

// DoAppendBatch is DoAppend for a batch (ACVDB's fork): it waits for every
// insert's growing segment, and on ErrRedo appends the whole batch again.
// The failed attempt wrote nothing and left no transaction open (the
// timetick interceptor's batch path), so the retry starts afresh, with new
// timestamps.
func (r *redoAppendInterceptor) DoAppendBatch(ctx context.Context, msgs []message.MutableMessage, appendBatch interceptors.AppendBatch) ([]message.MessageID, error) {
	for {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		for _, msg := range msgs {
			if err := r.waitUntilGrowingSegmentReady(ctx, msg); err != nil {
				return nil, err
			}
		}

		ids, err := appendBatch(ctx, msgs)
		if errors.Is(err, ErrRedo) {
			continue
		}
		return ids, err
	}
}
