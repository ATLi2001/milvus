package interceptors

import (
	"context"

	"github.com/cockroachdb/errors"

	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
)

// Batches are ACVDB's fork: the streaming node appends a whole transaction
// (BeginTxn, its body, CommitTxn, all on one vchannel) as one batch, which
// passes the chain once and is written as one record
// (walimpls.BatchAppender).

// AppendBatch appends msgs as one record and returns one id per message.
type AppendBatch = func(ctx context.Context, msgs []message.MutableMessage) ([]message.MessageID, error)

// InterceptorWithBatch is an interceptor with its own batch path.  An
// interceptor without one runs DoAppend on each message in turn, nested
// (appendEach), which is right only where a message's work doesn't block
// on the others; the lock, redo and timetick interceptors have their own.
type InterceptorWithBatch interface {
	DoAppendBatch(ctx context.Context, msgs []message.MutableMessage, appendBatch AppendBatch) ([]message.MessageID, error)
}

// DoAppendBatch runs msgs through every interceptor, then appendBatch.
func (c *chainedInterceptor) DoAppendBatch(ctx context.Context, msgs []message.MutableMessage, appendBatch AppendBatch) ([]message.MessageID, error) {
	return appendBatchThrough(ctx, c.interceptors, msgs, appendBatch)
}

func appendBatchThrough(ctx context.Context, interceptors []Interceptor, msgs []message.MutableMessage, appendBatch AppendBatch) ([]message.MessageID, error) {
	if len(interceptors) == 0 {
		return appendBatch(ctx, msgs)
	}
	next := func(ctx context.Context, msgs []message.MutableMessage) ([]message.MessageID, error) {
		return appendBatchThrough(ctx, interceptors[1:], msgs, appendBatch)
	}
	if b, ok := interceptors[0].(InterceptorWithBatch); ok {
		return b.DoAppendBatch(ctx, msgs, next)
	}
	return appendEach(ctx, msgs, interceptors[0].DoAppend, next)
}

// appendEach runs do on each message, nested: message i's append runs do
// on message i+1, and the last one's appends the batch.  So each message
// gets the interceptor's work as if appended alone (the shard
// interceptor's segment assignment, say), and that work's cleanup runs
// once the whole batch is written.
func appendEach(ctx context.Context, msgs []message.MutableMessage, do AppendInterceptorCall, appendBatch AppendBatch) ([]message.MessageID, error) {
	var ids []message.MessageID
	var appendFrom func(i int) Append
	appendFrom = func(i int) Append {
		return func(ctx context.Context, msg message.MutableMessage) (message.MessageID, error) {
			msgs[i] = msg
			if i+1 < len(msgs) {
				if _, err := do(ctx, msgs[i+1], appendFrom(i+1)); err != nil {
					return nil, err
				}
			} else {
				var err error
				if ids, err = appendBatch(ctx, msgs); err != nil {
					return nil, err
				}
			}
			return ids[i], nil
		}
	}
	if _, err := do(ctx, msgs[0], appendFrom(0)); err != nil {
		return nil, err
	}
	if ids == nil {
		// An interceptor returned without appending: unreachable for the
		// replicate and shard interceptors, which append or fail.
		return nil, errors.New("batch not appended")
	}
	return ids, nil
}
