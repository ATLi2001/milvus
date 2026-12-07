package lock

import (
	"context"

	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
)

var _ interceptors.InterceptorWithBatch = (*lockAppendInterceptor)(nil)

// DoAppendBatch locks once for the whole batch (ACVDB's fork), as for one
// append: a batch is one vchannel's transaction, none of it exclusive, so
// it takes the vchannel's read lock.  Locking per message instead could
// deadlock: a writer waiting between two read locks blocks the second.
func (r *lockAppendInterceptor) DoAppendBatch(ctx context.Context, msgs []message.MutableMessage, appendBatch interceptors.AppendBatch) ([]message.MessageID, error) {
	g := r.acquireLockGuard(ctx, msgs[0])
	defer g()

	return appendBatch(ctx, msgs)
}
