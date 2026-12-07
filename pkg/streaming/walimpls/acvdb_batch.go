package walimpls

import (
	"context"

	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
)

// BatchAppender is a WALImpls that can write several messages as one
// record (ACVDB's fork; only the Kafka WAL implements it).  The streaming
// node uses it to write a whole transaction (BeginTxn, body, CommitTxn) in
// one durable append instead of one per message.
type BatchAppender interface {
	// AppendBatch writes msgs as one record: a reader sees all of them, in
	// order, or none.  It returns one id per message, ascending in msgs'
	// order, each distinct from every other message's id in the log.
	AppendBatch(ctx context.Context, msgs []message.MutableMessage) ([]message.MessageID, error)
}
