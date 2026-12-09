package timetick

import (
	"context"

	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
)

// enterSequence enters the WAL's sequencer (ACVDB's fork;
// walimpls.Sequencer) before msg's tick is stamped.  A CommitTxn first
// waits for its body's appends, as RequestCommitAndWait would after
// stamping, so that no append waits on another while holding the
// sequencer.
func (impl *timeTickAppendInterceptor) enterSequence(ctx context.Context, msg message.MutableMessage) context.Context {
	if msg.MessageType() == message.MessageTypeCommitTxn && msg.TxnContext() != nil {
		if session, err := impl.txnManager.GetSessionOfTxn(msg.TxnContext().TxnID); err == nil {
			// An error here is the commit's: handleCommit reports it.
			_ = session.WaitNoneInFlight(ctx)
		}
	}
	return impl.sequencer.Enter(ctx)
}
