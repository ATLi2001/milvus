package timetick

import (
	"context"

	"github.com/cockroachdb/errors"

	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/timetick/ack"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/txn"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/utility"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
)

var _ interceptors.InterceptorWithBatch = (*timeTickAppendInterceptor)(nil)

// DoAppendBatch appends a transaction, msgs = BeginTxn, body, CommitTxn,
// as one record (ACVDB's fork).  Each message gets what DoAppend would
// give it: its own timestamp and in-flight ack, ascending in msgs' order
// (as the write-ahead buffer needs: no two share a time tick), and the
// session's transaction context.  Why one record is correct:
//   - Log order holds: the acks are released only after the record is
//     written, so no time tick in the log comes before them.
//   - The commit needs no wait: RequestCommitAndWait waits for the body's
//     appends so that a commit is never written without its body, and in
//     one record it can't be.  So each body message joins the session and
//     is done at once, and the commit finds none in flight.
//   - A failed batch wrote nothing, so its session is rolled back in
//     memory, with no RollbackTxn record: readers never see any of it.
//
// The append result is the commit's, as for a transaction committed
// message by message.
func (impl *timeTickAppendInterceptor) DoAppendBatch(ctx context.Context, msgs []message.MutableMessage, appendBatch interceptors.AppendBatch) (ids []message.MessageID, err error) {
	ackManager := impl.operator.AckManager()
	ackers := make([]*ack.Acker, 0, len(msgs))
	immutableMsgs := make([]message.ImmutableMessage, len(msgs))
	var session *txn.TxnSession
	defer func() {
		if err != nil && session != nil {
			session.RollbackInMemory()
		}
		for i, acker := range ackers {
			if err != nil {
				acker.Ack(ack.OptError(err))
				continue
			}
			acker.Ack(ack.OptImmutableMessage(immutableMsgs[i]), ack.OptTxnSession(session))
		}
	}()

	// Allocate the timestamps in msgs' order, so they ascend.
	for i, msg := range msgs {
		var acker *ack.Acker
		if msg.BarrierTimeTick() == 0 {
			acker, err = ackManager.Allocate(ctx)
		} else {
			acker, err = ackManager.AllocateWithBarrier(ctx, msg.BarrierTimeTick())
		}
		if err != nil {
			return nil, errors.Wrap(err, "allocate timestamp failed")
		}
		ackers = append(ackers, acker)
		msgs[i] = msg.WithTimeTick(acker.Timestamp()).WithLastConfirmed(acker.LastConfirmedMessageID())
	}

	if session, msgs[0], err = impl.handleBegin(ctx, msgs[0]); err != nil {
		return nil, err
	}
	last := len(msgs) - 1
	for i := 1; i < last; i++ {
		msgs[i] = msgs[i].WithTxnContext(session.TxnContext())
		if err = session.AddNewMessage(ctx, msgs[i].TimeTick()); err != nil {
			return nil, err
		}
		session.AddNewMessageDoneAndKeepalive(msgs[i].TimeTick())
	}
	msgs[last] = msgs[last].WithTxnContext(session.TxnContext())
	if err = session.RequestCommitAndWait(ctx, msgs[last].TimeTick()); err != nil {
		return nil, err
	}

	if ids, err = appendBatch(txn.WithTxnSession(ctx, session), msgs); err != nil {
		return nil, err
	}
	session.CommitDone()
	for i, msg := range msgs {
		immutableMsgs[i] = msg.IntoImmutableMessage(ids[i])
		impl.operator.MVCCManager().UpdateMVCC(msg)
	}
	commit := immutableMsgs[last]
	utility.ReplaceAppendResultTimeTick(ctx, commit.TimeTick())
	utility.ReplaceAppendResultLastConfirmedMessageID(ctx, commit.LastConfirmedMessageID())
	utility.ReplaceAppendResultTxnContext(ctx, commit.TxnContext())
	return ids, nil
}
