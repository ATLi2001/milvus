package adaptor

import (
	"context"

	"github.com/cockroachdb/errors"
	"go.uber.org/zap"

	"github.com/milvus-io/milvus/internal/streamingnode/server/wal"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/utility"
	"github.com/milvus-io/milvus/internal/util/streamingutil/status"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls"
	"github.com/milvus-io/milvus/pkg/v2/util/contextutil"
)

// appendTxn appends a transaction sent as one Txn message (ACVDB's fork;
// message.NewTxnMessageBuilderV2): its body's inserts and deletes, between
// a BeginTxn and a CommitTxn built here, pass the interceptor chain as one
// batch and are written as one record.  Readers see the same messages as
// for a transaction appended message by message, and assemble it the same
// way.  The result is the commit's.
func (w *walAdaptorImpl) appendTxn(ctx context.Context, txnMsg message.MutableMessage) (*wal.AppendResult, error) {
	batcher, ok := w.rwWALImpls.(walimpls.BatchAppender)
	if !ok {
		return nil, status.NewUnrecoverableError("wal %s can't write a transaction as one record", w.WALName())
	}
	batchInterceptor, ok := w.interceptorBuildResult.Interceptor.(interceptors.InterceptorWithBatch)
	if !ok {
		return nil, status.NewUnrecoverableError("the wal's interceptors can't append a batch")
	}
	msgs, err := unpackTxn(txnMsg)
	if err != nil {
		return nil, err
	}
	for i := range msgs {
		msgs[i] = msgs[i].WithWALTerm(w.Channel().Term)
	}

	// As for Append: the caller can't cancel an append halfway.
	ctx, cancel := contextutil.MergeContext(context.WithoutCancel(ctx), w.availableCtx)
	defer cancel()
	var extraAppendResult utility.ExtraAppendResult
	ctx = utility.WithExtraAppendResult(ctx, &extraAppendResult)
	ids, err := batchInterceptor.DoAppendBatch(ctx, msgs,
		func(ctx context.Context, msgs []message.MutableMessage) (ids []message.MessageID, err error) {
			err = w.retryWhenRecoverableError(ctx, func() (err error) {
				ids, err = batcher.AppendBatch(ctx, msgs)
				return err
			}, "append batch into wal impls failed, retrying...", zap.Int("messages", len(msgs)))
			return ids, err
		})
	if err != nil {
		if errors.Is(err, walimpls.ErrFenced) {
			return nil, w.onFenced(err)
		}
		return nil, err
	}
	return &wal.AppendResult{
		MessageID:              ids[len(ids)-1],
		LastConfirmedMessageID: extraAppendResult.LastConfirmedMessageID,
		TimeTick:               extraAppendResult.TimeTick,
		TxnCtx:                 extraAppendResult.TxnCtx,
	}, nil
}

// unpackTxn returns a Txn message's transaction: a BeginTxn, its body, and
// a CommitTxn, all on its vchannel.  The body must be inserts and deletes,
// which are all a proxy's transaction holds (as in Txn.Append).
func unpackTxn(txnMsg message.MutableMessage) ([]message.MutableMessage, error) {
	txn, err := message.AsMutableTxnMessageV2(txnMsg)
	if err != nil {
		return nil, status.NewInvalidArgument("invalid txn message: %s", err.Error())
	}
	body, err := txn.Body()
	if err != nil {
		return nil, status.NewInvalidArgument("invalid txn message body: %s", err.Error())
	}
	if len(body.GetMessages()) == 0 {
		return nil, status.NewInvalidArgument("empty txn message")
	}
	vchannel := txnMsg.VChannel()
	begin, err := message.NewBeginTxnMessageBuilderV2().
		WithVChannel(vchannel).
		WithHeader(&message.BeginTxnMessageHeader{}).
		WithBody(&message.BeginTxnMessageBody{}).
		BuildMutable()
	if err != nil {
		return nil, err
	}
	commit, err := message.NewCommitTxnMessageBuilderV2().
		WithVChannel(vchannel).
		WithHeader(&message.CommitTxnMessageHeader{}).
		WithBody(&message.CommitTxnMessageBody{}).
		BuildMutable()
	if err != nil {
		return nil, err
	}
	msgs := []message.MutableMessage{begin}
	for _, m := range body.GetMessages() {
		msg := message.NewMutableMessageBeforeAppend(m.GetPayload(), m.GetProperties())
		if (msg.MessageType() != message.MessageTypeInsert && msg.MessageType() != message.MessageTypeDelete) ||
			msg.VChannel() != vchannel {
			return nil, status.NewInvalidArgument("a txn message's body must be inserts and deletes on its vchannel")
		}
		msgs = append(msgs, msg)
	}
	return append(msgs, commit), nil
}
