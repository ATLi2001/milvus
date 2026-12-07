package streaming

import (
	"context"

	"github.com/milvus-io/milvus/pkg/v2/proto/messagespb"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/types"
	"github.com/milvus-io/milvus/pkg/v2/util/paramtable"
)

// appendPacked appends a transaction as one Txn message (ACVDB's fork):
// one request to the WAL owner's streaming node, which writes BeginTxn,
// msgs and CommitTxn as one Kafka record, instead of a request and a
// replicated append for each of BeginTxn, the body and CommitTxn.  The
// response is the commit's, as for appendWithTxn's stock path.
//
// It packs only on the Kafka WAL, the one that writes such records, and
// only a body no larger than pulsar.maxMessageSize, the size Milvus already
// splits inserts to (msg_pack.go), so a packed record is about as large as
// the largest message Milvus writes anyway.  Otherwise ok is false and the
// caller takes the stock path.
func (u *walAccesserImpl) appendPacked(ctx context.Context, vchannel string, msgs ...message.MutableMessage) (resp AppendResponses, ok bool) {
	if message.GetDefaultWALName() != message.WALNameKafka {
		return resp, false
	}
	body := &message.TxnMessageBody{Messages: make([]*messagespb.Message, 0, len(msgs))}
	size := 0
	for _, msg := range msgs {
		size += msg.EstimateSize()
		body.Messages = append(body.Messages, msg.IntoMessageProto())
	}
	if size > paramtable.Get().PulsarCfg.MaxMessageSize.GetAsInt() {
		return resp, false
	}

	resp = types.NewAppendResponseN(len(msgs))
	txn, err := message.NewTxnMessageBuilderV2().
		WithVChannel(vchannel).
		WithHeader(&message.TxnMessageHeader{}).
		WithBody(body).
		BuildMutable()
	if err != nil {
		resp.FillAllError(err)
		return resp, true
	}
	appendResult, err := u.appendToWAL(ctx, txn)
	resp.FillAllResponse(AppendResponse{
		AppendResult: appendResult,
		Error:        err,
	})
	return resp, true
}
