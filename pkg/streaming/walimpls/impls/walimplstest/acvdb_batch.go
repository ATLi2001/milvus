//go:build test
// +build test

package walimplstest

import (
	"context"
	"encoding/json"

	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls"
)

var _ walimpls.BatchAppender = &walImpls{}

// AppendBatch writes msgs as consecutive entries under one lock, so a
// reader sees all of them or none, as a packed Kafka record (ACVDB's fork).
// It fails as Append does, with one random decision for the whole batch.
func (w *walImpls) AppendBatch(ctx context.Context, msgs []message.MutableMessage) ([]message.MessageID, error) {
	if err := w.checkAppend(true); err != nil {
		return nil, err
	}
	ids, err := w.datas.AppendBatch(ctx, msgs)
	walimpls.LeaveSequence(ctx)
	return ids, err
}

func (l *messageLog) AppendBatch(_ context.Context, msgs []message.MutableMessage) ([]message.MessageID, error) {
	l.cond.LockAndBroadcast()
	defer l.cond.L.Unlock()
	datas := make([][]byte, 0, len(msgs))
	ids := make([]message.MessageID, 0, len(msgs))
	for i, msg := range msgs {
		pb := msg.IntoMessageProto()
		data, err := json.Marshal(entry{ID: l.id + int64(i), Payload: pb.Payload, Properties: pb.Properties})
		if err != nil {
			return nil, err
		}
		datas = append(datas, data)
		ids = append(ids, NewTestMessageID(l.id+int64(i)))
	}
	l.id += int64(len(msgs))
	l.logs = append(l.logs, datas...)
	return ids, nil
}
