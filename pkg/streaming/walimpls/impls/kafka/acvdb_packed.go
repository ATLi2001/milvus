package kafka

import (
	"context"

	"github.com/cockroachdb/errors"
	"github.com/confluentinc/confluent-kafka-go/kafka"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/pkg/v2/proto/messagespb"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/types"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls"
)

// Packed records are ACVDB's fork: AppendBatch writes several messages as
// one Kafka record, so a transaction costs one durable produce, and a
// reader, or a follower broker, holds all of it or none of it.  The
// record's value is a TxnMessageBody listing each message's payload and
// properties, and it carries the header packedHeader, which no message
// property uses.  The scanner unpacks it into the same messages, with ids
// (offset, 0), (offset, 1), ....

const packedHeader = "_acvdb_packed"

var _ walimpls.BatchAppender = (*walImpl)(nil)

// AppendBatch implements walimpls.BatchAppender.
func (w *walImpl) AppendBatch(ctx context.Context, msgs []message.MutableMessage) ([]message.MessageID, error) {
	if w.Channel().AccessMode != types.AccessModeRW {
		panic("write on a wal that is not in read-write mode")
	}
	value, err := packRecord(msgs)
	if err != nil {
		return nil, err
	}
	offset, err := w.produce(ctx, value, []kafka.Header{{Key: packedHeader}})
	if err != nil {
		return nil, err
	}
	ids := make([]message.MessageID, len(msgs))
	for i := range msgs {
		ids[i] = kafkaID{offset: offset, index: int64(i)}
	}
	return ids, nil
}

// packRecord returns a packed record's value.
func packRecord(msgs []message.MutableMessage) ([]byte, error) {
	body := &messagespb.TxnMessageBody{Messages: make([]*messagespb.Message, 0, len(msgs))}
	for _, msg := range msgs {
		body.Messages = append(body.Messages, msg.IntoMessageProto())
	}
	return proto.Marshal(body)
}

// unpackRecord returns a record's messages from start on: its one message,
// or a packed record's, in order.
func unpackRecord(msg *kafka.Message, start kafkaID) ([]message.ImmutableMessage, error) {
	properties := make(map[string]string, len(msg.Headers))
	for _, header := range msg.Headers {
		properties[header.Key] = string(header.Value)
	}
	return unpackValue(int64(msg.TopicPartition.Offset), properties, msg.Value, start)
}

// UnpackRecord returns the messages of the record at offset, with headers
// properties and value, as the scanner reads them.  It is for readers of
// the topic other than the scanner (pkg/acvdb's side reader).
func UnpackRecord(offset int64, properties map[string]string, value []byte) ([]message.ImmutableMessage, error) {
	return unpackValue(offset, properties, value, kafkaID{})
}

func unpackValue(offset int64, properties map[string]string, value []byte, start kafkaID) ([]message.ImmutableMessage, error) {
	if _, packed := properties[packedHeader]; !packed {
		id := kafkaID{offset: kafka.Offset(offset)}
		if id.LT(start) {
			return nil, nil
		}
		return []message.ImmutableMessage{message.NewImmutableMesasge(id, value, properties)}, nil
	}

	body := &messagespb.TxnMessageBody{}
	if err := proto.Unmarshal(value, body); err != nil {
		return nil, errors.Wrapf(err, "unpack kafka record at offset %d", offset)
	}
	msgs := make([]message.ImmutableMessage, 0, len(body.Messages))
	for i, m := range body.Messages {
		id := kafkaID{offset: kafka.Offset(offset), index: int64(i)}
		if id.LT(start) {
			continue
		}
		msgs = append(msgs, message.NewImmutableMesasge(id, m.GetPayload(), m.GetProperties()))
	}
	return msgs, nil
}
