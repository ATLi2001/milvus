package kafka

import (
	"strconv"
	"strings"

	"github.com/cockroachdb/errors"
	"github.com/confluentinc/confluent-kafka-go/kafka"

	"github.com/milvus-io/milvus-proto/go-api/v2/commonpb"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
)

func UnmarshalMessageID(data string) (message.MessageID, error) {
	id, err := unmarshalMessageID(data)
	if err != nil {
		return nil, err
	}
	return id, nil
}

// unmarshalMessageID parses Marshal's form: "<offset>", or
// "<offset>/<index>" for a message inside a packed record.
func unmarshalMessageID(data string) (kafkaID, error) {
	offset, index, packed := strings.Cut(data, "/")
	v, err := message.DecodeInt64(offset)
	if err != nil {
		return kafkaID{}, errors.Wrapf(message.ErrInvalidMessageID, "decode kafkaID fail with err: %s, id: %s", err.Error(), data)
	}
	id := kafkaID{offset: kafka.Offset(v)}
	if packed {
		i, err := message.DecodeInt64(index)
		if err != nil || i <= 0 {
			return kafkaID{}, errors.Wrapf(message.ErrInvalidMessageID, "decode kafkaID index fail, id: %s", data)
		}
		id.index = i
	}
	return id, nil
}

func NewKafkaID(offset kafka.Offset) message.MessageID {
	return kafkaID{offset: offset}
}

// kafkaID is a message's place in the log: its record's offset, and its
// index in the record.  A plain record holds one message, at index 0; a
// packed record (ACVDB's fork, AppendBatch) holds several, at 0, 1, ....
// Ids are ordered by offset, then index, which is the order a reader sees
// the messages in.
type kafkaID struct {
	offset kafka.Offset
	index  int64
}

// RmqID returns the message id for conversion
// Don't delete this function until conversion logic removed.
// TODO: remove in future.
//
// It drops the index: msgstream positions name records, so a position
// inside a packed record becomes the record's start.  Milvus uses such
// positions only to resume reading from (StartFrom), so this only rereads
// the record's earlier messages, which readers filter by time tick as they
// do any message before a resume point.
func (id kafkaID) KafkaID() kafka.Offset {
	return id.offset
}

// WALName returns the name of message id related wal.
func (id kafkaID) WALName() message.WALName {
	return message.WALNameKafka
}

// LT less than.
func (id kafkaID) LT(other message.MessageID) bool {
	o := other.(kafkaID)
	return id.offset < o.offset || (id.offset == o.offset && id.index < o.index)
}

// LTE less than or equal to.
func (id kafkaID) LTE(other message.MessageID) bool {
	return !other.(kafkaID).LT(id)
}

// EQ Equal to.
func (id kafkaID) EQ(other message.MessageID) bool {
	return id == other.(kafkaID)
}

// Marshal marshal the message id.  A plain record's id (index 0) keeps
// stock Milvus's form, so ids written before packing still parse.
func (id kafkaID) Marshal() string {
	if id.index == 0 {
		return message.EncodeInt64(int64(id.offset))
	}
	return message.EncodeInt64(int64(id.offset)) + "/" + message.EncodeInt64(id.index)
}

// IntoProto marshal the message id to proto.
func (id kafkaID) IntoProto() *commonpb.MessageID {
	return &commonpb.MessageID{
		Id:      id.Marshal(),
		WALName: commonpb.WALName(id.WALName()),
	}
}

func (id kafkaID) String() string {
	if id.index == 0 {
		return strconv.FormatInt(int64(id.offset), 10)
	}
	return strconv.FormatInt(int64(id.offset), 10) + "/" + strconv.FormatInt(id.index, 10)
}
