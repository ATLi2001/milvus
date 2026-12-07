package kafka

import (
	"testing"

	"github.com/confluentinc/confluent-kafka-go/kafka"
	"github.com/stretchr/testify/assert"

	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
)

func TestPackedMessageID(t *testing.T) {
	// Ids order by offset, then index.
	assert.True(t, kafkaID{offset: 1, index: 2}.LT(kafkaID{offset: 2}))
	assert.True(t, kafkaID{offset: 2}.LT(kafkaID{offset: 2, index: 1}))
	assert.True(t, kafkaID{offset: 2, index: 1}.LTE(kafkaID{offset: 2, index: 1}))
	assert.False(t, kafkaID{offset: 2, index: 2}.LTE(kafkaID{offset: 2, index: 1}))
	assert.False(t, kafkaID{offset: 2, index: 1}.EQ(kafkaID{offset: 2}))

	// A packed id round trips; a plain one keeps stock Milvus's form.
	for _, id := range []kafkaID{{offset: 7}, {offset: 7, index: 3}, {offset: kafka.OffsetBeginning}} {
		got, err := UnmarshalMessageID(id.Marshal())
		assert.NoError(t, err)
		assert.Equal(t, id, got)
	}
	assert.Equal(t, message.EncodeInt64(7), kafkaID{offset: 7}.Marshal())
	assert.Equal(t, kafka.Offset(7), message.MessageID(kafkaID{offset: 7, index: 3}).(interface{ KafkaID() kafka.Offset }).KafkaID())
	for _, bad := range []string{"7/", "7/0", "7/-1", "7/!", "/3"} {
		_, err := UnmarshalMessageID(bad)
		assert.Error(t, err, bad)
	}
}

func TestPackedRecord(t *testing.T) {
	msgs := []message.MutableMessage{
		message.CreateTestEmptyInsertMesage(1, map[string]string{"n": "0"}),
		message.CreateTestEmptyInsertMesage(2, map[string]string{"n": "1"}),
		message.CreateTestEmptyInsertMesage(3, map[string]string{"n": "2"}),
	}
	value, err := packRecord(msgs)
	assert.NoError(t, err)
	record := &kafka.Message{
		TopicPartition: kafka.TopicPartition{Offset: 10},
		Value:          value,
		Headers:        []kafka.Header{{Key: packedHeader}},
	}

	// Read from the record's start: every message, in order, with ids
	// (10, 0), (10, 1), (10, 2) and each its own payload and properties.
	got, err := unpackRecord(record, kafkaID{})
	assert.NoError(t, err)
	assert.Len(t, got, 3)
	for i, m := range got {
		assert.True(t, m.MessageID().EQ(kafkaID{offset: 10, index: int64(i)}))
		assert.Equal(t, msgs[i].Payload(), m.Payload())
		n, _ := m.Properties().Get("n")
		assert.Equal(t, message.EncodeInt64(int64(i)), n)
		assert.Equal(t, message.MessageTypeInsert, m.MessageType())
	}

	// Seeking into the record (StartFrom (10, 1)) skips the messages
	// before; StartAfter (10, 2) and later records skip all of it.
	got, err = unpackRecord(record, kafkaID{offset: 10, index: 1})
	assert.NoError(t, err)
	assert.Len(t, got, 2)
	assert.True(t, got[0].MessageID().EQ(kafkaID{offset: 10, index: 1}))
	got, err = unpackRecord(record, kafkaID{offset: 10, index: 3})
	assert.NoError(t, err)
	assert.Empty(t, got)
	got, err = unpackRecord(record, kafkaID{offset: 11})
	assert.NoError(t, err)
	assert.Empty(t, got)

	// A plain record is one message at index 0, as in stock Milvus.
	plain := &kafka.Message{
		TopicPartition: kafka.TopicPartition{Offset: 11},
		Value:          msgs[0].Payload(),
		Headers:        []kafka.Header{{Key: "n", Value: []byte("x")}},
	}
	got, err = unpackRecord(plain, kafkaID{offset: 10, index: 1})
	assert.NoError(t, err)
	assert.Len(t, got, 1)
	assert.True(t, got[0].MessageID().EQ(kafkaID{offset: 11}))
	got, err = unpackRecord(plain, kafkaID{offset: 11, index: 1}) // StartAfter (11)
	assert.NoError(t, err)
	assert.Empty(t, got)

	record.Value = []byte{0xff}
	_, err = unpackRecord(record, kafkaID{})
	assert.Error(t, err)
}
