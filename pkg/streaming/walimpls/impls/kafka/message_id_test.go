package kafka

import (
	"testing"

	"github.com/confluentinc/confluent-kafka-go/kafka"
	"github.com/stretchr/testify/assert"

	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
)

func TestMessageID(t *testing.T) {
	assert.Equal(t, kafka.Offset(1), message.MessageID(kafkaID{offset: 1}).(interface{ KafkaID() kafka.Offset }).KafkaID())

	assert.Equal(t, message.WALNameKafka, kafkaID{offset: 1}.WALName())

	assert.True(t, kafkaID{offset: 1}.LT(kafkaID{offset: 2}))
	assert.True(t, kafkaID{offset: 1}.EQ(kafkaID{offset: 1}))
	assert.True(t, kafkaID{offset: 1}.LTE(kafkaID{offset: 1}))
	assert.True(t, kafkaID{offset: 1}.LTE(kafkaID{offset: 2}))
	assert.False(t, kafkaID{offset: 2}.LT(kafkaID{offset: 1}))
	assert.False(t, kafkaID{offset: 2}.EQ(kafkaID{offset: 1}))
	assert.False(t, kafkaID{offset: 2}.LTE(kafkaID{offset: 1}))
	assert.True(t, kafkaID{offset: 2}.LTE(kafkaID{offset: 2}))

	msgID, err := UnmarshalMessageID(kafkaID{offset: 1}.Marshal())
	assert.NoError(t, err)
	assert.Equal(t, kafkaID{offset: 1}, msgID)

	msgID, err = UnmarshalMessageID(kafkaID{offset: kafka.OffsetBeginning}.Marshal())
	assert.NoError(t, err)
	assert.Equal(t, kafkaID{offset: kafka.OffsetBeginning}, msgID)

	_, err = UnmarshalMessageID(string([]byte{0x01, 0x02, 0x03, 0x04}))
	assert.Error(t, err)
}
