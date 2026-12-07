package kafka

import (
	"time"

	"github.com/confluentinc/confluent-kafka-go/kafka"

	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls/helper"
)

var _ walimpls.ScannerImpls = (*scannerImpl)(nil)

// newScanner creates a new scanner.
func newScanner(scannerName string, start kafkaID, consumer *kafka.Consumer) *scannerImpl {
	s := &scannerImpl{
		ScannerHelper: helper.NewScannerHelper(scannerName),
		consumer:      consumer,
		msgChannel:    make(chan message.ImmutableMessage, 1),
		start:         start,
	}
	go s.executeConsume()
	return s
}

// scannerImpl is the implementation of ScannerImpls for kafka.
type scannerImpl struct {
	*helper.ScannerHelper
	consumer   *kafka.Consumer
	msgChannel chan message.ImmutableMessage
	start      kafkaID // the first id to deliver; earlier ones are skipped.
}

// Chan returns the channel of message.
func (s *scannerImpl) Chan() <-chan message.ImmutableMessage {
	return s.msgChannel
}

// Close the scanner, release the underlying resources.
// Return the error same with `Error`
func (s *scannerImpl) Close() error {
	s.consumer.Unassign()
	err := s.ScannerHelper.Close()
	s.consumer.Close()
	return err
}

func (s *scannerImpl) executeConsume() {
	defer close(s.msgChannel)
	for {
		msg, err := s.consumer.ReadMessage(200 * time.Millisecond)
		if err != nil {
			if s.Context().Err() != nil {
				// context canceled, means the the scanner is closed.
				s.Finish(nil)
				return
			}
			if c, ok := err.(kafka.Error); ok && c.Code() == kafka.ErrTimedOut {
				continue
			}
			s.Finish(err)
			return
		}
		msgs, err := unpackRecord(msg, s.start)
		if err != nil {
			s.Finish(err)
			return
		}
		for _, newImmutableMessage := range msgs {
			select {
			case <-s.Context().Done():
				s.Finish(nil)
				return
			case s.msgChannel <- newImmutableMessage:
			}
		}
	}
}
