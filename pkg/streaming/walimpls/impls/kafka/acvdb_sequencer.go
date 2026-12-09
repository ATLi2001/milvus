package kafka

import (
	"fmt"

	"github.com/cockroachdb/errors"
	"github.com/confluentinc/confluent-kafka-go/kafka"

	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls"
)

// ACVDB's fork: the Kafka WAL keeps the sequencer's order
// (walimpls.Sequencer).  Produce enqueues records in the order it's
// called, and librdkafka sends them in that order, but without
// idempotence a retried batch can land after a later one.

// keepOrderOnRetry turns on idempotence wherever the producer waits for
// every in-sync replica (acks all, librdkafka's default), which
// idempotence requires.  With acks=1 it stays off: a run without failures
// doesn't retry, so it keeps the order anyway.
func keepOrderOnRetry(config kafka.ConfigMap) {
	acks, err := config.Get("acks", "all")
	if err != nil {
		return
	}
	if _, set := config["enable.idempotence"]; set {
		return
	}
	if a := fmt.Sprint(acks); a == "all" || a == "-1" {
		config.SetKey("enable.idempotence", true)
	}
}

// fenceIfSequenced marks a failed sequenced append as fencing the WAL: a
// retry would put its tick after records with higher ones.
func fenceIfSequenced(sequenced bool, err error) error {
	if !sequenced {
		return err
	}
	return errors.Mark(errors.Wrap(err, "a sequenced append failed"), walimpls.ErrFenced)
}
