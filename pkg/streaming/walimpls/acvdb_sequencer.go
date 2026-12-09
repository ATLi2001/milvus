package walimpls

import (
	"context"
	"sync"
)

// The sequencer is ACVDB's fork: on the WAL's owner, it makes the log's
// order the time ticks' order.  The timetick interceptor enters it before
// stamping a message's tick, and the WAL implementation leaves it as soon
// as the record is handed to the log (for Kafka, once Produce has
// enqueued it), before waiting for the write to be durable.  So records
// are handed over in tick order, and a log that keeps that order (Kafka
// with an idempotent producer) holds them in it.  A replica reading its
// local copy of the log then has every write with a lower tick than any
// record it has.

type sequencerKey struct{}

// sequence is one entry's hold on the sequencer, released once.
type sequence struct {
	once sync.Once
	mu   *sync.Mutex
}

func (s *sequence) leave() {
	s.once.Do(s.mu.Unlock)
}

// Sequencer orders one WAL's appends.  The zero value is ready.
type Sequencer struct {
	mu sync.Mutex
}

// Enter waits for the sequencer and returns ctx carrying the hold, which
// LeaveSequence releases.
func (s *Sequencer) Enter(ctx context.Context) context.Context {
	s.mu.Lock()
	return context.WithValue(ctx, sequencerKey{}, &sequence{mu: &s.mu})
}

// LeaveSequence releases ctx's hold on its sequencer, if it has one and it
// is still held, and reports whether ctx was sequenced.  A WAL
// implementation calls it right after handing the record to the log, and
// whoever entered defers it, in case nothing got that far.  A
// sequenced append that then fails must not be retried, since a retry
// would land after records with higher ticks: the implementation returns
// ErrFenced instead.
func LeaveSequence(ctx context.Context) bool {
	seq, ok := ctx.Value(sequencerKey{}).(*sequence)
	if ok {
		seq.leave()
	}
	return ok
}
