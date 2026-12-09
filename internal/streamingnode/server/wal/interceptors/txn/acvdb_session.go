package txn

import (
	"context"
	"time"

	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
)

// RollbackInMemory ends a session whose transaction was never written (ACVDB's
// fork: a packed transaction whose append failed, in whatever state it got
// to).  None of it is in the WAL, so no RollbackTxn record is needed; the
// manager drops the session at the next time tick, as any rolled back one.
func (s *TxnSession) RollbackInMemory() {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.state = message.TxnStateRollbacked
	s.cleanup()
}

// WaitNoneInFlight waits until none of the session's messages is being
// appended (ACVDB's fork: a CommitTxn waits for its body before entering
// the WAL's sequencer, so RequestCommitAndWait then finds nothing to wait
// for).  It polls: a body's appends have normally returned before the
// commit is sent.
func (s *TxnSession) WaitNoneInFlight(ctx context.Context) error {
	for {
		s.mu.Lock()
		n := s.inFlightCount
		s.mu.Unlock()
		if n == 0 {
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(time.Millisecond):
		}
	}
}
