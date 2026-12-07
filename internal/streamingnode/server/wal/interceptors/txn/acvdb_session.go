package txn

import "github.com/milvus-io/milvus/pkg/v2/streaming/util/message"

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
