package message

// A Txn message the proxy sends carries a whole transaction's body in its
// TxnMessageBody (ACVDB's fork): the WAL owner's streaming node appends the
// body with a BeginTxn and a CommitTxn as one record, so a transaction is
// one request and one durable append.  (A Txn message a reader assembles
// keeps its body in ImmutableTxnMessage instead, and its TxnMessageBody
// empty.)

// NewTxnMessageBuilderV2 creates a new message builder for TxnMessageV2.
var NewTxnMessageBuilderV2 = newMutableMessageBuilder[*TxnMessageHeader, *TxnMessageBody]

// AsMutableTxnMessageV2 converts a BasicMessage to MutableTxnMessageV2.
var AsMutableTxnMessageV2 = asSpecializedMutableMessage[*TxnMessageHeader, *TxnMessageBody]
