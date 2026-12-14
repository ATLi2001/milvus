package acvdb

import (
	"sort"

	"github.com/milvus-io/milvus-proto/go-api/v2/schemapb"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
)

// A vchannel's pending log: the writes a replica has received in its local
// copy of the WAL (acvdb_side.go) whose time ticks are past its tsafe, so
// not applied yet.  An approximate search gates on them.

// Version is one write's effect on one primary key: its new vectors, by
// field id, or for a delete, nil.
type Version struct {
	PK      int64
	Vectors map[int64][]float32
}

// Write is one received write at its time tick: an insert, a delete, or a
// transaction (an upsert's delete and insert), whose versions are folded
// so each key has one: what the key holds once the write applies.  A
// transaction's messages all take the commit's tick, and a delete removes
// only rows older than it, so a key the write inserts holds the inserted
// row whatever the order of its delete and insert.
// Opaque writes are ones whose keys or vectors weren't decoded (keys that
// aren't int64): a gate must treat them as touching anything.
type Write struct {
	Tick     uint64
	Versions []Version
	Opaque   bool
}

// pendingLog is one vchannel's received writes past tsafe, in tick order.
type pendingLog struct {
	pkField int64
	writes  []Write
	// Open transactions' bodies by transaction id, until their commit.
	open map[message.TxnID][]message.ImmutableMessage
}

func newPendingLog(pkField int64) *pendingLog {
	return &pendingLog{pkField: pkField, open: make(map[message.TxnID][]message.ImmutableMessage)}
}

// add takes in one received message of the vchannel.  A transaction's
// body is held until its commit, and becomes one write at the commit's
// tick, as readers apply it; a rolled back one is dropped.  Other messages
// (segment and collection changes, time ticks) aren't writes.
func (l *pendingLog) add(msg message.ImmutableMessage) {
	if txn := msg.TxnContext(); txn != nil {
		switch msg.MessageType() {
		case message.MessageTypeBeginTxn:
			l.open[txn.TxnID] = nil
		case message.MessageTypeCommitTxn:
			body := l.open[txn.TxnID]
			delete(l.open, txn.TxnID)
			l.push(l.decode(msg.TimeTick(), body))
		case message.MessageTypeRollbackTxn:
			delete(l.open, txn.TxnID)
		default:
			l.open[txn.TxnID] = append(l.open[txn.TxnID], msg)
		}
		return
	}
	switch msg.MessageType() {
	case message.MessageTypeInsert, message.MessageTypeDelete:
		l.push(l.decode(msg.TimeTick(), []message.ImmutableMessage{msg}))
	}
}

// push appends w, keeping tick order (the sequencer's log order, unless a
// stock transaction's commit came late).
func (l *pendingLog) push(w Write) {
	i := sort.Search(len(l.writes), func(i int) bool { return l.writes[i].Tick > w.Tick })
	l.writes = append(l.writes, Write{})
	copy(l.writes[i+1:], l.writes[i:])
	l.writes[i] = w
}

// prune drops the writes at or below tsafe: applied.
func (l *pendingLog) prune(tsafe uint64) {
	i := sort.Search(len(l.writes), func(i int) bool { return l.writes[i].Tick > tsafe })
	l.writes = append(l.writes[:0], l.writes[i:]...)
}

// since returns the writes past tsafe.  The caller mustn't change them.
func (l *pendingLog) since(tsafe uint64) []Write {
	i := sort.Search(len(l.writes), func(i int) bool { return l.writes[i].Tick > tsafe })
	return append([]Write(nil), l.writes[i:]...)
}

// decode folds msgs, inserts and deletes at one tick, into one write:
// each key holds its last insert's vectors, or if none, is deleted.
func (l *pendingLog) decode(tick uint64, msgs []message.ImmutableMessage) Write {
	w := Write{Tick: tick}
	index := make(map[int64]int)
	set := func(pk int64, vectors map[int64][]float32) {
		if i, ok := index[pk]; ok {
			if vectors != nil {
				w.Versions[i].Vectors = vectors
			}
			return
		}
		index[pk] = len(w.Versions)
		w.Versions = append(w.Versions, Version{PK: pk, Vectors: vectors})
	}
	for _, msg := range msgs {
		switch msg.MessageType() {
		case message.MessageTypeInsert:
			insert, err := message.AsImmutableInsertMessageV1(msg)
			if err != nil {
				w.Opaque = true
				continue
			}
			body, err := insert.Body()
			if err != nil {
				w.Opaque = true
				continue
			}
			pks, vectors, ok := insertRows(body.GetFieldsData(), l.pkField)
			if !ok {
				w.Opaque = true
				continue
			}
			for i, pk := range pks {
				set(pk, vectors[i])
			}
		case message.MessageTypeDelete:
			del, err := message.AsImmutableDeleteMessageV1(msg)
			if err != nil {
				w.Opaque = true
				continue
			}
			body, err := del.Body()
			if err != nil {
				w.Opaque = true
				continue
			}
			pks := body.GetPrimaryKeys().GetIntId().GetData()
			if len(pks) == 0 {
				pks = body.GetInt64PrimaryKeys()
			}
			if int64(len(pks)) != body.GetNumRows() && body.GetNumRows() != 0 {
				w.Opaque = true
				continue
			}
			for _, pk := range pks {
				set(pk, nil)
			}
		}
	}
	return w
}

// insertRows returns an insert's int64 keys and each row's float vectors
// by field id; ok is false if its keys aren't int64.
func insertRows(fields []*schemapb.FieldData, pkField int64) (pks []int64, vectors []map[int64][]float32, ok bool) {
	for _, f := range fields {
		if f.GetFieldId() == pkField {
			pks = f.GetScalars().GetLongData().GetData()
		}
	}
	if pks == nil {
		return nil, nil, false
	}
	vectors = make([]map[int64][]float32, len(pks))
	for i := range vectors {
		vectors[i] = make(map[int64][]float32)
	}
	for _, f := range fields {
		v := f.GetVectors()
		data := v.GetFloatVector().GetData()
		if data == nil || v.GetDim() <= 0 || len(data) != len(pks)*int(v.GetDim()) {
			continue
		}
		dim := int(v.GetDim())
		for i := range pks {
			vectors[i][f.GetFieldId()] = data[i*dim : (i+1)*dim]
		}
	}
	return pks, vectors, true
}
