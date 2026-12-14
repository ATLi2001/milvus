package acvdb

import (
	"slices"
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

// pendingLog is one vchannel's received writes past tsafe, in tick order,
// and each key's newest pruned (applied) version.
type pendingLog struct {
	pkField int64
	writes  []Write
	applied map[int64]appliedVersion
	// The newest pruned opaque write's tick: it may have changed any key,
	// so applied versions older than it are unknown.
	appliedOpaque uint64
	// Open transactions' bodies by transaction id, until their commit.
	open map[message.TxnID][]message.ImmutableMessage
}

// appliedVersion is a key's version as of tick: nil vectors if deleted.
type appliedVersion struct {
	tick    uint64
	vectors map[int64][]float32
}

func newPendingLog(pkField int64) *pendingLog {
	return &pendingLog{
		pkField: pkField,
		applied: make(map[int64]appliedVersion),
		open:    make(map[message.TxnID][]message.ImmutableMessage),
	}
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

// prune drops the writes at or below tsafe, applied, keeping each key's
// newest version.  The vectors are copied so they don't hold the decoded
// message's whole batch.
func (l *pendingLog) prune(tsafe uint64) {
	i := sort.Search(len(l.writes), func(i int) bool { return l.writes[i].Tick > tsafe })
	for _, w := range l.writes[:i] {
		if w.Opaque {
			l.appliedOpaque = w.Tick
		}
		for _, v := range w.Versions {
			var vectors map[int64][]float32
			if v.Vectors != nil {
				vectors = make(map[int64][]float32, len(v.Vectors))
				for field, x := range v.Vectors {
					vectors[field] = slices.Clone(x)
				}
			}
			l.applied[v.PK] = appliedVersion{tick: w.Tick, vectors: vectors}
		}
	}
	l.writes = append(l.writes[:0], l.writes[i:]...)
}

// versionsAt returns the keys' vectors in field as of tick mvcc, from the
// writes read through mvcc: found holds each key that exists then, and
// unknown the keys whose version then wasn't read, was overwritten by a
// newer pruned one, or may have been changed by an opaque write.
func (l *pendingLog) versionsAt(field int64, keys []int64, mvcc uint64) (found map[int64][]float32, unknown []int64) {
	latest := make(map[int64]appliedVersion, len(keys))
	for _, pk := range keys {
		latest[pk] = appliedVersion{}
		if v, ok := l.applied[pk]; ok && v.tick <= mvcc {
			latest[pk] = v
		}
	}
	opaque := l.appliedOpaque
	for _, w := range l.writes {
		if w.Tick > mvcc {
			break
		}
		if w.Opaque {
			opaque = w.Tick
		}
		for _, v := range w.Versions {
			if _, ok := latest[v.PK]; ok {
				latest[v.PK] = appliedVersion{tick: w.Tick, vectors: v.Vectors}
			}
		}
	}
	found = make(map[int64][]float32, len(keys))
	for _, pk := range keys {
		switch v := latest[pk]; {
		case v.tick == 0 || v.tick <= opaque:
			unknown = append(unknown, pk)
		case v.vectors == nil:
			// Deleted.
		case v.vectors[field] == nil:
			unknown = append(unknown, pk)
		default:
			found[pk] = v.vectors[field]
		}
	}
	return found, unknown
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
