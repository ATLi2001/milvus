package acvdb

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v2/msgpb"
	"github.com/milvus-io/milvus-proto/go-api/v2/schemapb"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls/impls/walimplstest"
)

const (
	testVChannel = "by-dev-rootcoord-dml_0_1v0"
	testPK       = 100
	testVec      = 101
)

var nextID int64

func immutable(msg message.MutableMessage, tick uint64, txn *message.TxnContext) message.ImmutableMessage {
	msg = msg.WithTimeTick(tick).WithLastConfirmedUseMessageID()
	if txn != nil {
		msg = msg.WithTxnContext(*txn)
	}
	nextID++
	return msg.IntoImmutableMessage(walimplstest.NewTestMessageID(nextID))
}

// testInsert inserts rows pk -> (pk, pk) at dim 2.
func testInsert(t *testing.T, tick uint64, txn *message.TxnContext, pks ...int64) message.ImmutableMessage {
	return immutable(newInsert(t, testVChannel, pks...), tick, txn)
}

func newInsert(t *testing.T, vchannel string, pks ...int64) message.MutableMessage {
	var vectors []float32
	for _, pk := range pks {
		vectors = append(vectors, float32(pk), float32(pk))
	}
	msg, err := message.NewInsertMessageBuilderV1().
		WithHeader(&message.InsertMessageHeader{CollectionId: 1}).
		WithBody(&msgpb.InsertRequest{
			NumRows: uint64(len(pks)),
			FieldsData: []*schemapb.FieldData{
				{FieldId: testPK, Type: schemapb.DataType_Int64, Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{
					Data: &schemapb.ScalarField_LongData{LongData: &schemapb.LongArray{Data: pks}},
				}}},
				{FieldId: testVec, Type: schemapb.DataType_FloatVector, Field: &schemapb.FieldData_Vectors{Vectors: &schemapb.VectorField{
					Dim:  2,
					Data: &schemapb.VectorField_FloatVector{FloatVector: &schemapb.FloatArray{Data: vectors}},
				}}},
			},
		}).
		WithVChannel(vchannel).
		BuildMutable()
	require.NoError(t, err)
	return msg
}

func testDelete(t *testing.T, tick uint64, txn *message.TxnContext, pks ...int64) message.ImmutableMessage {
	msg, err := message.NewDeleteMessageBuilderV1().
		WithHeader(&message.DeleteMessageHeader{CollectionId: 1}).
		WithBody(&msgpb.DeleteRequest{
			NumRows:     int64(len(pks)),
			PrimaryKeys: &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: pks}}},
		}).
		WithVChannel(testVChannel).
		BuildMutable()
	require.NoError(t, err)
	return immutable(msg, tick, txn)
}

func testTxnMarker(t *testing.T, kind message.MessageType, tick uint64, txn *message.TxnContext) message.ImmutableMessage {
	var msg message.MutableMessage
	var err error
	switch kind {
	case message.MessageTypeBeginTxn:
		msg, err = message.NewBeginTxnMessageBuilderV2().WithVChannel(testVChannel).
			WithHeader(&message.BeginTxnMessageHeader{}).WithBody(&message.BeginTxnMessageBody{}).BuildMutable()
	case message.MessageTypeCommitTxn:
		msg, err = message.NewCommitTxnMessageBuilderV2().WithVChannel(testVChannel).
			WithHeader(&message.CommitTxnMessageHeader{}).WithBody(&message.CommitTxnMessageBody{}).BuildMutable()
	case message.MessageTypeRollbackTxn:
		msg, err = message.NewRollbackTxnMessageBuilderV2().WithVChannel(testVChannel).
			WithHeader(&message.RollbackTxnMessageHeader{}).WithBody(&message.RollbackTxnMessageBody{}).BuildMutable()
	}
	require.NoError(t, err)
	return immutable(msg, tick, txn)
}

func TestPendingLog(t *testing.T) {
	l := newPendingLog(testPK)
	l.add(testInsert(t, 10, nil, 1, 2))
	l.add(testDelete(t, 20, nil, 1))

	// An upsert of 2: a transaction's delete and insert, folded into one
	// write at the commit's tick.
	upsert := &message.TxnContext{TxnID: 7}
	l.add(testTxnMarker(t, message.MessageTypeBeginTxn, 30, upsert))
	l.add(testInsert(t, 31, upsert, 2))
	l.add(testDelete(t, 32, upsert, 2))
	// A rolled back transaction is no write.
	rolled := &message.TxnContext{TxnID: 8}
	l.add(testTxnMarker(t, message.MessageTypeBeginTxn, 34, rolled))
	l.add(testInsert(t, 35, rolled, 9))
	l.add(testTxnMarker(t, message.MessageTypeRollbackTxn, 36, rolled))
	l.add(testTxnMarker(t, message.MessageTypeCommitTxn, 40, upsert))

	writes := l.since(0)
	require.Len(t, writes, 3)
	require.Equal(t, uint64(10), writes[0].Tick)
	require.Equal(t, []Version{
		{PK: 1, Vectors: map[int64][]float32{testVec: {1, 1}}},
		{PK: 2, Vectors: map[int64][]float32{testVec: {2, 2}}},
	}, writes[0].Versions)
	require.Equal(t, Write{Tick: 20, Versions: []Version{{PK: 1}}}, writes[1])
	// The delete runs after the insert in the log, at the same tick, so
	// it removes only the older row.
	require.Equal(t, uint64(40), writes[2].Tick)
	require.Equal(t, []Version{{PK: 2, Vectors: map[int64][]float32{testVec: {2, 2}}}}, writes[2].Versions)

	require.Len(t, l.since(20), 1)
	l.prune(20)
	require.Len(t, l.writes, 1)
	require.Equal(t, uint64(40), l.writes[0].Tick)
	l.prune(40)
	require.Empty(t, l.since(0))
}

func TestVersionsAt(t *testing.T) {
	l := newPendingLog(testPK)
	l.add(testInsert(t, 10, nil, 1, 2, 3))
	l.add(testDelete(t, 20, nil, 2))
	l.add(testInsert(t, 30, nil, 1))
	l.prune(20)
	vec := func(pk int64) []float32 { return []float32{float32(pk), float32(pk)} }

	// 1 from the log, 2 deleted, 3 pruned, 4 never read.
	found, unknown := l.versionsAt(testVec, []int64{1, 2, 3, 4}, 30)
	require.Equal(t, map[int64][]float32{1: vec(1), 3: vec(3)}, found)
	require.Equal(t, []int64{4}, unknown)
	// At 25, 1 is its pruned version.
	found, unknown = l.versionsAt(testVec, []int64{1}, 25)
	require.Equal(t, map[int64][]float32{1: vec(1)}, found)
	require.Empty(t, unknown)
	// At 15, 2's pruned version is newer: unknown.
	found, unknown = l.versionsAt(testVec, []int64{2, 3}, 15)
	require.Equal(t, map[int64][]float32{3: vec(3)}, found)
	require.Equal(t, []int64{2}, unknown)
	// Another field isn't known.
	_, unknown = l.versionsAt(testVec+1, []int64{3}, 30)
	require.Equal(t, []int64{3}, unknown)
	// An opaque write may have changed any older version.
	l.push(Write{Tick: 25, Opaque: true})
	found, unknown = l.versionsAt(testVec, []int64{1, 3}, 30)
	require.Equal(t, map[int64][]float32{1: vec(1)}, found)
	require.Equal(t, []int64{3}, unknown)
	l.prune(30)
	_, unknown = l.versionsAt(testVec, []int64{1, 3}, 30)
	require.Equal(t, []int64{3}, unknown)
}
