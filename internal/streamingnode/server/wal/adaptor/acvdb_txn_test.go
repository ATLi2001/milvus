package adaptor_test

import (
	"context"
	"strconv"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v2/msgpb"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/lock"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/redo"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/replicate"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/shard"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/timetick"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/registry"
	"github.com/milvus-io/milvus/internal/util/streamingutil/status"
	"github.com/milvus-io/milvus/pkg/v2/proto/messagespb"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/options"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/types"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls/impls/walimplstest"
	implsregistry "github.com/milvus-io/milvus/pkg/v2/streaming/walimpls/registry"
)

// newTestTxn returns a Txn message as the proxy sends it (ACVDB's fork):
// an insert tagged id, and a delete from collectionToDelete.
func newTestTxn(t *testing.T, id int, collectionToDelete int64) message.MutableMessage {
	insert := message.CreateTestEmptyInsertMesage(int64(id), map[string]string{"id": strconv.Itoa(id)})
	del, err := message.NewDeleteMessageBuilderV1().
		WithHeader(&message.DeleteMessageHeader{CollectionId: collectionToDelete}).
		WithBody(&msgpb.DeleteRequest{}).
		WithVChannel(testVChannel).
		BuildMutable()
	require.NoError(t, err)
	txn, err := message.NewTxnMessageBuilderV2().
		WithVChannel(testVChannel).
		WithHeader(&message.TxnMessageHeader{}).
		WithBody(&message.TxnMessageBody{Messages: []*messagespb.Message{insert.IntoMessageProto(), del.IntoMessageProto()}}).
		BuildMutable()
	require.NoError(t, err)
	return txn
}

// TestWALAppendTxn appends transactions sent as one Txn message: each is
// written as one batch, BeginTxn, body, CommitTxn, at ascending time
// ticks, and read back as one transaction; a failed one writes nothing.
func TestWALAppendTxn(t *testing.T) {
	walimplstest.Reset()
	initResourceForTest(t)
	b := registry.MustGetBuilder(message.WALNameTest,
		redo.NewInterceptorBuilder(),
		lock.NewInterceptorBuilder(),
		replicate.NewInterceptorBuilder(),
		timetick.NewInterceptorBuilder(),
		shard.NewInterceptorBuilder(),
	)
	message.RegisterDefaultWALName(message.WALNameTest)
	o, err := b.Build()
	require.NoError(t, err)
	defer o.Close()
	ctx := context.Background()
	channel := types.PChannelInfo{Name: "pchannel-txn", Term: 1}
	w, err := o.Open(ctx, &wal.OpenOption{Channel: channel, DisableFlusher: true})
	require.NoError(t, err)
	defer w.Close()
	f := &testOneWALFramework{t: t}
	f.testSendCreateCollection(ctx, w)

	const n = 20
	results := make([]*wal.AppendResult, n)
	for i := 0; i < n; i++ {
		results[i], err = w.Append(ctx, newTestTxn(t, i, 1))
		require.NoError(t, err)
		require.NotNil(t, results[i].TxnCtx)
	}

	// A body that fails in the shard interceptor (a delete from a missing
	// collection), after the transaction's session is open: an error, and
	// nothing written.  A non-DML body is refused before the chain.
	_, err = w.Append(ctx, newTestTxn(t, n, 99))
	require.True(t, status.AsStreamingError(err).IsUnrecoverable())
	bad, err := message.NewTxnMessageBuilderV2().
		WithVChannel(testVChannel).
		WithHeader(&message.TxnMessageHeader{}).
		WithBody(&message.TxnMessageBody{Messages: []*messagespb.Message{newTestTxn(t, 0, 1).IntoMessageProto()}}).
		BuildMutable()
	require.NoError(t, err)
	_, err = w.Append(ctx, bad)
	require.Error(t, err)

	// The WAL still appends after the failure.
	last, err := w.Append(ctx, newTestTxn(t, n+1, 1))
	require.NoError(t, err)
	results = append(results, last)

	// Readers assemble each into one transaction at the commit's tick.
	s, err := w.Read(ctx, wal.ReadOption{VChannel: testVChannel, DeliverPolicy: options.DeliverPolicyAll()})
	require.NoError(t, err)
	defer s.Close()
	for i := 0; i < len(results); {
		msg := <-s.Chan()
		if msg.MessageType() != message.MessageTypeTxn {
			continue
		}
		txn := message.AsImmutableTxnMessage(msg)
		require.Equal(t, 2, txn.Size())
		require.Equal(t, results[i].TimeTick, txn.TimeTick())
		require.True(t, results[i].MessageID.EQ(txn.Commit().MessageID()))
		var kinds []message.MessageType
		require.NoError(t, txn.RangeOver(func(m message.ImmutableMessage) error {
			kinds = append(kinds, m.MessageType())
			return nil
		}))
		require.Equal(t, []message.MessageType{message.MessageTypeInsert, message.MessageTypeDelete}, kinds)
		i++
	}

	// The log holds each as consecutive entries, BeginTxn, insert, delete,
	// CommitTxn, of one transaction at ascending time ticks, and nothing of
	// the failed one.
	impls, err := implsregistry.MustGetBuilder(message.WALNameTest).Build()
	require.NoError(t, err)
	defer impls.Close()
	ro, err := impls.Open(ctx, &walimpls.OpenOption{Channel: types.PChannelInfo{Name: channel.Name, AccessMode: types.AccessModeRO}})
	require.NoError(t, err)
	defer ro.Close()
	rs, err := ro.Read(ctx, walimpls.ReadOption{Name: "raw", DeliverPolicy: options.DeliverPolicyAll()})
	require.NoError(t, err)
	defer rs.Close()
	commits := 0
	for commits < len(results) {
		msg := <-rs.Chan()
		if msg.MessageType() != message.MessageTypeBeginTxn {
			require.NotEqual(t, message.MessageTypeCommitTxn, msg.MessageType())
			require.NotEqual(t, message.MessageTypeDelete, msg.MessageType())
			continue
		}
		batch := []message.ImmutableMessage{msg, <-rs.Chan(), <-rs.Chan(), <-rs.Chan()}
		want := []message.MessageType{message.MessageTypeBeginTxn, message.MessageTypeInsert, message.MessageTypeDelete, message.MessageTypeCommitTxn}
		for j, m := range batch {
			require.Equal(t, want[j], m.MessageType())
			require.Equal(t, msg.TxnContext().TxnID, m.TxnContext().TxnID)
			if j > 0 {
				require.Less(t, batch[j-1].TimeTick(), m.TimeTick())
				require.True(t, batch[j-1].MessageID().LT(m.MessageID()))
			}
		}
		require.Equal(t, results[commits].TimeTick, batch[3].TimeTick())
		commits++
	}
}
