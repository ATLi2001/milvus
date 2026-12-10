package acvdb

import (
	"context"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"go.uber.org/atomic"

	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/types"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls/registry"
	"github.com/milvus-io/milvus/pkg/v2/util/paramtable"
)

// TestSideReader appends to a Kafka WAL and reads it back with the side
// reader, against a broker at localhost:9092; it runs only with
// ACVDB_KAFKA_TEST set.  Each write is in the snapshot taken once its
// append returns, and pruned once tsafe passes it.
func TestSideReader(t *testing.T) {
	if os.Getenv("ACVDB_KAFKA_TEST") == "" {
		t.Skip("set ACVDB_KAFKA_TEST to run against a Kafka broker")
	}
	paramtable.Init()
	t.Setenv(LocalKafkaEnv, "localhost:9092")
	pchannel := fmt.Sprintf("acvdb-side-%d", time.Now().UnixNano())
	vchannel := pchannel + "_1v0"
	other := pchannel + "_2v0"

	o, err := registry.MustGetBuilder(message.WALNameKafka).Build()
	require.NoError(t, err)
	defer o.Close()
	ctx := context.Background()
	w, err := o.Open(ctx, &walimpls.OpenOption{Channel: types.PChannelInfo{Name: pchannel, AccessMode: types.AccessModeRW}})
	require.NoError(t, err)
	defer w.Close()
	appendAt := func(tick uint64, vchannel string, pk int64) {
		msg := newInsert(t, vchannel, pk).WithTimeTick(tick).WithLastConfirmedUseMessageID()
		_, err := w.Append(ctx, msg)
		require.NoError(t, err)
	}
	// Written before the reader starts: still read, from the log's start.
	appendAt(5, vchannel, 1)

	tsafe := atomic.NewUint64(0)
	require.NoError(t, Watch(vchannel, testPK, tsafe.Load))
	defer Unwatch(vchannel)
	for i := int64(2); i <= 20; i++ {
		appendAt(uint64(i*10), vchannel, i)
		appendAt(uint64(i*10+1), other, i)
		writes, received, err := Snapshot(ctx, vchannel, tsafe.Load())
		require.NoError(t, err)
		require.Equal(t, uint64(i*10+1), received)
		require.Len(t, writes, int(i))
		require.Equal(t, []Version{{PK: i, Vectors: map[int64][]float32{testVec: {float32(i), float32(i)}}}}, writes[i-1].Versions)
	}

	// Tsafe passes 100: those writes are applied.
	tsafe.Store(100)
	writes, _, err := Snapshot(ctx, vchannel, tsafe.Load())
	require.NoError(t, err)
	require.Len(t, writes, 10)
	require.Equal(t, uint64(110), writes[0].Tick)

	// Watching another vchannel rereads the log for it.
	require.NoError(t, Watch(other, testPK, func() uint64 { return 0 }))
	defer Unwatch(other)
	writes, _, err = Snapshot(ctx, other, 0)
	require.NoError(t, err)
	require.Len(t, writes, 19)
	writes, _, err = Snapshot(ctx, vchannel, tsafe.Load())
	require.NoError(t, err)
	require.Len(t, writes, 10)
}
