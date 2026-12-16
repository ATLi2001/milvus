package acvdb

import (
	"context"
	"fmt"
	"math"
	"os"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"github.com/twmb/franz-go/pkg/kgo"
	"github.com/twmb/franz-go/pkg/kmsg"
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
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	// Force segment rolls well below fetchMaxBytes.
	client, err := kgo.NewClient(kgo.SeedBrokers(os.Getenv(LocalKafkaEnv)))
	require.NoError(t, err)
	defer client.Close()
	create := kmsg.NewPtrCreateTopicsRequest()
	create.Topics = []kmsg.CreateTopicsRequestTopic{{
		Topic: pchannel, NumPartitions: 1, ReplicationFactor: 1,
		Configs: []kmsg.CreateTopicsRequestTopicConfig{{Name: "segment.bytes", Value: kmsg.StringPtr("1024")}},
	}}
	created, err := create.RequestWith(ctx, client)
	require.NoError(t, err)
	require.Len(t, created.Topics, 1)
	require.Zero(t, created.Topics[0].ErrorCode)
	w, err := o.Open(ctx, &walimpls.OpenOption{Channel: types.PChannelInfo{Name: pchannel, AccessMode: types.AccessModeRW}})
	require.NoError(t, err)
	defer w.Close()
	appendAt := func(tick uint64, vchannel string, pk int64) {
		msg := newInsert(t, vchannel, pk).WithTimeTick(tick).WithLastConfirmedUseMessageID()
		_, err := w.Append(ctx, msg)
		require.NoError(t, err)
	}
	// Fill several segments before starting the reader. These writes belong
	// to an unwatched channel and precede the first watched write.
	for i := range 32 {
		appendAt(1, pchannel+"_3v0", int64(i))
	}
	appendAt(5, vchannel, 1)

	reader := &sideReader{client: client, broker: os.Getenv(LocalKafkaEnv), topic: pchannel}
	topicID, broker, err := reader.metadata(ctx)
	require.NoError(t, err)
	next, complete, err := reader.fetch(ctx, broker, topicID, 0)
	require.NoError(t, err)
	require.Positive(t, next)
	require.Less(t, next, int64(33))
	require.False(t, complete)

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

func TestSnapshotWaitsForReplay(t *testing.T) {
	const topic = "snapshot-replay"
	vchannel := topic + "_1v0"
	tsafe := func() uint64 { return 0 }
	r := &sideReader{
		vchans:   map[string]*watched{vchannel: {log: newPendingLog(testPK), tsafe: tsafe}},
		sent:     1,
		caughtUp: 1,
		done:     make(chan struct{}),
		wake:     make(chan struct{}, 1),
	}
	readersMu.Lock()
	readers[topic] = r
	readersMu.Unlock()
	t.Cleanup(func() {
		readersMu.Lock()
		delete(readers, topic)
		readersMu.Unlock()
	})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	type snapshot struct {
		writes   []Write
		received uint64
		err      error
	}
	result := make(chan snapshot, 1)
	go func() {
		writes, received, err := Snapshot(ctx, vchannel, 0)
		result <- snapshot{writes, received, err}
	}()
	select {
	case <-r.wake:
	case <-ctx.Done():
		t.Fatal("snapshot did not request a fetch")
	}
	r.mu.Lock()
	r.sent++
	r.mu.Unlock()
	t.Setenv(LocalKafkaEnv, "unused:9092")
	require.NoError(t, Watch(topic+"_2v0", testPK, tsafe))
	r.markCaughtUp(2) // The fetch sent before Watch completes.
	require.Zero(t, r.caughtUp)

	r.mu.Lock()
	r.restart = false
	r.sent++
	r.received = 7
	r.vchans[vchannel].log.push(Write{Tick: 7})
	r.mu.Unlock()
	r.markCaughtUp(3)
	got := <-result
	require.NoError(t, got.err)
	require.Equal(t, uint64(7), got.received)
	require.Equal(t, []Write{{Tick: 7}}, got.writes)
}

func TestValidate(t *testing.T) {
	_, _, ok := Validate()
	require.False(t, ok)
	t.Setenv(ValidateEnv, "0.05,16")
	fraction, limit, ok := Validate()
	require.True(t, ok)
	require.Equal(t, 0.05, fraction)
	require.Equal(t, 16, limit)
	for _, s := range []string{"0.05", "1.5,16", "-0.1,16", "NaN,16", "0.05,0", "0.05,x"} {
		t.Setenv(ValidateEnv, s)
		require.Panics(t, func() { Validate() }, s)
	}
}

func TestCountValidation(t *testing.T) {
	CountValidation(0.02, false)
	CountValidation(0.01, false)
	require.Equal(t, 0.02, maxGap.Load())
	CountValidation(math.Inf(1), true)
	require.Equal(t, math.Inf(1), maxGap.Load())
	require.Equal(t, uint64(3), validated.Load())
	require.Equal(t, uint64(1), overEps.Load())
}
