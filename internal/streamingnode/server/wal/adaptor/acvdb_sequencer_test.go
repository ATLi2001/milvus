package adaptor_test

import (
	"context"
	"os"
	"strconv"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/streamingnode/server/wal"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/lock"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/redo"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/replicate"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/shard"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/timetick"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/registry"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/options"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/types"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls"
	_ "github.com/milvus-io/milvus/pkg/v2/streaming/walimpls/impls/kafka"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls/impls/walimplstest"
	implsregistry "github.com/milvus-io/milvus/pkg/v2/streaming/walimpls/registry"
)

// TestWALSequencer appends inserts and packed transactions from many
// goroutines at once (ACVDB's fork): the log holds every stamped message
// in time tick order.
func TestWALSequencer(t *testing.T) {
	walimplstest.Reset()
	testWALSequencer(t, message.WALNameTest, "pchannel-sequencer")
}

// TestKafkaWALSequencer is TestWALSequencer on the Kafka WAL, against a
// broker at kafka.brokerList (localhost:9092 by default); it runs only with
// ACVDB_KAFKA_TEST set.
func TestKafkaWALSequencer(t *testing.T) {
	if os.Getenv("ACVDB_KAFKA_TEST") == "" {
		t.Skip("set ACVDB_KAFKA_TEST to run against a Kafka broker")
	}
	testWALSequencer(t, message.WALNameKafka, "acvdb-sequencer-"+strconv.Itoa(os.Getpid()))
}

func testWALSequencer(t *testing.T, walName message.WALName, pchannel string) {
	initResourceForTest(t)
	b := registry.MustGetBuilder(walName,
		redo.NewInterceptorBuilder(),
		lock.NewInterceptorBuilder(),
		replicate.NewInterceptorBuilder(),
		timetick.NewInterceptorBuilder(),
		shard.NewInterceptorBuilder(),
	)
	message.RegisterDefaultWALName(walName)
	o, err := b.Build()
	require.NoError(t, err)
	defer o.Close()
	ctx := context.Background()
	channel := types.PChannelInfo{Name: pchannel, Term: 1}
	w, err := o.Open(ctx, &wal.OpenOption{Channel: channel, DisableFlusher: true})
	require.NoError(t, err)
	defer w.Close()
	f := &testOneWALFramework{t: t}
	f.testSendCreateCollection(ctx, w)

	const appenders, each = 32, 20
	var wg sync.WaitGroup
	for a := 0; a < appenders; a++ {
		wg.Add(1)
		go func(a int) {
			defer wg.Done()
			for i := 0; i < each; i++ {
				msg := message.CreateTestEmptyInsertMesage(int64(a*each+i), nil)
				if i%2 == 1 {
					msg = newTestTxn(t, a*each+i, 1)
				}
				_, err := w.Append(ctx, msg)
				require.NoError(t, err)
			}
		}(a)
	}
	wg.Wait()

	impls, err := implsregistry.MustGetBuilder(walName).Build()
	require.NoError(t, err)
	defer impls.Close()
	ro, err := impls.Open(ctx, &walimpls.OpenOption{Channel: types.PChannelInfo{Name: channel.Name, AccessMode: types.AccessModeRO}})
	require.NoError(t, err)
	defer ro.Close()
	rs, err := ro.Read(ctx, walimpls.ReadOption{Name: "raw", DeliverPolicy: options.DeliverPolicyAll()})
	require.NoError(t, err)
	defer rs.Close()
	// Every insert, alone or in a transaction, and every other stamped
	// message, in tick order.  Time tick messages carry the last tick
	// acknowledged before them, not a stamped one.
	inserts, last := 0, uint64(0)
	for inserts < appenders*each {
		msg := <-rs.Chan()
		if msg.MessageType() == message.MessageTypeTimeTick {
			continue
		}
		require.Greater(t, msg.TimeTick(), last, "a %s out of tick order", msg.MessageType())
		last = msg.TimeTick()
		if msg.MessageType() == message.MessageTypeInsert {
			inserts++
		}
	}
}
