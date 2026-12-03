package acvdb

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/metadata"
)

// traceTo turns tracing on for one test, as node 2, writing to a new file
// whose contents it returns through the function it gives back.
func traceTo(t *testing.T) func() string {
	path := filepath.Join(t.TempDir(), "r2.csv")
	f, err := os.Create(path)
	require.NoError(t, err)
	trace, node = f, 2
	t.Cleanup(func() { trace, node = nil, 0; f.Close() })
	return func() string {
		b, err := os.ReadFile(path)
		require.NoError(t, err)
		return string(b)
	}
}

func marked(client, reqs string) context.Context {
	return metadata.NewIncomingContext(context.Background(), metadata.Pairs(ClientKey, client, ReqKey, reqs))
}

func TestLogWritesOneLinePerRequestId(t *testing.T) {
	contents := traceTo(t)
	LogWrites(marked("7", "10,11"), "upsert", 455)
	LogWrites(marked("7", "12"), "delete", 456)
	assert.Equal(t, "upsert,7,10,2,455,,,0\nupsert,7,11,2,455,,,0\ndelete,7,12,2,456,,,0\n", contents())
}

func TestLogRead(t *testing.T) {
	contents := traceTo(t)
	LogRead(marked("3", "9"), "search", 100, 120)
	LogRead(marked("3", "9,10"), "get", 100, 120) // a read has one id
	assert.Equal(t, "search,3,9,2,,100,120,\n", contents())
}

func TestUnmarkedOrMalformedGoUntraced(t *testing.T) {
	contents := traceTo(t)
	LogWrites(context.Background(), "upsert", 1)
	LogWrites(marked("x", "1"), "upsert", 1)
	LogWrites(marked("1", "1,"), "upsert", 1)
	LogWrites(marked("4294967296", "1"), "upsert", 1) // client ids are 32-bit
	assert.Equal(t, "", contents())
}

func TestOffWithoutTrace(t *testing.T) {
	LogWrites(marked("1", "1"), "upsert", 1) // must not touch a nil file
	NoteReceived("v-off", 5)
	assert.Equal(t, uint64(0), Received("v-off"))
}

func TestForwardCopiesIdsToOutgoing(t *testing.T) {
	out, ok := metadata.FromOutgoingContext(Forward(marked("5", "1,2")))
	require.True(t, ok)
	assert.Equal(t, []string{"5"}, out.Get(ClientKey))
	assert.Equal(t, []string{"1,2"}, out.Get(ReqKey))
	_, ok = metadata.FromOutgoingContext(Forward(context.Background()))
	assert.False(t, ok)
}

func TestReceivedOnlyGrows(t *testing.T) {
	traceTo(t)
	NoteReceived("v", 10)
	NoteReceived("v", 8)
	assert.Equal(t, uint64(10), Received("v"))
	NoteReceived("v", 12)
	assert.Equal(t, uint64(12), Received("v"))
	assert.Equal(t, uint64(0), Received("other"))
}

func TestPreferLocal(t *testing.T) {
	addr := func(a string) string { return a }
	nodes := map[int64]string{1: "10.0.0.1:22222", 2: "10.0.0.2:22222", 3: "10.0.0.2:21125"}
	assert.Equal(t, map[int64]string{2: "10.0.0.2:22222", 3: "10.0.0.2:21125"}, PreferLocal(nodes, addr, "10.0.0.2"))
	// None on this host, or an address without a port: all of them.
	assert.Equal(t, nodes, PreferLocal(nodes, addr, "10.0.0.9"))
	assert.Equal(t, map[int64]string{1: "10.0.0.1"}, PreferLocal(map[int64]string{1: "10.0.0.1"}, addr, "10.0.0.1"))
}
