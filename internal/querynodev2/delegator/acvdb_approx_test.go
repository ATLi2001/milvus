package delegator

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v2/acvdb"
)

func TestPendingAfter(t *testing.T) {
	writes := []acvdb.Write{{Tick: 10}, {Tick: 20}, {Tick: 30}}
	require.Len(t, pendingAfter(writes, 0), 3)
	require.Equal(t, []acvdb.Write{{Tick: 30}}, pendingAfter(writes, 20))
	require.Equal(t, []acvdb.Write{{Tick: 30}}, pendingAfter(writes, 25))
	require.Empty(t, pendingAfter(writes, 30))
}

func TestSealedWait(t *testing.T) {
	newest := map[int64]uint64{1: 10, 2: 25, 3: 40}
	newestRow := func(id int64) (uint64, bool) {
		ts, ok := newest[id]
		return ts, ok
	}
	pinned := func(ids ...int64) []SnapshotItem {
		var entries []SegmentEntry
		for _, id := range ids {
			entries = append(entries, SegmentEntry{SegmentID: id})
		}
		return []SnapshotItem{{Segments: entries}}
	}
	require.Zero(t, sealedWait(nil, newestRow, 20, 30))
	require.Zero(t, sealedWait(pinned(1), newestRow, 20, 30))
	require.Equal(t, uint64(25), sealedWait(pinned(1, 2), newestRow, 20, 30))
	// Rows past the newest pending write need only wait for it.
	require.Equal(t, uint64(30), sealedWait(pinned(1, 3), newestRow, 20, 30))
	require.Zero(t, sealedWait(pinned(3), newestRow, 30, 30))
	// A segment with no recorded rows waits for every pending write.
	require.Equal(t, uint64(30), sealedWait(pinned(1, 4), newestRow, 20, 30))
}
