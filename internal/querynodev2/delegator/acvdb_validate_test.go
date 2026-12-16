package delegator

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v2/schemapb"
)

func TestScoreGap(t *testing.T) {
	result := func(topks []int64, scores ...float32) *schemapb.SearchResultData {
		return &schemapb.SearchResultData{Topks: topks, Scores: scores}
	}
	a := result([]int64{2, 1}, 0.9, 0.5, 0.7)
	gap, over := scoreGap(a, a, 0)
	require.Zero(t, gap)
	require.False(t, over)

	gap, over = scoreGap(a, result([]int64{2, 1}, 0.9, 0.45, 0.72), 0.05)
	require.InDelta(t, 0.05, gap, 1e-6)
	require.False(t, over)
	_, over = scoreGap(a, result([]int64{2, 1}, 0.9, 0.44, 0.7), 0.05)
	require.True(t, over)

	// Rounding past ε, relative to the scores, isn't over.
	_, over = scoreGap(result([]int64{1}, -1000), result([]int64{1}, -1000.005), 0)
	require.False(t, over)
	_, over = scoreGap(result([]int64{1}, -1000), result([]int64{1}, -1000.02), 0)
	require.True(t, over)

	// A query with fewer results differs by +Inf.
	gap, over = scoreGap(a, result([]int64{1, 2}, 0.9, 0.7, 0.5), 1)
	require.Equal(t, math.Inf(1), gap)
	require.True(t, over)
}

func TestValidateChoice(t *testing.T) {
	var off *validator
	require.False(t, off.choose(true))

	v := &validator{fraction: 0, slots: make(chan struct{}, 2)}
	require.False(t, v.choose(false))
	// Held or re-snapshotted searches are chosen while slots are free.
	require.True(t, v.choose(true))
	require.True(t, v.choose(true))
	require.False(t, v.choose(true))
	<-v.slots
	require.True(t, v.choose(true))

	v = &validator{fraction: 1, slots: make(chan struct{}, 1)}
	require.True(t, v.choose(false))
}

func TestValidateLayout(t *testing.T) {
	pin := func(sealed [][]int64, growing ...int64) segmentPin {
		var p segmentPin
		for node, ids := range sealed {
			item := SnapshotItem{NodeID: int64(node)}
			for _, id := range ids {
				item.Segments = append(item.Segments, SegmentEntry{SegmentID: id})
			}
			p.sealed = append(p.sealed, item)
		}
		for _, id := range growing {
			p.growing = append(p.growing, SegmentEntry{SegmentID: id})
		}
		return p
	}
	first := pin([][]int64{{1, 2}, {3}}, 10, 11)
	require.True(t, sameLayout(first, first))
	// The same sealed segments on other nodes, and a new growing one.
	require.True(t, sameLayout(first, pin([][]int64{{3, 1}, {2}}, 11, 10, 12)))
	// A sealed segment released, or one loaded.
	require.False(t, sameLayout(first, pin([][]int64{{1, 2}}, 10, 11)))
	require.False(t, sameLayout(first, pin([][]int64{{1, 2}, {3, 4}}, 10, 11)))
	// A growing segment sealed and released.
	require.False(t, sameLayout(first, pin([][]int64{{1, 2}, {3}}, 11, 12)))
}
