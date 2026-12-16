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
