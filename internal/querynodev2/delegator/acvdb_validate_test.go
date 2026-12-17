package delegator

import (
	"context"
	"math"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"go.uber.org/atomic"

	"github.com/milvus-io/milvus-proto/go-api/v2/schemapb"
	"github.com/milvus-io/milvus/pkg/v2/acvdb"
	"github.com/milvus-io/milvus/pkg/v2/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v2/util/lifetime"
	"github.com/milvus-io/milvus/pkg/v2/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v2/util/syncutil"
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
	layout := func(sealed [][]int64, growing ...int64) segmentLayout {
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
		return p.layout()
	}
	first := layout([][]int64{{1, 2}, {3}}, 10, 11)
	require.True(t, sameLayout(first, first))
	// The same sealed segments on other nodes, and a new growing one.
	require.True(t, sameLayout(first, layout([][]int64{{3, 1}, {2}}, 11, 10, 12)))
	// A sealed segment released, or one loaded.
	require.False(t, sameLayout(first, layout([][]int64{{1, 2}}, 10, 11)))
	require.False(t, sameLayout(first, layout([][]int64{{1, 2}, {3, 4}}, 10, 11)))
	// A growing segment sealed and released.
	require.False(t, sameLayout(first, layout([][]int64{{1, 2}, {3}}, 11, 12)))
}

func TestValidationWaitsForActualTSafe(t *testing.T) {
	paramtable.Init()
	params := paramtable.Get()
	key := params.QueryNodeCfg.DowngradeTsafe.Key
	require.NoError(t, params.Save(key, "true"))
	t.Cleanup(func() { require.NoError(t, params.Reset(key)) })

	sd := &shardDelegator{
		tsCond:                     syncutil.NewContextCond(&sync.Mutex{}),
		latestTsafe:                atomic.NewUint64(0),
		latestRequiredMVCCTimeTick: atomic.NewUint64(0),
		catchingUpStreamingData:    atomic.NewBool(false),
	}
	sd.UpdateTSafe(9)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	require.ErrorIs(t, sd.waitValidationTSafe(ctx, 10), context.DeadlineExceeded)
	require.Zero(t, sd.GetLatestRequiredMVCCTimeTick())

	sd.UpdateTSafe(10)
	require.NoError(t, sd.waitValidationTSafe(context.Background(), 10))
	// A reached tSafe passes even once the check is canceled.
	ctx, cancel = context.WithCancel(context.Background())
	cancel()
	require.NoError(t, sd.waitValidationTSafe(ctx, 10))
	require.ErrorIs(t, sd.waitValidationTSafe(ctx, 11), context.Canceled)
}

func TestValidationGroupStop(t *testing.T) {
	t.Setenv(acvdb.ValidateEnv, "1,1")
	group := NewValidationGroup(context.Background())
	t.Cleanup(group.Stop)
	sd := &shardDelegator{
		lifetime:    lifetime.NewLifetime(lifetime.Working),
		tsCond:      syncutil.NewContextCond(&sync.Mutex{}),
		latestTsafe: atomic.NewUint64(0),
		validator:   newValidator(group),
	}
	t.Cleanup(sd.validator.cancel)
	req := &querypb.SearchRequest{}
	sd.validate(req, segmentPin{}, 1, nil, 0, true)
	require.Len(t, sd.validator.slots, 1)
	group.Stop()
	require.Empty(t, sd.validator.slots)
	sd.validate(req, segmentPin{}, 1, nil, 0, true)
	require.Empty(t, sd.validator.slots)
}
