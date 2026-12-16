package delegator

import (
	"context"
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v2/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v2/schemapb"
	"github.com/milvus-io/milvus/internal/mocks/util/mock_segcore"
	"github.com/milvus-io/milvus/internal/parser/planparserv2"
	"github.com/milvus-io/milvus/pkg/v2/acvdb"
	"github.com/milvus-io/milvus/pkg/v2/common"
	"github.com/milvus-io/milvus/pkg/v2/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v2/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v2/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v2/util/metric"
	"github.com/milvus-io/milvus/pkg/v2/util/typeutil"
)

const gateField = 101

func upsert(tick uint64, pk int64, x ...float32) acvdb.Write {
	return acvdb.Write{Tick: tick, Versions: []acvdb.Version{{PK: pk, Vectors: map[int64][]float32{gateField: x}}}}
}

func remove(tick uint64, pk int64) acvdb.Write {
	return acvdb.Write{Tick: tick, Versions: []acvdb.Version{{PK: pk}}}
}

func TestScorers(t *testing.T) {
	q, x := []float32{1, 0}, []float32{0.6, 0.8}
	l2, err := scorerFor("L2")
	require.NoError(t, err)
	require.InDelta(t, -0.8, l2(q, x), 1e-6) // 0.16 + 0.64, negated
	ip, err := scorerFor("ip")
	require.NoError(t, err)
	require.InDelta(t, 0.6, ip(q, x), 1e-6)
	cosine, err := scorerFor(metric.COSINE)
	require.NoError(t, err)
	require.InDelta(t, 0.6, cosine(q, []float32{3, 4}), 1e-6)
	_, err = scorerFor(metric.HAMMING)
	require.Error(t, err)
}

func TestQueryVectors(t *testing.T) {
	value := make([]byte, 8)
	binary.LittleEndian.PutUint32(value, math.Float32bits(1.5))
	binary.LittleEndian.PutUint32(value[4:], math.Float32bits(-2))
	group, err := proto.Marshal(&commonpb.PlaceholderGroup{Placeholders: []*commonpb.PlaceholderValue{
		{Tag: "$0", Type: commonpb.PlaceholderType_FloatVector, Values: [][]byte{value}},
	}})
	require.NoError(t, err)
	queries, err := queryVectors(group, 1)
	require.NoError(t, err)
	require.Equal(t, [][]float32{{1.5, -2}}, queries)
	_, err = queryVectors(group, 2)
	require.Error(t, err)
}

func TestAppliedResult(t *testing.T) {
	// Key 4 doesn't exist at the search's timestamp.
	applied := []map[int64]float32{{1: 0.9, 2: 0.1, 3: 0.5}, {1: 0.1, 2: 0.9, 3: 0.5}}
	data := appliedResult(2, []int64{1, 2, 3, 4}, applied)
	require.Equal(t, int64(2), data.GetNumQueries())
	require.Equal(t, []int64{2, 2}, data.GetTopks())
	require.Equal(t, []int64{1, 3, 2, 3}, data.GetIds().GetIntId().GetData())
	require.Equal(t, []float32{0.9, 0.5, 0.9, 0.5}, data.GetScores())
	// Only the hidden keys count, and ties go to the lower key.
	data = appliedResult(2, []int64{2, 3, 5}, []map[int64]float32{{1: 0.9, 2: 0.5, 3: 0.7, 5: 0.7}})
	require.Equal(t, []int64{3, 5}, data.GetIds().GetIntId().GetData())
}

func TestMergeResults(t *testing.T) {
	index := appliedResult(2, []int64{5, 6}, []map[int64]float32{{5: 0.7, 6: 0.2}})
	hidden := appliedResult(2, []int64{1}, []map[int64]float32{{1: 0.9}})
	merged, data, err := mergeResults(context.Background(), []*internalpb.SearchResults{
		appliedResults(metric.IP, index), appliedResults(metric.IP, hidden),
	}, metric.IP, 1, 2)
	require.NoError(t, err)
	require.NotNil(t, merged.GetCostAggregation())
	require.Equal(t, []int64{1, 5}, data.GetIds().GetIntId().GetData())
	require.InDeltaSlice(t, []float32{0.9, 0.7}, data.GetScores(), 1e-6)
}

// result is a merged result for one query: ids at scores, best first.
func result(ids []int64, scores []float32) *schemapb.SearchResultData {
	return &schemapb.SearchResultData{
		NumQueries: 1,
		Topks:      []int64{int64(len(ids))},
		Ids:        &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: ids}}},
		Scores:     scores,
	}
}

func TestGateFailure(t *testing.T) {
	ip, _ := scorerFor(metric.IP)
	q := [][]float32{{1, 0}}
	// The top 2 scored 0.9 and 0.8, so τ = 0.8.
	merged := result([]int64{10, 11}, []float32{0.9, 0.8})
	// Key 1 scores 0.85 at its applied version, key 2 0.1; key 3 is absent.
	applied := []map[int64]float32{{1: 0.85, 2: 0.1}}
	check := func(pending []acvdb.Write, epsilon float64) uint64 {
		return gateFailure(merged, q, 2, pendingKeys(pending), applied, pending, gateField, ip, epsilon)
	}

	// A relevant key (applied 0.85 ≥ τ) moving by 0.05.
	require.Zero(t, check([]acvdb.Write{upsert(5, 1, 0.9, 0)}, 0.1))
	require.Equal(t, uint64(5), check([]acvdb.Write{upsert(5, 1, 0.9, 0)}, 0.01))
	// Every pending version counts, and a failure waits for the key's
	// newest write.
	require.Equal(t, uint64(7), check([]acvdb.Write{upsert(5, 1, 0.2, 0), upsert(7, 1, 0.85, 0)}, 0.1))
	// An irrelevant key (0.1 and 0.5, both under τ) may move any amount.
	require.Zero(t, check([]acvdb.Write{upsert(5, 2, 0.5, 0)}, 0.01))
	// ...unless a version reaches τ.
	require.Equal(t, uint64(5), check([]acvdb.Write{upsert(5, 2, 0.95, 0)}, 0.01))
	// A pending insert near the top (absent here) and a pending delete of a
	// relevant key fail at any ε; a far insert or a delete of an
	// irrelevant key passes.
	require.Equal(t, uint64(5), check([]acvdb.Write{upsert(5, 3, 0.95, 0)}, 1))
	require.Equal(t, uint64(5), check([]acvdb.Write{remove(5, 1)}, 1))
	require.Zero(t, check([]acvdb.Write{upsert(5, 3, 0.1, 0)}, 0.01))
	require.Zero(t, check([]acvdb.Write{remove(5, 2)}, 0.01))
	// A key inserted and deleted again, absent on both sides, is no change.
	require.Zero(t, check([]acvdb.Write{remove(5, 3)}, 0))
	// A returned key is relevant whatever its scores.
	merged = result([]int64{10, 2}, []float32{0.9, 0.8})
	require.Equal(t, uint64(5), check([]acvdb.Write{upsert(5, 2, 0.5, 0)}, 0.01))
	// Below k results, τ is -Inf: every key is relevant.
	merged = result([]int64{10}, []float32{0.9})
	require.Equal(t, uint64(5), check([]acvdb.Write{upsert(5, 2, 0.5, 0)}, 0.01))
	// An insert without the searched field can't be scored.
	pending := []acvdb.Write{{Tick: 9, Versions: []acvdb.Version{{PK: 2, Vectors: map[int64][]float32{}}}}}
	require.Equal(t, uint64(9), check(pending, 1))

	// Each query has its own applied scores: key 1 is relevant to the
	// second query only, where it moves by 0.05.
	two := &schemapb.SearchResultData{
		NumQueries: 2,
		Topks:      []int64{2, 2},
		Ids:        &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: []int64{10, 11, 10, 11}}}},
		Scores:     []float32{0.9, 0.8, 0.9, 0.8},
	}
	queries := [][]float32{{0, 1}, {1, 0}}
	pending = []acvdb.Write{upsert(5, 1, 0.9, 0)}
	require.Equal(t, uint64(5), gateFailure(two, queries, 2, []int64{1}, []map[int64]float32{{1: 0}, {1: 0.85}}, pending, gateField, ip, 0.01))
	require.Zero(t, gateFailure(two, queries, 2, []int64{1}, []map[int64]float32{{1: 0}, {1: 0.9}}, pending, gateField, ip, 0.01))
}

func TestHideKeys(t *testing.T) {
	schema := mock_segcore.GenTestCollectionSchema("acvdb-hide", schemapb.DataType_Int64, true)
	helper, err := typeutil.CreateSchemaHelper(schema)
	require.NoError(t, err)
	pk, err := typeutil.GetPrimaryFieldSchema(schema)
	require.NoError(t, err)
	plan, err := planparserv2.CreateSearchPlan(helper, "", "floatVectorField", &planpb.QueryInfo{Topk: 10, MetricType: metric.L2}, nil, nil)
	require.NoError(t, err)
	blob, err := proto.Marshal(plan)
	require.NoError(t, err)
	req := &internalpb.SearchRequest{SerializedExprPlan: blob, MetricType: metric.L2}
	require.NoError(t, approxSearchable(req))
	req.IgnoreGrowing = true
	require.ErrorContains(t, approxSearchable(req), "growing segments")
	req.IgnoreGrowing = false

	// The plans built directly are the parser's, which sorts the keys.
	parsed, err := planparserv2.CreateRetrievePlan(helper, pk.GetName()+" in [3,-5]", nil)
	require.NoError(t, err)
	require.True(t, proto.Equal(parsed.GetQuery().GetPredicates(), keysIn(pk, []int64{-5, 3})))
	_, err = splitPendingSearch(&querypb.SearchRequest{Req: req}, keysIn(pk, []int64{-5, 3}), 2)
	require.NoError(t, err)
	require.Equal(t, common.PkFilterNoPkFilter, req.GetPkFilter())
	var hidden planpb.PlanNode
	require.NoError(t, proto.Unmarshal(req.GetSerializedExprPlan(), &hidden))
	parsed, err = planparserv2.CreateRetrievePlan(helper, pk.GetName()+" not in [3,-5]", nil)
	require.NoError(t, err)
	require.True(t, proto.Equal(parsed.GetQuery().GetPredicates(), hidden.GetVectorAnns().GetPredicates()))

	// Approximate searches refuse a filter (the hidden plan has one now),
	// hybrid searches and metrics the gate can't score.
	require.Error(t, approxSearchable(req))
	require.Error(t, approxSearchable(&internalpb.SearchRequest{SerializedExprPlan: blob, MetricType: metric.L2, IsAdvanced: true}))
	require.Error(t, approxSearchable(&internalpb.SearchRequest{SerializedExprPlan: blob, MetricType: metric.HAMMING}))
}
