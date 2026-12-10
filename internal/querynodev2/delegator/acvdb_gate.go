package delegator

import (
	"context"
	"encoding/binary"
	"math"
	"sort"
	"strings"

	"github.com/cockroachdb/errors"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v2/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v2/schemapb"
	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/internal/util/reduce"
	"github.com/milvus-io/milvus/pkg/v2/acvdb"
	"github.com/milvus-io/milvus/pkg/v2/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v2/util/merr"
	"github.com/milvus-io/milvus/pkg/v2/util/metric"
)

// The post-search gate of approximate searches (ACVDB's fork;
// acvdb_approx.go).  Scores here are Milvus's internal ones, higher is
// better for every metric (L2's is the negated squared distance), so an
// absent key scores -Inf.

var absent = float32(math.Inf(-1))

// scorer scores a query against a vector under a metric.
type scorer func(q, x []float32) float32

// scorerFor returns metricType's scorer, or an error for a metric the gate
// can't score.
func scorerFor(metricType string) (scorer, error) {
	switch strings.ToUpper(metricType) {
	case metric.L2:
		return func(q, x []float32) float32 {
			var d float32
			for i := range q {
				d += (q[i] - x[i]) * (q[i] - x[i])
			}
			return -d
		}, nil
	case metric.IP:
		return dot, nil
	case metric.COSINE:
		return func(q, x []float32) float32 {
			n := float32(math.Sqrt(float64(dot(q, q)) * float64(dot(x, x))))
			if n == 0 {
				return 0
			}
			return dot(q, x) / n
		}, nil
	}
	return nil, errors.Newf("approximate searches can't score metric %q", metricType)
}

func dot(q, x []float32) float32 {
	var s float32
	for i := range q {
		s += q[i] * x[i]
	}
	return s
}

// queryVectors decodes a search's nq float query vectors.
func queryVectors(placeholderGroup []byte, nq int64) ([][]float32, error) {
	var group commonpb.PlaceholderGroup
	if err := proto.Unmarshal(placeholderGroup, &group); err != nil {
		return nil, err
	}
	if len(group.GetPlaceholders()) != 1 || group.GetPlaceholders()[0].GetType() != commonpb.PlaceholderType_FloatVector {
		return nil, errors.New("approximate searches take float vectors only")
	}
	values := group.GetPlaceholders()[0].GetValues()
	if int64(len(values)) != nq {
		return nil, errors.Newf("%d query vectors for nq %d", len(values), nq)
	}
	queries := make([][]float32, nq)
	for i, v := range values {
		queries[i] = make([]float32, len(v)/4)
		for j := range queries[i] {
			queries[i][j] = math.Float32frombits(binary.LittleEndian.Uint32(v[4*j:]))
		}
	}
	return queries, nil
}

// pendingKeys returns the keys the pending writes touch, ascending.
func pendingKeys(pending []acvdb.Write) []int64 {
	seen := make(map[int64]bool)
	var keys []int64
	for _, w := range pending {
		for _, v := range w.Versions {
			if !seen[v.PK] {
				seen[v.PK] = true
				keys = append(keys, v.PK)
			}
		}
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
	return keys
}

// appliedResult scores the hidden keys at their applied vectors (those
// that exist at the search's MVCC timestamp), as one more search result
// of each query's top k, to merge with the index's.
func appliedResult(queries [][]float32, k int64, keys []int64, applied map[int64][]float32, score scorer) *schemapb.SearchResultData {
	data := &schemapb.SearchResultData{
		NumQueries: int64(len(queries)),
		TopK:       k,
		Topks:      make([]int64, len(queries)),
	}
	var ids []int64
	type hit struct {
		pk    int64
		score float32
	}
	for qi, q := range queries {
		var hits []hit
		for _, pk := range keys {
			if x, ok := applied[pk]; ok && len(x) == len(q) {
				hits = append(hits, hit{pk, score(q, x)})
			}
		}
		sort.Slice(hits, func(i, j int) bool {
			if hits[i].score != hits[j].score {
				return hits[i].score > hits[j].score
			}
			return hits[i].pk < hits[j].pk
		})
		if int64(len(hits)) > k {
			hits = hits[:k]
		}
		for _, h := range hits {
			ids = append(ids, h.pk)
			data.Scores = append(data.Scores, h.score)
		}
		data.Topks[qi] = int64(len(hits))
	}
	data.Ids = &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: ids}}}
	return data
}

// gateFailure checks a merged result against the pending writes, and
// returns 0 if it is within ε of the search at received, or else the
// newest tick among the failing keys' writes, to wait for.  For each
// query, τ is its k-th score (-Inf below k results).  A pending key is
// relevant if its applied score or any pending version's is at least τ,
// or the result returned it; the search fails if a relevant key has a
// pending version whose score differs from the applied one by more than
// ε (a version absent on one side only differs by +Inf).  everyKey makes
// every key relevant, as if τ were -Inf.
func gateFailure(merged *schemapb.SearchResultData, queries [][]float32, k int64, keys []int64,
	applied map[int64][]float32, pending []acvdb.Write, field int64, score scorer, epsilon float64, everyKey bool,
) uint64 {
	type version struct {
		vector []float32 // nil: deleted
		tick   uint64
	}
	versions := make(map[int64][]version)
	for _, w := range pending {
		for _, v := range w.Versions {
			var x []float32
			if v.Vectors != nil {
				if x = v.Vectors[field]; x == nil {
					// An insert without the searched field: unknown.
					return w.Tick
				}
			}
			versions[v.PK] = append(versions[v.PK], version{x, w.Tick})
		}
	}
	scoreOf := func(q, x []float32) float32 {
		if x == nil || len(x) != len(q) {
			return absent
		}
		return score(q, x)
	}

	ids := merged.GetIds().GetIntId().GetData()
	var fail uint64
	offset := int64(0)
	for qi, q := range queries {
		n := int64(0)
		if qi < len(merged.GetTopks()) {
			n = merged.GetTopks()[qi]
		}
		tau := absent
		if n >= k && !everyKey {
			tau = merged.GetScores()[offset+k-1]
		}
		returned := make(map[int64]bool, n)
		for _, id := range ids[offset : offset+n] {
			returned[id] = true
		}
		offset += n
		for _, pk := range keys {
			a := scoreOf(q, applied[pk])
			relevant := returned[pk] || a >= tau
			bs := make([]float32, len(versions[pk]))
			for i, v := range versions[pk] {
				bs[i] = scoreOf(q, v.vector)
				relevant = relevant || bs[i] >= tau
			}
			if !relevant {
				continue
			}
			for _, b := range bs {
				if !within(a, b, epsilon) {
					fail = max(fail, versions[pk][len(versions[pk])-1].tick)
					break
				}
			}
		}
	}
	return fail
}

func within(a, b float32, epsilon float64) bool {
	if a == absent || b == absent {
		return a == b
	}
	return math.Abs(float64(a)-float64(b)) <= epsilon
}

// appliedResults wraps appliedResult's data as a worker's search result.
// The reducer reads every result's cost.
func appliedResults(metricType string, data *schemapb.SearchResultData) *internalpb.SearchResults {
	return &internalpb.SearchResults{
		Status:          merr.Success(),
		MetricType:      metricType,
		NumQueries:      data.GetNumQueries(),
		TopK:            data.GetTopK(),
		ResultData:      data,
		CostAggregation: &internalpb.CostAggregation{},
	}
}

// mergeResults reduces the index's results and appliedResults' into one,
// returning it both as sent and decoded.
func mergeResults(ctx context.Context, results []*internalpb.SearchResults, metricType string, nq, k int64) (*internalpb.SearchResults, *schemapb.SearchResultData, error) {
	merged, err := segments.ReduceSearchResults(ctx, results,
		reduce.NewReduceSearchResultInfo(nq, k).WithMetricType(metricType))
	if err != nil {
		return nil, nil, err
	}
	decoded, err := segments.DecodeSearchResults(ctx, []*internalpb.SearchResults{merged})
	if err != nil {
		return nil, nil, err
	}
	if len(decoded) == 0 {
		return merged, &schemapb.SearchResultData{}, nil
	}
	return merged, decoded[0], nil
}
