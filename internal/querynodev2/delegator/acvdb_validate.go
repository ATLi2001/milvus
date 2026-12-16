package delegator

import (
	"context"
	"math"
	"math/rand/v2"
	"slices"
	"time"

	"github.com/cockroachdb/errors"
	"github.com/samber/lo"
	"go.uber.org/zap"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v2/schemapb"
	"github.com/milvus-io/milvus/pkg/v2/acvdb"
	"github.com/milvus-io/milvus/pkg/v2/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v2/proto/querypb"
)

// Validating approximate searches (ACVDB's fork; acvdb_approx.go): with
// acvdb.ValidateEnv set, a returned search is compared, in the
// background, with a stock search at MVCC received on the segments it
// pinned, the reference its ε bound is against.

// validateTimeout bounds a validation's wait for tsafe and its search.
const validateTimeout = time.Minute

// validator chooses the searches to validate, holding a slot for each
// open validation.
type validator struct {
	fraction float64
	slots    chan struct{}
}

// newValidator returns acvdb.Validate's validator, or nil if it is unset.
func newValidator() *validator {
	fraction, limit, ok := acvdb.Validate()
	if !ok {
		return nil
	}
	return &validator{fraction: fraction, slots: make(chan struct{}, limit)}
}

// choose reports whether to validate a search, always if it was held or
// re-snapshotted, else with probability fraction, and takes a slot for
// it.  A chosen search with no slot free counts as dropped.
func (v *validator) choose(always bool) bool {
	if v == nil || !always && rand.Float64() >= v.fraction {
		return false
	}
	select {
	case v.slots <- struct{}{}:
		return true
	default:
		acvdb.CountDropped()
		return false
	}
}

// errLayoutChanged is referenceGap's error when the pinned segments
// changed before tsafe passed received.
var errLayoutChanged = errors.New("acvdb: the pinned segments changed")

// validate validates a returned search in the background if the validator
// chooses it.  It copies the request and results, which the caller goes
// on to use.
func (sd *shardDelegator) validate(req *querypb.SearchRequest, pin segmentPin, received uint64,
	results []*internalpb.SearchResults, epsilon float64, always bool,
) {
	if !sd.validator.choose(always) {
		return
	}
	req = proto.Clone(req).(*querypb.SearchRequest)
	results = lo.Map(results, func(r *internalpb.SearchResults, _ int) *internalpb.SearchResults {
		return proto.Clone(r).(*internalpb.SearchResults)
	})
	go func() {
		defer func() { <-sd.validator.slots }()
		ctx, cancel := context.WithTimeout(context.Background(), validateTimeout)
		defer cancel()
		gap, over, err := sd.referenceGap(ctx, req, pin, received, results, epsilon)
		if errors.Is(err, errLayoutChanged) {
			acvdb.CountChanged()
			return
		}
		if err != nil {
			sd.getLogger(ctx).Warn("acvdb: validating an approximate search", zap.Error(err))
			acvdb.CountDropped()
			return
		}
		acvdb.CountValidation(gap, over)
	}()
}

// referenceGap waits for tsafe to pass received and returns scoreGap
// between the search's results and a stock search at MVCC received.
// That search runs on the segments pinned now, if they are pin's sealed
// segments and its growing ones and newer: deletes go only to segments in
// the distribution, so a segment in pin removed since may have missed
// some up to received, and a growing segment created since and already
// sealed would have rows up to received in no searched segment.
func (sd *shardDelegator) referenceGap(ctx context.Context, req *querypb.SearchRequest, pin segmentPin, received uint64,
	results []*internalpb.SearchResults, epsilon float64,
) (float64, bool, error) {
	metricType, nq, k := req.GetReq().GetMetricType(), req.GetReq().GetNq(), req.GetReq().GetTopk()
	_, approx, err := mergeResults(ctx, results, metricType, nq, k)
	if err != nil {
		return 0, false, err
	}
	if err := sd.waitApplied(ctx, received); err != nil {
		return 0, false, err
	}
	now, err := sd.pinReadable(req.GetReq().GetPartitionIDs())
	if err != nil {
		return 0, false, err
	}
	defer sd.distribution.Unpin(now.version)
	if !sameLayout(pin, now) {
		return 0, false, errLayoutChanged
	}
	req.Req.MvccTimestamp = received
	reference, err := sd.search(ctx, req, now.sealed, now.growing, now.sealedRowCount)
	if err != nil {
		return 0, false, err
	}
	_, data, err := mergeResults(ctx, reference, metricType, nq, k)
	if err != nil {
		return 0, false, err
	}
	gap, over := scoreGap(approx, data, epsilon)
	return gap, over, nil
}

// sameLayout reports whether now has the sealed segments pin has and no
// others, and every growing segment pin has.
func sameLayout(pin, now segmentPin) bool {
	sealed := func(items []SnapshotItem) []int64 {
		var ids []int64
		for _, item := range items {
			for _, s := range item.Segments {
				ids = append(ids, s.SegmentID)
			}
		}
		slices.Sort(ids)
		return ids
	}
	growing := func(entries []SegmentEntry) []int64 {
		return lo.Map(entries, func(s SegmentEntry, _ int) int64 { return s.SegmentID })
	}
	return slices.Equal(sealed(pin.sealed), sealed(now.sealed)) && lo.Every(growing(now.growing), growing(pin.growing))
}

// scoreSlack is how far, relative to a score, float32 rounding may move it:
// the approximate result's sealed pending keys are scored in Go and the
// reference's in segcore, which sum in different orders.
const scoreSlack = 1e-5

// scoreGap returns the largest gap between two results' i-th scores, per
// query, +Inf if a query's counts differ, and whether a gap is over ε
// past scoreSlack.
func scoreGap(a, b *schemapb.SearchResultData, epsilon float64) (gap float64, over bool) {
	if !slices.Equal(a.GetTopks(), b.GetTopks()) || len(a.GetScores()) != len(b.GetScores()) {
		return math.Inf(1), true
	}
	for i, x := range a.GetScores() {
		x, y := float64(x), float64(b.GetScores()[i])
		d := math.Abs(x - y)
		gap = max(gap, d)
		over = over || d > epsilon+scoreSlack*max(1, math.Abs(x), math.Abs(y))
	}
	return gap, over
}
