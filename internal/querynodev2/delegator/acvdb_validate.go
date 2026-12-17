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
	"github.com/milvus-io/milvus/pkg/v2/util/lifetime"
)

// Validating approximate searches (ACVDB's fork; acvdb_approx.go): with
// acvdb.ValidateEnv set, a returned search is compared, in the
// background, with a stock search at MVCC received on the segments it
// pinned, the reference its ε bound is against.

// validateTimeout bounds a validation's wait for tsafe and its search.
const validateTimeout = time.Minute

// ValidationGroup lets a query node drain its validation checks before
// waiting for shard migration during shutdown.
type ValidationGroup struct {
	ctx      context.Context
	cancel   context.CancelFunc
	lifetime lifetime.Lifetime[lifetime.State]
}

func NewValidationGroup(ctx context.Context) *ValidationGroup {
	ctx, cancel := context.WithCancel(ctx)
	return &ValidationGroup{ctx: ctx, cancel: cancel, lifetime: lifetime.NewLifetime(lifetime.Working)}
}

func (g *ValidationGroup) Stop() {
	g.lifetime.SetState(lifetime.Stopped)
	g.cancel()
	g.lifetime.Wait()
}

// validator chooses the searches to validate, holding a slot for each
// open validation.
type validator struct {
	fraction float64
	slots    chan struct{}
	group    *ValidationGroup
	ctx      context.Context
	cancel   context.CancelFunc
}

// newValidator returns acvdb.Validate's validator, or nil if it is unset.
func newValidator(group *ValidationGroup) *validator {
	fraction, limit, ok := acvdb.Validate()
	if !ok {
		return nil
	}
	if group == nil {
		group = NewValidationGroup(context.Background())
	}
	ctx, cancel := context.WithCancel(group.ctx)
	return &validator{fraction: fraction, slots: make(chan struct{}, limit), group: group, ctx: ctx, cancel: cancel}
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

// errLayoutChanged is referenceGap's error when the reference pin has
// a different layout.
var errLayoutChanged = errors.New("acvdb: the pinned segments changed")

// validate validates a returned search in the background if the validator
// chooses it.  It copies the request and results, which the caller goes
// on to use.
func (sd *shardDelegator) validate(req *querypb.SearchRequest, pin segmentPin, received uint64,
	results []*internalpb.SearchResults, epsilon float64, always bool,
) {
	v := sd.validator
	if v == nil || v.group.lifetime.Add(sd.IsWorking) != nil {
		return
	}
	if !v.choose(always) {
		v.group.lifetime.Done()
		return
	}
	if err := sd.lifetime.Add(sd.IsWorking); err != nil {
		<-v.slots
		acvdb.CountDropped()
		v.group.lifetime.Done()
		return
	}
	layout := pin.layout()
	req = proto.Clone(req).(*querypb.SearchRequest)
	results = lo.Map(results, func(r *internalpb.SearchResults, _ int) *internalpb.SearchResults {
		return proto.Clone(r).(*internalpb.SearchResults)
	})
	go func() {
		defer v.group.lifetime.Done()
		defer sd.lifetime.Done()
		defer func() { <-v.slots }()
		ctx, cancel := context.WithTimeout(v.ctx, validateTimeout)
		defer cancel()
		gap, over, err := sd.referenceGap(ctx, req, layout, received, results, epsilon)
		if errors.Is(err, errLayoutChanged) {
			acvdb.CountChanged()
			return
		}
		if err != nil {
			if v.ctx.Err() == nil {
				sd.getLogger(ctx).Warn("acvdb: validating an approximate search", zap.Error(err))
			}
			acvdb.CountDropped()
			return
		}
		acvdb.CountValidation(gap, over)
	}()
}

// waitValidationTSafe observes the actual tSafe without requesting time ticks.
func (sd *shardDelegator) waitValidationTSafe(ctx context.Context, received uint64) error {
	sd.tsCond.L.Lock()
	for sd.GetTSafe() < received {
		if err := sd.tsCond.Wait(ctx); err != nil {
			return err // Wait releases the lock on cancellation.
		}
	}
	sd.tsCond.L.Unlock()
	return nil
}

// referenceGap waits for tSafe to reach received and returns scoreGap
// between the search's results and a stock search at MVCC received.
// That search runs on the segments pinned now, if they are layout's sealed
// segments and its growing ones and newer: deletes go only to segments in
// the distribution, so a segment in pin removed since may have missed
// some up to received, and a growing segment created since and already
// sealed would have rows up to received in no searched segment.
func (sd *shardDelegator) referenceGap(ctx context.Context, req *querypb.SearchRequest, layout segmentLayout, received uint64,
	results []*internalpb.SearchResults, epsilon float64,
) (float64, bool, error) {
	if err := sd.waitValidationTSafe(ctx, received); err != nil {
		return 0, false, err
	}
	metricType, nq, k := req.GetReq().GetMetricType(), req.GetReq().GetNq(), req.GetReq().GetTopk()
	_, approx, err := mergeResults(ctx, results, metricType, nq, k)
	if err != nil {
		return 0, false, err
	}
	now, err := sd.pinReadable(req.GetReq().GetPartitionIDs())
	if err != nil {
		return 0, false, err
	}
	defer sd.distribution.Unpin(now.version)
	if !sameLayout(layout, now.layout()) {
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

// segmentLayout records the segment IDs without keeping the pin's entries.
type segmentLayout struct {
	sealed  []int64
	growing []int64
}

func (pin segmentPin) layout() segmentLayout {
	var sealed []int64
	for _, item := range pin.sealed {
		for _, s := range item.Segments {
			sealed = append(sealed, s.SegmentID)
		}
	}
	slices.Sort(sealed)
	growing := lo.Map(pin.growing, func(s SegmentEntry, _ int) int64 { return s.SegmentID })
	return segmentLayout{sealed: sealed, growing: growing}
}

// sameLayout reports whether now has exactly the original sealed segments
// and contains every original growing segment.
func sameLayout(original, now segmentLayout) bool {
	return slices.Equal(original.sealed, now.sealed) && lo.Every(now.growing, original.growing)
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
