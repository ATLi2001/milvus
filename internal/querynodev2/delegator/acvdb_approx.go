package delegator

import (
	"context"
	"slices"
	"sort"

	"github.com/cockroachdb/errors"
	"go.uber.org/zap"
	"golang.org/x/sync/errgroup"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v2/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v2/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2"
	"github.com/milvus-io/milvus/internal/querynodev2/cluster"
	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/pkg/v2/acvdb"
	"github.com/milvus-io/milvus/pkg/v2/common"
	"github.com/milvus-io/milvus/pkg/v2/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v2/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v2/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v2/util/merr"
	"github.com/milvus-io/milvus/pkg/v2/util/typeutil"
)

// Approximate consistency (ACVDB's fork; docs/milvus.md there, change 5).
// A streaming node started with acvdb.DriftBudgetEnv serves searches at
// consistency level Customized, which ACVDB's client sends for "approx",
// within ε of a search at the state received in the local broker's log
// (acvdb.Snapshot). A failing gate waits for the relevant writes to apply.

// startApprox watches the vchannel's received writes if this node serves
// approximate searches.
func (sd *shardDelegator) startApprox() {
	if _, ok := acvdb.DriftBudget(); !ok {
		return
	}
	log := sd.getLogger(context.Background())
	pk, err := typeutil.GetPrimaryFieldSchema(sd.collection.Schema())
	if err != nil {
		log.Warn("acvdb: no approximate searches without a primary key", zap.Error(err))
		return
	}
	if err := acvdb.Watch(sd.vchannelName, pk.GetFieldID(), sd.GetTSafe); err != nil {
		log.Warn("acvdb: no approximate searches", zap.Error(err))
		return
	}
	sd.newestRows = typeutil.NewConcurrentMap[int64, uint64]()
	sd.loadStamps = typeutil.NewConcurrentMap[int64, uint64]()
	sd.validator = newValidator(sd.validationGroup)
	sd.approx = true
}

func (sd *shardDelegator) stopApprox() {
	if sd.approx {
		acvdb.Unwatch(sd.vchannelName)
	}
}

// isApprox reports whether a read at level is approximate here.
func (sd *shardDelegator) isApprox(level commonpb.ConsistencyLevel) bool {
	return sd.approx && level == commonpb.ConsistencyLevel_Customized
}

// searchApprox runs an approximate search.  It snapshots what this host
// has received once.  Each attempt runs at tsafe, but at most at
// received, so the read traced is the one at its MVCC timestamp, and the
// writes received and not yet applied there are pending.  The search
// hides the pending keys from the index and scores them exactly at their
// applied vectors (searchHidden); the post-search gate passes it unless a
// relevant pending key's pending version differs by more than ε, and
// otherwise it waits for tsafe to pass that key's writes and tries again.
// An attempt that pins a sealed segment loaded after the snapshot takes a
// new one first: the compaction that made the segment may have dropped
// rows deleted past the old received.
func (sd *shardDelegator) searchApprox(ctx context.Context, req *querypb.SearchRequest) ([]*internalpb.SearchResults, error) {
	if err := approxSearchable(req.GetReq()); err != nil {
		return nil, err
	}
	epsilon, _ := acvdb.DriftBudget()
	// Read before the snapshot request, so a segment loaded after it is
	// stamped past loads.
	loads := sd.loads.Load()
	writes, received, err := acvdb.Snapshot(ctx, sd.vchannelName, sd.GetTSafe())
	if err != nil {
		return nil, err
	}
	held, resnapshots := false, 0
	for {
		mvcc := min(sd.GetTSafe(), received)
		pending := pendingAfter(writes, mvcc)
		if tick := opaqueTick(pending); tick > 0 {
			held = true
			if err := sd.waitApplied(ctx, tick); err != nil {
				return nil, err
			}
			continue
		}
		pin, err := sd.pinReadable(req.GetReq().GetPartitionIDs())
		if err != nil {
			return nil, err
		}
		results, fail, err := sd.searchHidden(ctx, req, pin, mvcc, pending, epsilon, loads)
		sd.distribution.Unpin(pin.version)
		if errors.Is(err, errLoadedSince) {
			resnapshots++
			loads = sd.loads.Load()
			writes, received, err = acvdb.Snapshot(ctx, sd.vchannelName, sd.GetTSafe())
			if err != nil {
				return nil, err
			}
			continue
		}
		if err != nil {
			return nil, err
		}
		if fail == 0 {
			acvdb.CountSearch(held, resnapshots)
			acvdb.LogRead(ctx, "search", mvcc, received)
			sd.validate(req, pin, received, results, epsilon, held || resnapshots > 0)
			return results, nil
		}
		held = true
		if err := sd.waitApplied(ctx, fail); err != nil {
			return nil, err
		}
	}
}

// approxSearchable refuses what the hidden search doesn't handle: hybrid,
// grouped and iterator searches, output fields, filters, and metrics it
// can't score.
func approxSearchable(req *internalpb.SearchRequest) error {
	if req.GetIgnoreGrowing() {
		return merr.WrapErrParameterInvalidMsg("approximate searches require growing segments")
	}
	if req.GetIsAdvanced() || req.GetIsIterator() || req.GetGroupByFieldId() > 0 || len(req.GetOutputFieldsId()) > 0 {
		return merr.WrapErrParameterInvalidMsg("approximate searches can't be hybrid, grouped, iterators or have output fields")
	}
	var plan planpb.PlanNode
	if err := proto.Unmarshal(req.GetSerializedExprPlan(), &plan); err != nil {
		return err
	}
	if plan.GetVectorAnns() == nil || plan.GetVectorAnns().GetPredicates() != nil {
		return merr.WrapErrParameterInvalidMsg("approximate searches can't have a filter")
	}
	_, err := scorerFor(req.GetMetricType())
	return err
}

// opaqueTick returns the newest tick of the pending writes the side
// reader couldn't decode, or 0.
func opaqueTick(pending []acvdb.Write) uint64 {
	for i := len(pending) - 1; i >= 0; i-- {
		if pending[i].Opaque {
			return pending[i].Tick
		}
	}
	return 0
}

// errLoadedSince is searchHidden's error when it pins a sealed segment
// loaded after the search's snapshot.
var errLoadedSince = errors.New("acvdb: a sealed segment was loaded after the snapshot")

// segmentPin is one pin of the readable segments, released by Unpin of
// its version.
type segmentPin struct {
	sealed         []SnapshotItem
	growing        []SegmentEntry
	sealedRowCount map[int64]int64
	version        int64
}

func (sd *shardDelegator) pinReadable(partitions []int64) (segmentPin, error) {
	var pin segmentPin
	var err error
	pin.sealed, pin.growing, pin.sealedRowCount, pin.version, err = sd.distribution.PinReadableSegments(1.0, partitions...)
	return pin, err
}

// searchHidden runs the search at mvcc on the pinned segments and scores
// pending keys using their rows visible at mvcc in growing and sealed
// segments. It returns a wait tick if the sealed segments or the gate
// require a retry, or zero on success, and errLoadedSince if a pinned
// sealed segment's load stamp is past loads.  It leaves pin.sealed intact.
func (sd *shardDelegator) searchHidden(ctx context.Context, req *querypb.SearchRequest, pin segmentPin, mvcc uint64, pending []acvdb.Write, epsilon float64, loads uint64) ([]*internalpb.SearchResults, uint64, error) {
	// 1. Build the search result from rows visible at mvcc.
	r := proto.Clone(req).(*querypb.SearchRequest)
	r.Req.MvccTimestamp = mvcc
	sealed, growing, sealedRowCount := pin.sealed, pin.growing, pin.sealedRowCount
	if loadedSince(sealed, sd.loadStamp, loads) {
		return nil, 0, errLoadedSince
	}
	keys := pendingKeys(pending)
	if len(keys) == 0 {
		// Search both segment types directly when there are no pending
		// keys. Searching prunes the sealed list it is given.
		results, err := sd.search(ctx, r, slices.Clone(sealed), growing, sealedRowCount)
		return results, 0, err
	}
	if wait := sealedWait(sealed, sd.newestRows.Get, mvcc, pending[len(pending)-1].Tick); wait > 0 {
		return nil, wait, nil
	}

	pk, err := typeutil.GetPrimaryFieldSchema(sd.collection.Schema())
	if err != nil {
		return nil, 0, err
	}
	score, err := scorerFor(r.Req.GetMetricType())
	if err != nil {
		return nil, 0, err
	}
	nq, k := r.Req.GetNq(), r.Req.GetTopk()
	queries, err := queryVectors(r.Req.GetPlaceholderGroup(), nq)
	if err != nil {
		return nil, 0, err
	}
	keyFilter := keysIn(pk, keys)
	g, err := splitPendingSearch(r, keyFilter, int64(len(keys)))
	if err != nil {
		return nil, 0, err
	}

	// Run all three reads at the same timestamp under one segment pin.
	var results, scored []*internalpb.SearchResults
	var sealedVectors map[int64][]float32
	group, gctx := errgroup.WithContext(ctx)
	// Search growing and sealed segments with pending keys excluded.
	// Copy the sealed list so pruning leaves the Retrieve's list intact.
	group.Go(func() (err error) {
		results, err = sd.search(gctx, r, slices.Clone(sealed), growing, sealedRowCount)
		return err
	})
	// Search only growing segments for the pending keys. With no interim
	// index, top-k equal to the key count gives every visible key's exact
	// score in Milvus's internal convention (negative L2).
	group.Go(func() (err error) {
		scored, err = sd.search(gctx, g, nil, growing, sealedRowCount)
		return err
	})
	// Retrieve pending vectors from sealed segments only. Retrieving from
	// growing segments would wait for searches scanning them.
	group.Go(func() (err error) {
		sealedVectors, err = sd.retrieveSealedVectors(gctx, req.GetReq(), mvcc, pk.GetFieldID(), keyFilter, sealed, sealedRowCount)
		return err
	})
	if err := group.Wait(); err != nil {
		return nil, 0, err
	}
	decoded, err := segments.DecodeSearchResults(ctx, scored)
	if err != nil {
		return nil, 0, err
	}
	// Build one score map for pending keys from their visible rows in both segment types.
	applied, err := appliedScores(decoded, sealedVectors, queries, score)
	if err != nil {
		return nil, 0, err
	}

	// Merge the pending keys' top hits with the search that excluded them.
	extra := appliedResults(r.Req.GetMetricType(), appliedResult(k, keys, applied))
	merged, data, err := mergeResults(ctx, append(results, extra), r.Req.GetMetricType(), nq, k)
	if err != nil {
		return nil, 0, err
	}

	// 2. Check the result against pending writes and get the tick to wait for.
	fail := gateFailure(data, queries, k, keys, applied, pending, r.Req.GetFieldId(), score, epsilon)
	return []*internalpb.SearchResults{merged}, fail, nil
}

func appliedScores(growing []*schemapb.SearchResultData, sealedVectors map[int64][]float32, queries [][]float32, score scorer) ([]map[int64]float32, error) {
	applied := make([]map[int64]float32, len(queries))
	for qi := range applied {
		applied[qi] = make(map[int64]float32)
	}
	for _, data := range growing {
		ids, scores, offset := data.GetIds().GetIntId().GetData(), data.GetScores(), int64(0)
		for qi, n := range data.GetTopks() {
			for i := offset; i < offset+n; i++ {
				id := ids[i]
				// An upsert's delete should mask the older row at this timestamp.
				if _, ok := sealedVectors[id]; ok {
					return nil, merr.WrapErrServiceInternalMsg("pending key %d is visible in both growing and sealed segments", id)
				}
				applied[qi][id] = scores[i]
			}
			offset += n
		}
	}
	for qi, q := range queries {
		for key, x := range sealedVectors {
			if len(x) == len(q) {
				applied[qi][key] = score(q, x)
			}
		}
	}

	return applied, nil
}

// splitPendingSearch adds "pk not in keys" to the attempt's request and
// returns a separate "pk in keys" search for all applied scores, unrounded.
func splitPendingSearch(req *querypb.SearchRequest, keyFilter *planpb.Expr, keyCount int64) (*querypb.SearchRequest, error) {
	var plan planpb.PlanNode
	if err := proto.Unmarshal(req.GetReq().GetSerializedExprPlan(), &plan); err != nil {
		return nil, err
	}
	anns := plan.GetVectorAnns()
	anns.Predicates = &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{
		Op:    planpb.UnaryExpr_Not,
		Child: keyFilter,
	}}}
	hiddenPlan, err := proto.Marshal(&plan)
	if err != nil {
		return nil, err
	}

	anns.Predicates = keyFilter
	anns.GetQueryInfo().Topk = keyCount
	anns.GetQueryInfo().RoundDecimal = -1
	scorePlan, err := proto.Marshal(&plan)
	if err != nil {
		return nil, err
	}

	g := proto.Clone(req).(*querypb.SearchRequest)
	g.Req.SerializedExprPlan = scorePlan
	g.Req.Topk = keyCount
	g.Req.PkFilter = common.PkFilterNoPkFilter
	req.Req.SerializedExprPlan = hiddenPlan
	req.Req.PkFilter = common.PkFilterNoPkFilter
	return g, nil
}

// retrieveSealedVectors looks up the keys' vectors in the searched field
// at mvcc in the pinned sealed segments: the keys' applied
// versions.  A key missing from the map doesn't exist there.
func (sd *shardDelegator) retrieveSealedVectors(ctx context.Context, search *internalpb.SearchRequest, mvcc uint64,
	pkField int64, keyFilter *planpb.Expr, sealed []SnapshotItem, sealedRowCount map[int64]int64,
) (map[int64][]float32, error) {
	field := search.GetFieldId()
	plan := &planpb.PlanNode{
		Node:        &planpb.PlanNode_Query{Query: &planpb.QueryPlanNode{Predicates: keyFilter}},
		PlanOptions: &planpb.PlanOption{ExprUseJsonStats: planparserv2.ParseExprParams(nil).UseJSONStats},
	}
	// The workers' reducer needs the timestamp field, as the proxy's
	// queries ask for it.
	outputs := []int64{pkField, field, common.TimeStampField}
	plan.OutputFieldIds = outputs
	plan.GetQuery().Limit = typeutil.Unlimited
	blob, err := proto.Marshal(plan)
	if err != nil {
		return nil, err
	}
	req := &querypb.QueryRequest{
		Req: &internalpb.RetrieveRequest{
			Base:               &commonpb.MsgBase{MsgType: commonpb.MsgType_Retrieve, MsgID: search.GetBase().GetMsgID(), SourceID: search.GetBase().GetSourceID()},
			ReqID:              search.GetReqID(),
			DbID:               search.GetDbID(),
			CollectionID:       search.GetCollectionID(),
			PartitionIDs:       search.GetPartitionIDs(),
			SerializedExprPlan: blob,
			OutputFieldsId:     outputs,
			MvccTimestamp:      mvcc,
			GuaranteeTimestamp: mvcc,
			TimeoutTimestamp:   search.GetTimeoutTimestamp(),
			Limit:              typeutil.Unlimited,
			ConsistencyLevel:   search.GetConsistencyLevel(),
			PkFilter:           common.PkFilterNoPkFilter,
		},
		DmlChannels: []string{sd.vchannelName},
		Scope:       querypb.DataScope_All,
	}
	tasks, err := organizeSubTask(ctx, req, sealed, nil, sd, true, sd.modifyQueryRequest)
	if err != nil {
		return nil, err
	}
	log := sd.getLogger(ctx)
	results, err := executeSubTasks(ctx, tasks, NewRowCountBasedEvaluator(sealedRowCount), func(ctx context.Context, req *querypb.QueryRequest, worker cluster.Worker) (*internalpb.RetrieveResults, error) {
		return worker.QuerySegments(ctx, req)
	}, "Query", log)
	if err != nil {
		return nil, err
	}
	// Each worker's result holds a key once, its newest row there; across
	// workers, keep the newest.
	vectors := make(map[int64][]float32)
	newest := make(map[int64]int64)
	for _, result := range results {
		ids := result.GetIds().GetIntId().GetData()
		var ts []int64
		var x []float32
		dim := 0
		for _, f := range result.GetFieldsData() {
			switch f.GetFieldId() {
			case field:
				dim = int(f.GetVectors().GetDim())
				x = f.GetVectors().GetFloatVector().GetData()
			case common.TimeStampField:
				ts = f.GetScalars().GetLongData().GetData()
			}
		}
		if len(ids) == 0 {
			continue
		}
		if dim <= 0 || len(x) != len(ids)*dim || len(ts) != len(ids) {
			return nil, errors.Newf("applied vectors: %d floats and %d timestamps for %d ids at dim %d", len(x), len(ts), len(ids), dim)
		}
		for i, id := range ids {
			if t, ok := newest[id]; !ok || ts[i] > t {
				newest[id] = ts[i]
				vectors[id] = x[i*dim : (i+1)*dim]
			}
		}
	}
	return vectors, nil
}

// keysIn is the plan of "pk in keys", keys sorted, built directly: parsing
// thousands of keys is slow, and the parser's shared cache makes parses
// contend.
func keysIn(pk *schemapb.FieldSchema, keys []int64) *planpb.Expr {
	values := make([]*planpb.GenericValue, len(keys))
	for i, key := range keys {
		values[i] = &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: key}}
	}
	return &planpb.Expr{Expr: &planpb.Expr_TermExpr{TermExpr: &planpb.TermExpr{
		ColumnInfo: &planpb.ColumnInfo{
			FieldId:         pk.GetFieldID(),
			DataType:        pk.GetDataType(),
			IsPrimaryKey:    pk.GetIsPrimaryKey(),
			IsAutoID:        pk.GetAutoID(),
			IsPartitionKey:  pk.GetIsPartitionKey(),
			IsClusteringKey: pk.GetIsClusteringKey(),
			ElementType:     pk.GetElementType(),
			Nullable:        pk.GetNullable(),
		},
		Values: values,
	}}}
}

// approxGet sets a lower bound on the read timestamp so the get includes
// every pending write in the snapshot.
func (sd *shardDelegator) approxGet(ctx context.Context, req *internalpb.RetrieveRequest) error {
	tsafe := sd.GetTSafe()
	writes, _, err := acvdb.Snapshot(ctx, sd.vchannelName, tsafe)
	if err != nil {
		return err
	}
	req.GuaranteeTimestamp = tsafe
	if len(writes) > 0 {
		req.GuaranteeTimestamp = writes[len(writes)-1].Tick
	}
	return nil
}

// waitApplied waits for tsafe to reach tick, asking the WAL's owner for
// time ticks up to it.
func (sd *shardDelegator) waitApplied(ctx context.Context, tick uint64) error {
	sd.updateLatestRequiredMVCCTimestamp(tick)
	_, err := sd.waitTSafe(ctx, tick)
	return err
}

// recordLoads stamps the loaded sealed segments with a new load count,
// before they become readable, and records each one's newest row
// timestamp, the latest end of its insert binlogs' time ranges.
func (sd *shardDelegator) recordLoads(infos []*querypb.SegmentLoadInfo) {
	if !sd.approx {
		return
	}
	stamp := sd.loads.Inc()
	for _, info := range infos {
		sd.loadStamps.Insert(info.GetSegmentID(), stamp)
		newest := uint64(0)
		for _, field := range info.GetBinlogPaths() {
			for _, binlog := range field.GetBinlogs() {
				newest = max(newest, binlog.GetTimestampTo())
			}
		}
		if newest > 0 {
			sd.newestRows.Insert(info.GetSegmentID(), newest)
		}
	}
}

// forgetLoads forgets the released sealed segments no longer in the
// distribution.
func (sd *shardDelegator) forgetLoads(released []SegmentEntry) {
	if !sd.approx {
		return
	}
	for _, entry := range released {
		if !sd.distribution.SealedSegmentExists(entry.SegmentID) {
			sd.newestRows.Remove(entry.SegmentID)
			sd.loadStamps.Remove(entry.SegmentID)
		}
	}
}

// loadStamp returns a sealed segment's load stamp.  A segment made
// readable without recordLoads (SyncDistribution) is stamped when first
// seen, so the search that sees it takes a new snapshot.
func (sd *shardDelegator) loadStamp(segmentID int64) uint64 {
	if stamp, ok := sd.loadStamps.Get(segmentID); ok {
		return stamp
	}
	stamp, _ := sd.loadStamps.GetOrInsert(segmentID, sd.loads.Inc())
	return stamp
}

// loadedSince reports whether a pinned sealed segment's load stamp is
// past loads.
func loadedSince(sealed []SnapshotItem, loadStamp func(segmentID int64) uint64, loads uint64) bool {
	for _, item := range sealed {
		for _, segment := range item.Segments {
			if loadStamp(segment.SegmentID) > loads {
				return true
			}
		}
	}
	return false
}

// sealedWait returns the tick tsafe must reach before the pinned sealed
// segments hold no row past mvcc up to latest, the newest pending write,
// or 0 if they don't now.  A segment with no recorded newest row counts
// as holding one at latest.
func sealedWait(sealed []SnapshotItem, newestRow func(segmentID int64) (uint64, bool), mvcc, latest uint64) uint64 {
	wait := uint64(0)
	for _, item := range sealed {
		for _, segment := range item.Segments {
			newest, ok := newestRow(segment.SegmentID)
			if !ok {
				newest = latest
			}
			wait = max(wait, min(newest, latest))
		}
	}
	if wait <= mvcc {
		return 0
	}
	return wait
}

// pendingAfter returns the writes, in tick order, past mvcc.
func pendingAfter(writes []acvdb.Write, mvcc uint64) []acvdb.Write {
	i := sort.Search(len(writes), func(i int) bool { return writes[i].Tick > mvcc })
	return writes[i:]
}
