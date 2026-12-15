package delegator

import (
	"context"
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
func (sd *shardDelegator) searchApprox(ctx context.Context, req *querypb.SearchRequest) ([]*internalpb.SearchResults, error) {
	if err := approxSearchable(req.GetReq()); err != nil {
		return nil, err
	}
	epsilon, _ := acvdb.DriftBudget()
	writes, received, err := acvdb.Snapshot(ctx, sd.vchannelName, sd.GetTSafe())
	if err != nil {
		return nil, err
	}
	held := false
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
		results, fail, err := sd.searchHidden(ctx, req, mvcc, pending, epsilon)
		if err != nil {
			return nil, err
		}
		if fail == 0 {
			acvdb.CountSearch(held)
			acvdb.LogRead(ctx, "search", mvcc, received)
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

// searchHidden runs req at mvcc with the pending keys hidden from the
// index, merges in their applied versions' exact scores, and returns the
// merged result and the tick to wait for before trying again, or 0: the
// gate's verdict (gateFailure), or first, the newest pinned sealed row
// past mvcc (sealedWait).  The search and the lookup of applied scores
// run under one pin of the segments.
func (sd *shardDelegator) searchHidden(ctx context.Context, req *querypb.SearchRequest, mvcc uint64, pending []acvdb.Write, epsilon float64) ([]*internalpb.SearchResults, uint64, error) {
	r := proto.Clone(req).(*querypb.SearchRequest)
	r.Req.MvccTimestamp = mvcc
	sealed, growing, sealedRowCount, version, err := sd.distribution.PinReadableSegments(1.0, r.GetReq().GetPartitionIDs()...)
	if err != nil {
		return nil, 0, err
	}
	defer sd.distribution.Unpin(version)
	keys := pendingKeys(pending)
	if len(keys) == 0 {
		results, err := sd.search(ctx, r, sealed, growing, sealedRowCount)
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
	// The keys' applied scores, applied[query][pk].  Growing segments
	// are searched for them, not retrieved: copying vectors out of a
	// growing segment waits for every search scanning it.  The search is
	// exact on growing segments (no interim index), so with topk the
	// number of keys it returns every key with a row visible at mvcc, as
	// the Retrieve would, with its exact score.  Its scores are Milvus's
	// internal ones (segcore negates L2), which are the gate's.
	g, err := keyScores(req, mvcc, pk, keys)
	if err != nil {
		return nil, 0, err
	}
	lookup := proto.Clone(r.Req).(*internalpb.SearchRequest)
	if err := hideKeys(r.Req, pk, keys); err != nil {
		return nil, 0, err
	}

	// The hidden search and the two lookups are independent, so they run
	// at once.  They only read the pinned segment lists: neither search
	// has a PK filter to prune sealed segments by.
	var results, scored []*internalpb.SearchResults
	var vectors map[int64][]float32
	group, gctx := errgroup.WithContext(ctx)
	group.Go(func() (err error) {
		results, err = sd.search(gctx, r, sealed, growing, sealedRowCount)
		return err
	})
	group.Go(func() (err error) {
		scored, err = sd.search(gctx, g, nil, growing, sealedRowCount)
		return err
	})
	// Sealed segments' Retrieve doesn't take the growing segments' lock.
	group.Go(func() (err error) {
		vectors, err = sd.appliedVectors(gctx, lookup, pk, keys, sealed, nil, sealedRowCount)
		return err
	})
	if err := group.Wait(); err != nil {
		return nil, 0, err
	}
	decoded, err := segments.DecodeSearchResults(ctx, scored)
	if err != nil {
		return nil, 0, err
	}
	applied := make([]map[int64]float32, nq)
	for qi := range applied {
		applied[qi] = make(map[int64]float32)
	}
	inGrowing := make(map[int64]bool)
	for _, data := range decoded {
		ids, scores, offset := data.GetIds().GetIntId().GetData(), data.GetScores(), int64(0)
		for qi, n := range data.GetTopks() {
			for i := offset; i < offset+n; i++ {
				applied[qi][ids[i]] = scores[i]
				inGrowing[ids[i]] = true
			}
			offset += n
		}
	}
	// A key in a growing and a sealed segment at mvcc is unexpected (an
	// upsert's delete masks the older row): the full Retrieve keeps its
	// newest row.
	var twice []int64
	for _, key := range keys {
		if _, ok := vectors[key]; ok && inGrowing[key] {
			twice = append(twice, key)
		}
	}
	if len(twice) > 0 {
		newest, err := sd.appliedVectors(ctx, r.Req, pk, twice, sealed, growing, sealedRowCount)
		if err != nil {
			return nil, 0, err
		}
		for _, key := range twice {
			for qi := range applied {
				delete(applied[qi], key)
			}
			delete(vectors, key)
			if x, ok := newest[key]; ok {
				vectors[key] = x
			}
		}
	}
	for qi, q := range queries {
		for key, x := range vectors {
			if len(x) == len(q) {
				applied[qi][key] = score(q, x)
			}
		}
	}

	extra := appliedResults(r.Req.GetMetricType(), appliedResult(k, keys, applied))
	merged, data, err := mergeResults(ctx, append(results, extra), r.Req.GetMetricType(), nq, k)
	if err != nil {
		return nil, 0, err
	}
	fail := gateFailure(data, queries, k, keys, applied, pending, r.Req.GetFieldId(), score, epsilon)
	return []*internalpb.SearchResults{merged}, fail, nil
}

// keyScores builds the search, from req, of the keys' scores at mvcc: the
// same queries, filtered to "pk in keys", with topk the number of keys and
// scores unrounded.
func keyScores(req *querypb.SearchRequest, mvcc uint64, pk *schemapb.FieldSchema, keys []int64) (*querypb.SearchRequest, error) {
	g := proto.Clone(req).(*querypb.SearchRequest)
	g.Req.MvccTimestamp = mvcc
	var plan planpb.PlanNode
	if err := proto.Unmarshal(g.Req.GetSerializedExprPlan(), &plan); err != nil {
		return nil, err
	}
	plan.GetVectorAnns().Predicates = keysIn(pk, keys)
	plan.GetVectorAnns().GetQueryInfo().Topk = int64(len(keys))
	plan.GetVectorAnns().GetQueryInfo().RoundDecimal = -1
	blob, err := proto.Marshal(&plan)
	if err != nil {
		return nil, err
	}
	g.Req.SerializedExprPlan = blob
	g.Req.Topk = int64(len(keys))
	g.Req.PkFilter = common.PkFilterNoPkFilter
	return g, nil
}

// hideKeys adds "pk not in keys" to a search's plan, which has no filter
// (approxSearchable), so the index skips the keys.
func hideKeys(req *internalpb.SearchRequest, pk *schemapb.FieldSchema, keys []int64) error {
	var plan planpb.PlanNode
	if err := proto.Unmarshal(req.GetSerializedExprPlan(), &plan); err != nil {
		return err
	}
	plan.GetVectorAnns().Predicates = &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{
		Op:    planpb.UnaryExpr_Not,
		Child: keysIn(pk, keys),
	}}}
	blob, err := proto.Marshal(&plan)
	if err != nil {
		return err
	}
	req.SerializedExprPlan = blob
	req.PkFilter = common.PkFilterNoPkFilter
	return nil
}

// appliedVectors looks up the keys' vectors in the searched field at the
// search's MVCC timestamp, in the pinned segments: the keys' applied
// versions.  A key missing from the map doesn't exist there.
func (sd *shardDelegator) appliedVectors(ctx context.Context, search *internalpb.SearchRequest,
	pk *schemapb.FieldSchema, keys []int64, sealed []SnapshotItem, growing []SegmentEntry, sealedRowCount map[int64]int64,
) (map[int64][]float32, error) {
	field := search.GetFieldId()
	plan := &planpb.PlanNode{
		Node:        &planpb.PlanNode_Query{Query: &planpb.QueryPlanNode{Predicates: keysIn(pk, keys)}},
		PlanOptions: &planpb.PlanOption{ExprUseJsonStats: planparserv2.ParseExprParams(nil).UseJSONStats},
	}
	// The workers' reducer needs the timestamp field, as the proxy's
	// queries ask for it.
	outputs := []int64{pk.GetFieldID(), field, common.TimeStampField}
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
			MvccTimestamp:      search.GetMvccTimestamp(),
			GuaranteeTimestamp: search.GetMvccTimestamp(),
			TimeoutTimestamp:   search.GetTimeoutTimestamp(),
			Limit:              typeutil.Unlimited,
			ConsistencyLevel:   search.GetConsistencyLevel(),
			PkFilter:           common.PkFilterNoPkFilter,
		},
		DmlChannels: []string{sd.vchannelName},
		Scope:       querypb.DataScope_All,
	}
	tasks, err := organizeSubTask(ctx, req, sealed, growing, sd, true, sd.modifyQueryRequest)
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

// recordNewestRows records each loaded sealed segment's newest row
// timestamp, the latest end of its insert binlogs' time ranges.
func (sd *shardDelegator) recordNewestRows(infos []*querypb.SegmentLoadInfo) {
	if !sd.approx {
		return
	}
	for _, info := range infos {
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

// forgetNewestRows forgets the released sealed segments no longer in the
// distribution.
func (sd *shardDelegator) forgetNewestRows(released []SegmentEntry) {
	if !sd.approx {
		return
	}
	for _, entry := range released {
		if !sd.distribution.SealedSegmentExists(entry.SegmentID) {
			sd.newestRows.Remove(entry.SegmentID)
		}
	}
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
