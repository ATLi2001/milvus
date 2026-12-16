package delegator

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v2/schemapb"
	"github.com/milvus-io/milvus/internal/mocks/util/mock_segcore"
	"github.com/milvus-io/milvus/internal/parser/planparserv2"
	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/util/initcore"
	"github.com/milvus-io/milvus/internal/util/segcore"
	"github.com/milvus-io/milvus/pkg/v2/acvdb"
	"github.com/milvus-io/milvus/pkg/v2/common"
	"github.com/milvus-io/milvus/pkg/v2/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v2/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v2/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v2/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v2/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v2/util/metric"
	"github.com/milvus-io/milvus/pkg/v2/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v2/util/typeutil"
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

func TestLoadedSince(t *testing.T) {
	stamps := map[int64]uint64{1: 3, 2: 5}
	pinned := []SnapshotItem{{Segments: []SegmentEntry{{SegmentID: 1}}}, {Segments: []SegmentEntry{{SegmentID: 2}}}}
	stamp := func(id int64) uint64 { return stamps[id] }
	require.False(t, loadedSince(nil, stamp, 0))
	require.True(t, loadedSince(pinned, stamp, 4))
	require.False(t, loadedSince(pinned, stamp, 5))
}

func TestLoadStamps(t *testing.T) {
	sd := &shardDelegator{approx: true, newestRows: typeutil.NewConcurrentMap[int64, uint64](), loadStamps: typeutil.NewConcurrentMap[int64, uint64]()}
	pinned := func(ids ...int64) []SnapshotItem {
		var entries []SegmentEntry
		for _, id := range ids {
			entries = append(entries, SegmentEntry{SegmentID: id})
		}
		return []SnapshotItem{{Segments: entries}}
	}
	load := func(ids ...int64) {
		var infos []*querypb.SegmentLoadInfo
		for _, id := range ids {
			infos = append(infos, &querypb.SegmentLoadInfo{SegmentID: id})
		}
		sd.recordLoads(infos)
	}

	// A segment loaded before the search reads the counter is covered by
	// its snapshot.
	load(1, 2)
	loads := sd.loads.Load()
	require.False(t, loadedSince(pinned(1, 2), sd.loadStamp, loads))
	// One loaded after it is stamped past it, so the search re-snapshots.
	load(3)
	require.True(t, loadedSince(pinned(1, 3), sd.loadStamp, loads))
	loads = sd.loads.Load()
	require.False(t, loadedSince(pinned(1, 3), sd.loadStamp, loads))
	// One made readable without a load is stamped when first seen.
	require.True(t, loadedSince(pinned(4), sd.loadStamp, loads))
	loads = sd.loads.Load()
	require.False(t, loadedSince(pinned(4), sd.loadStamp, loads))
}

func TestSplitPendingSearch(t *testing.T) {
	schema := mock_segcore.GenTestCollectionSchema("acvdb-scores", schemapb.DataType_Int64, false)
	helper, err := typeutil.CreateSchemaHelper(schema)
	require.NoError(t, err)
	pk, err := typeutil.GetPrimaryFieldSchema(schema)
	require.NoError(t, err)
	plan, err := planparserv2.CreateSearchPlan(helper, "", "floatVectorField", &planpb.QueryInfo{Topk: 2, MetricType: metric.L2, RoundDecimal: 2}, nil, nil)
	require.NoError(t, err)
	blob, err := proto.Marshal(plan)
	require.NoError(t, err)
	req := &querypb.SearchRequest{Req: &internalpb.SearchRequest{SerializedExprPlan: blob, Topk: 2, MetricType: metric.L2, MvccTimestamp: 9}}

	keyFilter := keysIn(pk, []int64{-5, 3, 7})
	g, err := splitPendingSearch(req, keyFilter, 3)
	require.NoError(t, err)
	require.Equal(t, uint64(9), g.GetReq().GetMvccTimestamp())
	require.Equal(t, int64(3), g.GetReq().GetTopk())
	require.Equal(t, common.PkFilterNoPkFilter, g.GetReq().GetPkFilter())
	var scored planpb.PlanNode
	require.NoError(t, proto.Unmarshal(g.GetReq().GetSerializedExprPlan(), &scored))
	require.Equal(t, int64(3), scored.GetVectorAnns().GetQueryInfo().GetTopk())
	require.Equal(t, int64(-1), scored.GetVectorAnns().GetQueryInfo().GetRoundDecimal())
	require.True(t, proto.Equal(keyFilter, scored.GetVectorAnns().GetPredicates()))
	require.Equal(t, uint64(9), req.GetReq().GetMvccTimestamp())
	require.Equal(t, int64(2), req.GetReq().GetTopk())
	require.Equal(t, common.PkFilterNoPkFilter, req.GetReq().GetPkFilter())
	var hidden planpb.PlanNode
	require.NoError(t, proto.Unmarshal(req.GetReq().GetSerializedExprPlan(), &hidden))
	require.Equal(t, int64(2), hidden.GetVectorAnns().GetQueryInfo().GetTopk())
	require.Equal(t, int64(2), hidden.GetVectorAnns().GetQueryInfo().GetRoundDecimal())
}

func TestAppliedScoresRejectsGrowingSealedDuplicate(t *testing.T) {
	growing := []*schemapb.SearchResultData{{
		Topks:  []int64{0, 1},
		Ids:    &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: []int64{7}}}},
		Scores: []float32{0.5},
	}}
	queries := [][]float32{{1, 0}, {0, 1}}
	ip, err := scorerFor(metric.IP)
	require.NoError(t, err)

	got, err := appliedScores(growing, map[int64][]float32{9: {1, 0}}, queries, ip)
	require.NoError(t, err)
	require.Equal(t, []map[int64]float32{{9: 1}, {7: 0.5, 9: 0}}, got)

	got, err = appliedScores(growing, map[int64][]float32{7: {1, 0}}, queries, ip)
	require.ErrorContains(t, err, "pending key 7 is visible in both growing and sealed segments")
	require.Nil(t, got)
}

// TestKeyScoresSearch runs the score search on a growing segment in
// segcore, and checks it returns each existing key, for every query, at
// the gate's score: segcore's scores are the gate's for L2, IP and COSINE.
func TestKeyScoresSearch(t *testing.T) {
	paramtable.Init()
	initcore.InitLocalChunkManager(t.TempDir())
	initcore.InitMmapManager(paramtable.Get(), 1)
	initcore.InitTieredStorage(paramtable.Get())
	for i, metricType := range []string{metric.L2, metric.IP, metric.COSINE} {
		t.Run(metricType, func(t *testing.T) {
			testKeyScoresSearch(t, int64(100+i), metricType)
		})
	}
}

func testKeyScoresSearch(t *testing.T, collectionID int64, metricType string) {
	ctx := context.Background()
	const partitionID = 10
	manager := segments.NewManager()
	schema := mock_segcore.GenTestCollectionSchema("acvdb-scores", schemapb.DataType_Int64, false)
	helper, err := typeutil.CreateSchemaHelper(schema)
	require.NoError(t, err)
	pk, err := typeutil.GetPrimaryFieldSchema(schema)
	require.NoError(t, err)
	field, err := helper.GetFieldFromName("floatVectorField")
	require.NoError(t, err)
	// Segcore takes a search's metric from the field's index.
	indexMeta := mock_segcore.GenTestIndexMeta(collectionID, schema)
	for _, meta := range indexMeta.GetIndexMetas() {
		if meta.GetFieldID() == field.GetFieldID() {
			for _, param := range meta.GetIndexParams() {
				if param.GetKey() == common.MetricTypeKey {
					param.Value = metricType
				}
			}
		}
	}
	manager.Collection.PutOrRef(collectionID, schema, indexMeta, &querypb.LoadMetaInfo{
		LoadType: querypb.LoadType_LoadCollection, CollectionID: collectionID, PartitionIDs: []int64{partitionID},
	})
	collection := manager.Collection.Get(collectionID)
	defer segments.DeleteCollection(collection)
	growing, err := segments.NewSegment(ctx, collection, manager.Segment, segments.SegmentTypeGrowing, 0, &querypb.SegmentLoadInfo{
		SegmentID: 1, CollectionID: collectionID, PartitionID: partitionID,
		InsertChannel: "acvdb-dml_0_100v0", Level: datapb.SegmentLevel_Legacy,
	})
	require.NoError(t, err)
	defer growing.Release(ctx)
	msg, err := mock_segcore.GenInsertMsg(collection.GetCCollection(), partitionID, growing.ID(), 100)
	require.NoError(t, err)
	record, err := storage.TransferInsertMsgToInsertRecord(schema, msg)
	require.NoError(t, err)
	require.NoError(t, growing.Insert(ctx, msg.RowIDs, msg.Timestamps, record))
	manager.Segment.Put(ctx, segments.SegmentTypeGrowing, growing)

	var pks []int64
	var data []float32
	dim := 0
	for _, f := range msg.FieldsData {
		switch f.GetFieldId() {
		case pk.GetFieldID():
			pks = f.GetScalars().GetLongData().GetData()
		case field.GetFieldID():
			dim = int(f.GetVectors().GetDim())
			data = f.GetVectors().GetFloatVector().GetData()
		}
	}
	vectors := make(map[int64][]float32)
	for i, id := range pks {
		vectors[id] = data[i*dim : (i+1)*dim]
	}
	require.Len(t, vectors, 100)
	// Three existing keys and one that doesn't exist.
	keys := []int64{pks[3], pks[17], pks[42], 1 << 40}
	queries := [][]float32{vectors[pks[5]], vectors[pks[17]]}
	group, err := proto.Marshal(funcutil.Float32VectorsToPlaceholderGroup(queries))
	require.NoError(t, err)

	plan, err := planparserv2.CreateSearchPlan(helper, "", "floatVectorField", &planpb.QueryInfo{Topk: 1, MetricType: metricType, SearchParams: "{}"}, nil, nil)
	require.NoError(t, err)
	blob, err := proto.Marshal(plan)
	require.NoError(t, err)
	req := &querypb.SearchRequest{Req: &internalpb.SearchRequest{
		CollectionID: collectionID, PartitionIDs: []int64{partitionID}, FieldId: field.GetFieldID(), MvccTimestamp: typeutil.MaxTimestamp,
		SerializedExprPlan: blob, PlaceholderGroup: group, Nq: int64(len(queries)), Topk: 1, MetricType: metricType,
	}}
	g, err := splitPendingSearch(req, keysIn(pk, keys), int64(len(keys)))
	require.NoError(t, err)

	search, err := segcore.NewSearchRequest(collection.GetCCollection(), g, g.GetReq().GetPlaceholderGroup())
	require.NoError(t, err)
	defer search.Delete()
	results, searched, err := segments.SearchStreaming(ctx, manager, search, collectionID, []int64{partitionID}, []int64{growing.ID()})
	require.NoError(t, err)
	defer manager.Segment.Unpin(searched)
	defer segments.DeleteSearchResults(results)
	blobs, err := segcore.ReduceSearchResultsAndFillData(ctx, search.Plan(), results, int64(len(results)),
		[]int64{g.GetReq().GetNq()}, []int64{g.GetReq().GetTopk()})
	require.NoError(t, err)
	defer segcore.DeleteSearchResultDataBlobs(blobs)
	out, _, err := segcore.GetSearchResultDataBlob(ctx, blobs, 0)
	require.NoError(t, err)
	decoded, err := segments.DecodeSearchResults(ctx, []*internalpb.SearchResults{{SlicedBlob: out}})
	require.NoError(t, err)
	require.Len(t, decoded, 1)

	score, err := scorerFor(metricType)
	require.NoError(t, err)
	result := decoded[0]
	require.Equal(t, []int64{3, 3}, result.GetTopks())
	ids, scores := result.GetIds().GetIntId().GetData(), result.GetScores()
	for qi, q := range queries {
		got := make(map[int64]float32)
		for i := 3 * qi; i < 3*(qi+1); i++ {
			got[ids[i]] = scores[i]
		}
		require.Len(t, got, 3)
		for _, key := range keys[:3] {
			require.InDelta(t, score(q, vectors[key]), got[key], 1e-3, "query %d, key %d", qi, key)
		}
	}
}
