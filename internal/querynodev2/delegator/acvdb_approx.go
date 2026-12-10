package delegator

import (
	"context"

	"go.uber.org/zap"

	"github.com/milvus-io/milvus-proto/go-api/v2/commonpb"
	"github.com/milvus-io/milvus/pkg/v2/acvdb"
	"github.com/milvus-io/milvus/pkg/v2/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v2/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v2/util/typeutil"
)

// Approximate consistency (ACVDB's fork; docs/milvus.md there, change 5).
// A streaming node started with acvdb.DriftBudgetEnv serves searches at
// consistency level Customized, which ACVDB's client sends for "approx",
// from its own state at once: within ε of a search at what this host has
// received, the writes in its local broker's log (acvdb.Snapshot).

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

// searchApprox runs an approximate search at tsafe, without waiting, and
// traces what this host had received when it began.  (No gate yet: it
// reads as Eventually does.)
func (sd *shardDelegator) searchApprox(ctx context.Context, req *querypb.SearchRequest) ([]*internalpb.SearchResults, error) {
	tsafe := sd.GetTSafe()
	_, received, err := acvdb.Snapshot(ctx, sd.vchannelName, tsafe)
	if err != nil {
		return nil, err
	}
	req.Req.MvccTimestamp = tsafe
	sealed, growing, sealedRowCount, version, err := sd.distribution.PinReadableSegments(1.0, req.GetReq().GetPartitionIDs()...)
	if err != nil {
		return nil, err
	}
	defer sd.distribution.Unpin(version)
	results, err := sd.search(ctx, req, sealed, growing, sealedRowCount)
	if err != nil {
		return nil, err
	}
	acvdb.LogRead(ctx, "search", tsafe, received)
	return results, nil
}
