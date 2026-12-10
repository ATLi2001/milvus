package delegator

import (
	"context"
	"sort"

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

// searchApprox runs an approximate search.  It snapshots what this host
// has received once, and runs at tsafe if nothing received is pending
// there; otherwise it waits for tsafe to pass the pending writes (the
// strictest gate: exact at received).  It runs at most at received, so
// the read traced is the one at its MVCC timestamp.
func (sd *shardDelegator) searchApprox(ctx context.Context, req *querypb.SearchRequest) ([]*internalpb.SearchResults, error) {
	writes, received, err := acvdb.Snapshot(ctx, sd.vchannelName, sd.GetTSafe())
	if err != nil {
		return nil, err
	}
	held := false
	for {
		mvcc := min(sd.GetTSafe(), received)
		if pending := pendingAfter(writes, mvcc); len(pending) > 0 {
			held = true
			if err := sd.waitApplied(ctx, pending[len(pending)-1].Tick); err != nil {
				return nil, err
			}
			continue
		}
		req.Req.MvccTimestamp = mvcc
		sealed, growing, sealedRowCount, version, err := sd.distribution.PinReadableSegments(1.0, req.GetReq().GetPartitionIDs()...)
		if err != nil {
			return nil, err
		}
		defer sd.distribution.Unpin(version)
		results, err := sd.search(ctx, req, sealed, growing, sealedRowCount)
		if err != nil {
			return nil, err
		}
		acvdb.CountSearch(held)
		acvdb.LogRead(ctx, "search", mvcc, received)
		return results, nil
	}
}

// approxGet makes a get exact at what this host has received when it
// began: it waits for tsafe to pass every write received and pending.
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

// pendingAfter returns the writes, in tick order, past mvcc.
func pendingAfter(writes []acvdb.Write, mvcc uint64) []acvdb.Write {
	i := sort.Search(len(writes), func(i int) bool { return writes[i].Tick > mvcc })
	return writes[i:]
}
