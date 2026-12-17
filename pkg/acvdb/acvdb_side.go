package acvdb

import (
	"context"
	"fmt"
	"math"
	"net"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/cockroachdb/errors"
	"github.com/twmb/franz-go/pkg/kerr"
	"github.com/twmb/franz-go/pkg/kgo"
	"github.com/twmb/franz-go/pkg/kmsg"
	"go.uber.org/atomic"
	"go.uber.org/zap"

	"github.com/milvus-io/milvus/pkg/v2/log"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls/impls/kafka"
	"github.com/milvus-io/milvus/pkg/v2/util/funcutil"
)

// The side reader: what a replica has received.  With acks=all and
// min.insync.replicas = every replica, the WAL's owner gets a write's ack
// only once every replica's broker has it, so the broker on this host
// holds every completed write.  Consumers see only up to its high
// watermark, which lags; a Fetch as replica id -3 (FUTURE_LOCAL_REPLICA_ID)
// reads up to the log's end.  The sequencer (walimpls.Sequencer) puts the
// log in tick order, so the log's prefix up to any tick holds every write
// at or below it.  The reader decodes each watched vchannel's writes into
// its pending log, pruned at the delegator's tsafe; applying still follows
// the owner's stream.

// LocalKafkaEnv names this host's Kafka broker (host:port), whose log the
// side reader reads.
const LocalKafkaEnv = "ACVDB_LOCAL_KAFKA"

const (
	futureLocalReplicaID = -3
	fetchMaxBytes        = 16 << 20
	idlePoll             = time.Millisecond
	countsEvery          = 10 * time.Second
)

var (
	readersMu sync.Mutex
	readers   = make(map[string]*sideReader) // by pchannel
)

type watched struct {
	log   *pendingLog
	tsafe func() uint64
}

// sideReader reads one pchannel's topic from the local broker.
type sideReader struct {
	topic  string
	broker string
	client *kgo.Client
	cancel context.CancelFunc
	wake   chan struct{}

	mu       sync.Mutex
	vchans   map[string]*watched
	received uint64 // the newest tick read
	// A new vchannel is watched: read the log again from its start.
	restart bool
	// Fetches are numbered as sent; caughtUp is the newest one that read
	// to the log's end, and done is closed (and replaced) when it moves.
	sent, caughtUp uint64
	done           chan struct{}
}

// Watch starts reading vchannel's received writes, keyed by pkField,
// dropping those at or below tsafe().  It fails if LocalKafkaEnv is unset.
func Watch(vchannel string, pkField int64, tsafe func() uint64) error {
	broker := os.Getenv(LocalKafkaEnv)
	if broker == "" {
		return errors.Newf("acvdb: %s is unset", LocalKafkaEnv)
	}
	pchannel := funcutil.ToPhysicalChannel(vchannel)
	readersMu.Lock()
	defer readersMu.Unlock()
	r, ok := readers[pchannel]
	if !ok {
		var err error
		if r, err = newSideReader(broker, pchannel); err != nil {
			return err
		}
		readers[pchannel] = r
	}
	r.mu.Lock()
	r.vchans[vchannel] = &watched{log: newPendingLog(pkField), tsafe: tsafe}
	r.restart = true
	r.caughtUp = 0 // Pending snapshots must wait for the replay.
	r.mu.Unlock()
	return nil
}

// Unwatch stops reading vchannel, and its pchannel once nothing on it is
// watched.
func Unwatch(vchannel string) {
	pchannel := funcutil.ToPhysicalChannel(vchannel)
	readersMu.Lock()
	defer readersMu.Unlock()
	r, ok := readers[pchannel]
	if !ok {
		return
	}
	r.mu.Lock()
	delete(r.vchans, vchannel)
	empty := len(r.vchans) == 0
	r.mu.Unlock()
	if empty {
		r.cancel()
		delete(readers, pchannel)
	}
}

// Snapshot returns what this host has received of vchannel: its writes
// past tsafe and the newest tick read (at least tsafe).  It first waits for
// a fetch sent after the call to reach the log's end, so every write
// completed before the call is included.
func Snapshot(ctx context.Context, vchannel string, tsafe uint64) ([]Write, uint64, error) {
	readersMu.Lock()
	r, ok := readers[funcutil.ToPhysicalChannel(vchannel)]
	readersMu.Unlock()
	if !ok {
		return nil, 0, errors.Newf("acvdb: %s isn't watched", vchannel)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	target := r.sent + 1
	select {
	case r.wake <- struct{}{}:
	default:
	}
	for r.caughtUp < target {
		done := r.done
		r.mu.Unlock()
		select {
		case <-ctx.Done():
			r.mu.Lock()
			return nil, 0, ctx.Err()
		case <-done:
		}
		r.mu.Lock()
	}
	w, ok := r.vchans[vchannel]
	if !ok {
		return nil, 0, errors.Newf("acvdb: %s isn't watched", vchannel)
	}
	return w.log.since(tsafe), max(r.received, tsafe), nil
}

func newSideReader(broker, topic string) (*sideReader, error) {
	client, err := kgo.NewClient(kgo.SeedBrokers(broker))
	if err != nil {
		return nil, errors.Wrap(err, "acvdb: side reader client")
	}
	ctx, cancel := context.WithCancel(context.Background())
	r := &sideReader{
		topic:  topic,
		broker: broker,
		client: client,
		cancel: cancel,
		wake:   make(chan struct{}, 1),
		vchans: make(map[string]*watched),
		done:   make(chan struct{}),
	}
	go r.run(ctx)
	return r, nil
}

// run fetches from the local broker until ctx ends: at once again after a
// fetch with records, else after idlePoll or a Snapshot's wake.
func (r *sideReader) run(ctx context.Context) {
	defer r.client.Close()
	logger := log.With(zap.String("topic", r.topic))
	var topicID [16]byte
	var broker *kgo.Broker
	var offset int64
	lastLog := time.Now()
	for ctx.Err() == nil {
		if time.Since(lastLog) >= countsEvery {
			LogSearchCounts()
			lastLog = time.Now()
		}
		if broker == nil {
			var err error
			if topicID, broker, err = r.metadata(ctx); err != nil {
				logger.Warn("acvdb: side reader metadata", zap.Error(err))
				r.sleep(ctx, 100*time.Millisecond)
				continue
			}
		}
		r.mu.Lock()
		if r.restart {
			// Rebuild every pending log, since one being watched
			// missed what was read before.
			offset, r.received, r.restart = 0, 0, false
			for _, w := range r.vchans {
				w.log = newPendingLog(w.log.pkField)
			}
		}
		r.sent++
		seq := r.sent
		r.mu.Unlock()
		next, complete, err := r.fetch(ctx, broker, topicID, offset)
		if err != nil {
			logger.Warn("acvdb: side reader fetch", zap.Int64("offset", offset), zap.Error(err))
			r.sleep(ctx, 100*time.Millisecond)
			continue
		}
		read := next != offset
		offset = next
		if complete {
			r.markCaughtUp(seq)
		}
		if !read {
			r.sleep(ctx, idlePoll)
		}
	}
}

// A watch added during this fetch needs its own replay to the end.
func (r *sideReader) markCaughtUp(seq uint64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.restart {
		r.caughtUp = seq
		close(r.done)
		r.done = make(chan struct{})
	}
}

func (r *sideReader) sleep(ctx context.Context, d time.Duration) {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
	case <-r.wake:
	case <-t.C:
	}
}

// metadata returns the topic's id, which Fetch names it by, and the local
// broker by its node id: the address it was given as, or the only one.
func (r *sideReader) metadata(ctx context.Context) ([16]byte, *kgo.Broker, error) {
	req := kmsg.NewPtrMetadataRequest()
	t := kmsg.NewMetadataRequestTopic()
	t.Topic = kmsg.StringPtr(r.topic)
	req.Topics = append(req.Topics, t)
	resp, err := req.RequestWith(ctx, r.client)
	if err != nil {
		return [16]byte{}, nil, err
	}
	if len(resp.Topics) != 1 {
		return [16]byte{}, nil, errors.Newf("metadata has %d topics", len(resp.Topics))
	}
	if err := kerr.ErrorForCode(resp.Topics[0].ErrorCode); err != nil {
		return [16]byte{}, nil, err
	}
	for _, b := range resp.Brokers {
		if net.JoinHostPort(b.Host, strconv.Itoa(int(b.Port))) == r.broker || len(resp.Brokers) == 1 {
			return resp.Topics[0].TopicID, r.client.Broker(int(b.NodeID)), nil
		}
	}
	return [16]byte{}, nil, errors.Newf("no broker at %s", r.broker)
}

// fetch reads the local broker's log from offset to at most its end, takes
// in the records read, and returns the next offset and whether the
// response reached the log's end.
func (r *sideReader) fetch(ctx context.Context, broker *kgo.Broker, topicID [16]byte, offset int64) (int64, bool, error) {
	req := kmsg.NewPtrFetchRequest()
	req.ReplicaID = futureLocalReplicaID
	req.ReplicaState.ID = futureLocalReplicaID
	req.ReplicaState.Epoch = -1
	req.MaxWaitMillis = 0
	req.MinBytes = 0
	req.MaxBytes = fetchMaxBytes
	req.SessionEpoch = -1 // no fetch session
	t := kmsg.NewFetchRequestTopic()
	t.Topic = r.topic
	t.TopicID = topicID
	p := kmsg.NewFetchRequestTopicPartition()
	p.Partition = 0
	p.FetchOffset = offset
	p.PartitionMaxBytes = fetchMaxBytes
	t.Partitions = append(t.Partitions, p)
	req.Topics = append(req.Topics, t)

	resp, err := req.RequestWith(ctx, broker)
	if err != nil {
		return offset, false, err
	}
	if err := kerr.ErrorForCode(resp.ErrorCode); err != nil {
		return offset, false, err
	}
	if len(resp.Topics) != 1 || len(resp.Topics[0].Partitions) != 1 {
		return offset, false, errors.New("unexpected fetch response shape")
	}
	rp := &resp.Topics[0].Partitions[0]
	if rp.ErrorCode == kerr.OffsetOutOfRange.Code && offset < rp.LogStartOffset {
		// Retention dropped the log's start: long applied.
		return rp.LogStartOffset, false, nil
	}
	fp, next := kgo.ProcessFetchPartition(kgo.ProcessFetchPartitionOpts{
		Offset:    offset,
		Topic:     r.topic,
		Partition: 0,
	}, rp, kgo.DefaultDecompressor(), nil)
	if fp.Err != nil {
		return offset, false, fp.Err
	}
	for _, rec := range fp.Records {
		if err := r.take(rec); err != nil {
			return offset, false, err
		}
	}
	r.prune()
	// A nonempty fetch can stop at a segment boundary below the byte limit.
	return next, len(rp.RecordBatches) == 0, nil
}

// take decodes one record into the watched vchannels' pending logs.
func (r *sideReader) take(rec *kgo.Record) error {
	properties := make(map[string]string, len(rec.Headers))
	for _, h := range rec.Headers {
		properties[h.Key] = string(h.Value)
	}
	msgs, err := kafka.UnpackRecord(rec.Offset, properties, rec.Value)
	if err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, msg := range msgs {
		r.received = max(r.received, msg.TimeTick())
		if w, ok := r.vchans[msg.VChannel()]; ok {
			w.log.add(msg)
		}
	}
	return nil
}

func (r *sideReader) prune() {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, w := range r.vchans {
		w.log.prune(w.tsafe())
	}
}

// DriftBudgetEnv sets ε for approximate searches (the run's drift_budget):
// a streaming node with it set watches its delegators' received writes and
// serves searches at consistency level Customized approximately.
const DriftBudgetEnv = "ACVDB_DRIFT_BUDGET"

// DriftBudget is DriftBudgetEnv's ε; ok is false if it is unset.  A value
// that isn't a non-negative number panics at startup.
func DriftBudget() (epsilon float64, ok bool) {
	s := os.Getenv(DriftBudgetEnv)
	if s == "" {
		return 0, false
	}
	epsilon, err := strconv.ParseFloat(s, 64)
	if err != nil || epsilon < 0 || math.IsNaN(epsilon) || math.IsInf(epsilon, 0) {
		panic(fmt.Sprintf("acvdb: %s=%q must be finite and non-negative", DriftBudgetEnv, s))
	}
	return epsilon, true
}

// ValidateEnv checks approximate searches against a stock search at
// received: "<fraction>,<cap>", the share of searches checked besides
// every held or re-snapshotted one, and the most checks open at once per shard.
const ValidateEnv = "ACVDB_VALIDATE"

// Validate is ValidateEnv's fraction and cap; ok is false if it is unset.
// A malformed value panics at startup.
func Validate() (fraction float64, limit int, ok bool) {
	s := os.Getenv(ValidateEnv)
	if s == "" {
		return 0, 0, false
	}
	f, n, found := strings.Cut(s, ",")
	fraction, err := strconv.ParseFloat(f, 64)
	limit, err2 := strconv.Atoi(n)
	if !found || err != nil || err2 != nil || !(fraction >= 0 && fraction <= 1) || limit < 1 {
		panic(fmt.Sprintf("acvdb: %s=%q must be a fraction in [0, 1] and a positive cap", ValidateEnv, s))
	}
	return fraction, limit, true
}

// Approximate searches served, ones held by the gate at least once, and
// the new snapshots they took after a sealed segment load; searches
// validated, ones chosen but not validated (no free slot, or the check
// failed), ones not validated as their segments changed, ones whose gap
// was over ε, and the largest gap.  The side readers log them every
// countsEvery.
var (
	searches, held, resnapshots          atomic.Uint64
	validated, dropped, changed, overEps atomic.Uint64
	maxGap                               atomic.Float64
	countsLogMu                          sync.Mutex
)

// LogSearchCounts logs process-wide search totals, periodically and after
// the query node has drained its validation checks at shutdown.
func LogSearchCounts() {
	countsLogMu.Lock()
	defer countsLogMu.Unlock()
	if n := searches.Load(); n > 0 {
		log.Info("acvdb: approximate searches", zap.Uint64("searches", n), zap.Uint64("held", held.Load()),
			zap.Uint64("resnapshots", resnapshots.Load()), zap.Uint64("validated", validated.Load()),
			zap.Uint64("dropped", dropped.Load()), zap.Uint64("changed", changed.Load()), zap.Uint64("over_eps", overEps.Load()),
			zap.Float64("max_gap", maxGap.Load()))
	}
}

// CountSearch counts an approximate search, held or answered at once,
// and the new snapshots it took.
func CountSearch(wasHeld bool, newSnapshots int) {
	searches.Inc()
	if wasHeld {
		held.Inc()
	}
	resnapshots.Add(uint64(newSnapshots))
}

// CountValidation counts a validated search and its gap.
func CountValidation(gap float64, over bool) {
	validated.Inc()
	if over {
		overEps.Inc()
	}
	for {
		old := maxGap.Load()
		if gap <= old || maxGap.CompareAndSwap(old, gap) {
			return
		}
	}
}

// CountDropped counts a search chosen for validation but not validated.
func CountDropped() {
	dropped.Inc()
}

// CountChanged counts a search not validated as its segments changed.
func CountChanged() {
	changed.Inc()
}
