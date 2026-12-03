// Package acvdb writes the replica trace of ACVDB, the replicated vector
// database testbed (github.com/ATLi2001/ACVDB; its docs/milvus.md describes
// this fork).  The trace has one CSV line per write the proxy appended to
// the WAL and per read a delegator ran, in ACVDB's format
// (src/common/workload/replica-trace.h there), joined to ACVDB's client
// trace by the ids the ACVDB client sends as gRPC metadata.
//
// Tracing is on only when ACVDB_REPLICA_TRACE (the trace's path) and
// ACVDB_NODE (this process's node number) are set.  Otherwise every function
// here but Forward does nothing, and Milvus traces nothing.  The proxy's
// preference for delegators on its own host is in acvdb_local.go.
//
// Positions are WAL time ticks; ACVDB renumbers them into its own 1, 2, ...
// write order:
//   - A write's position is the time tick its append returned.  Every
//     replica stamps that tick on the write's rows, and an upsert's insert
//     and delete are appended as one transaction, sharing one tick.
//   - A read's applied is the MVCC timestamp it ran at (the delegator's
//     tsafe), so it saw exactly the writes with ticks up to applied.
//   - A read's received is the newest tick this node's dispatcher had taken
//     in for the read's vchannel (NoteReceived), so the writes in
//     (applied, received] had reached the node but were not yet applied.
package acvdb

import (
	"context"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"

	"go.uber.org/atomic"
	"go.uber.org/zap"
	"google.golang.org/grpc/metadata"

	"github.com/milvus-io/milvus/pkg/v2/log"
)

// The gRPC metadata keys the ACVDB client sends: its client id, and the
// request ids (comma-separated: a batched upsert carries several).
const (
	ClientKey = "x-acvdb-client"
	ReqKey    = "x-acvdb-req"
)

const header = "kind,client_id,req_id,node,position,applied,received,sync\n"

var (
	mu    sync.Mutex
	trace *os.File // nil when tracing is off; set once, in init
	node  int
	// vchannel -> *atomic.Uint64, the newest tick taken in (NoteReceived).
	received sync.Map
)

func init() {
	path := os.Getenv("ACVDB_REPLICA_TRACE")
	if path == "" {
		return
	}
	n, err := strconv.Atoi(os.Getenv("ACVDB_NODE"))
	if err != nil {
		panic(fmt.Sprintf("acvdb: ACVDB_REPLICA_TRACE is set but ACVDB_NODE is %q", os.Getenv("ACVDB_NODE")))
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_APPEND, 0o644)
	if err != nil {
		panic(fmt.Sprintf("acvdb: opening the replica trace: %v", err))
	}
	// A restarted process appends to its trace, under the one header.
	if st, err := f.Stat(); err == nil && st.Size() == 0 {
		if _, err := f.WriteString(header); err != nil {
			panic(fmt.Sprintf("acvdb: writing the replica trace: %v", err))
		}
	}
	trace, node = f, n
}

// ids reads the ACVDB ids from ctx's incoming gRPC metadata.  ok is false if
// either is missing or malformed, and then the request goes untraced.
func ids(ctx context.Context) (client uint64, reqs []uint64, ok bool) {
	md, _ := metadata.FromIncomingContext(ctx)
	c, r := md.Get(ClientKey), md.Get(ReqKey)
	if len(c) != 1 || len(r) != 1 {
		return 0, nil, false
	}
	client, err := strconv.ParseUint(c[0], 10, 32)
	if err != nil {
		return 0, nil, false
	}
	for _, s := range strings.Split(r[0], ",") {
		req, err := strconv.ParseUint(s, 10, 64)
		if err != nil {
			return 0, nil, false
		}
		reqs = append(reqs, req)
	}
	return client, reqs, true
}

// Forward copies the ACVDB ids from ctx's incoming metadata to its outgoing
// metadata, so that the proxy's call to a delegator carries them.  It runs
// whether or not this process traces, since the delegator may.
func Forward(ctx context.Context) context.Context {
	md, _ := metadata.FromIncomingContext(ctx)
	c, r := md.Get(ClientKey), md.Get(ReqKey)
	if len(c) != 1 || len(r) != 1 {
		return ctx
	}
	return metadata.AppendToOutgoingContext(ctx, ClientKey, c[0], ReqKey, r[0])
}

// LogWrites logs a traced write request ("upsert" or "delete") that was
// appended at time tick position: one line per request id, all at position.
func LogWrites(ctx context.Context, kind string, position uint64) {
	if trace == nil {
		return
	}
	client, reqs, ok := ids(ctx)
	if !ok {
		return
	}
	var b strings.Builder
	for _, req := range reqs {
		fmt.Fprintf(&b, "%s,%d,%d,%d,%d,,,0\n", kind, client, req, node, position)
	}
	write(b.String())
}

// LogRead logs a traced read ("search" or "get") that ran at MVCC timestamp
// applied, on a node that had taken in its vchannel up to received
// (Received, loaded after applied was fixed, so applied <= received).
func LogRead(ctx context.Context, kind string, applied, received uint64) {
	if trace == nil {
		return
	}
	client, reqs, ok := ids(ctx)
	if !ok || len(reqs) != 1 {
		return
	}
	write(fmt.Sprintf("%s,%d,%d,%d,,%d,%d,\n", kind, client, reqs[0], node, applied, received))
}

// write appends s to the trace in one write call, unbuffered, so the trace
// survives however the process exits.
func write(s string) {
	mu.Lock()
	defer mu.Unlock()
	if _, err := trace.WriteString(s); err != nil {
		log.Warn("acvdb: writing the replica trace", zap.Error(err))
	}
}

// NoteReceived records that this node has taken in vchannel's messages up to
// time tick ts.  The dispatcher calls it before passing them on toward the
// delegator, so any tsafe they lead to is at most what is recorded here.
func NoteReceived(vchannel string, ts uint64) {
	if trace == nil {
		return
	}
	v, _ := received.LoadOrStore(vchannel, atomic.NewUint64(0))
	tick := v.(*atomic.Uint64)
	for {
		old := tick.Load()
		if ts <= old || tick.CompareAndSwap(old, ts) {
			return
		}
	}
}

// Received is the newest tick NoteReceived recorded for vchannel (0 if none).
func Received(vchannel string) uint64 {
	v, ok := received.Load(vchannel)
	if !ok {
		return 0
	}
	return v.(*atomic.Uint64).Load()
}
