package acvdb

import "net"

// PreferLocal keeps the nodes whose address (host:port) is on host, the
// proxy's own IP, or returns them all when none is.  ACVDB runs each replica
// on its own host with a proxy beside it for that region's clients, so a
// proxy choosing among a shard's delegators with this keeps its reads in its
// region and falls back to stock selection when its own replica can't serve.
// Unlike tracing, it's always on; it changes nothing where no delegator
// shares the proxy's host, or where all do (a standalone).
func PreferLocal[N any](nodes map[int64]N, address func(N) string, host string) map[int64]N {
	local := make(map[int64]N)
	for id, n := range nodes {
		if h, _, err := net.SplitHostPort(address(n)); err == nil && h == host {
			local[id] = n
		}
	}
	if len(local) == 0 {
		return nodes
	}
	return local
}
