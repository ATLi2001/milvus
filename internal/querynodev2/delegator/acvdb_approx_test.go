package delegator

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v2/acvdb"
)

func TestPendingAfter(t *testing.T) {
	writes := []acvdb.Write{{Tick: 10}, {Tick: 20}, {Tick: 30}}
	require.Len(t, pendingAfter(writes, 0), 3)
	require.Equal(t, []acvdb.Write{{Tick: 30}}, pendingAfter(writes, 20))
	require.Equal(t, []acvdb.Write{{Tick: 30}}, pendingAfter(writes, 25))
	require.Empty(t, pendingAfter(writes, 30))
}
