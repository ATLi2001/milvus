package walimpls

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestSequencer(t *testing.T) {
	require.False(t, LeaveSequence(context.Background()))

	var s Sequencer
	ctx := s.Enter(context.Background())
	entered := make(chan struct{})
	go func() {
		defer LeaveSequence(s.Enter(context.Background()))
		close(entered)
	}()
	select {
	case <-entered:
		t.Fatal("entered a held sequencer")
	case <-time.After(20 * time.Millisecond):
	}

	// Leaving twice unlocks once.
	require.True(t, LeaveSequence(ctx))
	require.True(t, LeaveSequence(ctx))
	<-entered
	require.True(t, LeaveSequence(s.Enter(context.Background())))
}
