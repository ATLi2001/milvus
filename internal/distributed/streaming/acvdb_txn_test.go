package streaming

import (
	"context"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"

	"github.com/milvus-io/milvus/internal/mocks/streamingnode/client/handler/mock_producer"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v2/streaming/util/types"
	"github.com/milvus-io/milvus/pkg/v2/streaming/walimpls/impls/walimplstest"
	"github.com/milvus-io/milvus/pkg/v2/util/paramtable"
)

// TestAppendPacked: on the Kafka WAL, a transaction is one Txn message
// carrying its body, and every message gets the commit's result; a body
// over pulsar.maxMessageSize takes the stock path.
func TestAppendPacked(t *testing.T) {
	old := message.GetDefaultWALName()
	message.RegisterDefaultWALName(message.WALNameKafka)
	defer message.RegisterDefaultWALName(old)

	ctx := context.Background()
	w, _, _, handler := createMockWAL(t)
	var mu sync.Mutex // the stock path appends a body concurrently.
	var appended []message.MutableMessage
	p := mock_producer.NewMockProducer(t)
	p.EXPECT().IsAvailable().Return(true)
	p.EXPECT().Available().Return(make(chan struct{}))
	p.EXPECT().Close().Return()
	p.EXPECT().Append(mock.Anything, mock.Anything).RunAndReturn(
		func(ctx context.Context, msg message.MutableMessage) (*types.AppendResult, error) {
			mu.Lock()
			defer mu.Unlock()
			appended = append(appended, msg)
			return &types.AppendResult{
				MessageID: walimplstest.NewTestMessageID(int64(len(appended))),
				TimeTick:  uint64(100 + len(appended)),
				TxnCtx:    &message.TxnContext{TxnID: 1},
			}, nil
		})
	handler.EXPECT().CreateProducer(mock.Anything, mock.Anything).Return(p, nil)
	defer w.Close()

	resp := w.AppendMessages(ctx, newInsertMessage(vChannel1), newInsertMessage(vChannel1))
	assert.NoError(t, resp.UnwrapFirstError())
	assert.Len(t, appended, 1)
	assert.Equal(t, message.MessageTypeTxn, appended[0].MessageType())
	assert.Equal(t, vChannel1, appended[0].VChannel())
	txn, err := message.AsMutableTxnMessageV2(appended[0])
	assert.NoError(t, err)
	body, err := txn.Body()
	assert.NoError(t, err)
	assert.Len(t, body.GetMessages(), 2)
	for _, r := range resp.Responses {
		assert.Equal(t, uint64(101), r.AppendResult.TimeTick)
	}

	maxSize := paramtable.Get().PulsarCfg.MaxMessageSize.SwapTempValue("1")
	defer paramtable.Get().PulsarCfg.MaxMessageSize.SwapTempValue(maxSize)
	appended = nil
	resp = w.AppendMessages(ctx, newInsertMessage(vChannel1), newInsertMessage(vChannel1))
	assert.NoError(t, resp.UnwrapFirstError())
	assert.Len(t, appended, 4) // BeginTxn, two inserts, CommitTxn
	assert.Equal(t, message.MessageTypeBeginTxn, appended[0].MessageType())
	assert.Equal(t, message.MessageTypeCommitTxn, appended[3].MessageType())
}
