package delegator

import (
	"math"
	"slices"

	"github.com/milvus-io/milvus-proto/go-api/v2/schemapb"
)

// Validating approximate searches (ACVDB's fork; acvdb_approx.go):
// checking a returned search against a stock search at received on the
// same pinned segments, the reference its ε bound is against.

// scoreSlack is how far, relative to a score, float32 rounding may move it:
// the approximate result's sealed pending keys are scored in Go and the
// reference's in segcore, which sum in different orders.
const scoreSlack = 1e-5

// scoreGap returns the largest gap between two results' i-th scores, per
// query, +Inf if a query's counts differ, and whether a gap is over ε
// past scoreSlack.
func scoreGap(a, b *schemapb.SearchResultData, epsilon float64) (gap float64, over bool) {
	if !slices.Equal(a.GetTopks(), b.GetTopks()) || len(a.GetScores()) != len(b.GetScores()) {
		return math.Inf(1), true
	}
	for i, x := range a.GetScores() {
		x, y := float64(x), float64(b.GetScores()[i])
		d := math.Abs(x - y)
		gap = max(gap, d)
		over = over || d > epsilon+scoreSlack*max(1, math.Abs(x), math.Abs(y))
	}
	return gap, over
}
