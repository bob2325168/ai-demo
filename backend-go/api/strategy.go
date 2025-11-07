package api

import (
	"math/rand"
)

const epsilon = 0.2
const maxBudget = 100.0

func AllocateBudget(adLogs []AdLog, ctrScores map[string]float64) map[string]float64 {
	budgets := make(map[string]float64)
	for _, ad := range adLogs {
		if rand.Float64() < epsilon {
			budgets[ad.AdID] = rand.Float64() * maxBudget
		} else {
			budgets[ad.AdID] = ctrScores[ad.AdID] * maxBudget
		}
	}
	return budgets
}
