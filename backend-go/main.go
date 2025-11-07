package main

import (
	"ai-ad-demo/backend-go/api"
	"fmt"
)

func main() {
	fmt.Println("🚀 启动广告优化Demo系统")

	// 1. 生成模拟数据
	api.GenerateMockData("../data/ads.csv", 20)

	// 2. 载入数据（此处可解析CSV）
	mockFeatures := map[string]string{
		"category": "tech",
		"device":   "mobile",
		"region":   "north",
	}

	// 3. 请求Python CTR预测
	ctr, err := api.PredictCTR(mockFeatures)
	if err != nil {
		fmt.Println("模型服务调用失败:", err)
	} else {
		fmt.Printf("预测CTR = %.3f\n", ctr)
	}

	// 4. 示例广告投放策略
	adLogs := []api.AdLog{{AdID: "A1"}, {AdID: "A2"}}
	ctrScores := map[string]float64{"A1": ctr, "A2": 0.3}
	budgets := api.AllocateBudget(adLogs, ctrScores)

	fmt.Println("预算分配结果：", budgets)
}
