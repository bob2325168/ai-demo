package api

// 广告日志
type AdLog struct {
	AdID       string  // 广告ID
	UserID     string  // 用户ID
	ProductID  string  // 产品ID
	Category   string  // 分类
	Device     string  // 设备
	Region     string  // 区域
	Clicked    int     // 是否点击
	BudgetPool float64 // 预算范围
}

type CTRResponse struct {
	CTR float64 `json:"ctr"`
}
