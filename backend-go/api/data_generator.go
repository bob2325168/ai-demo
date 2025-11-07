package api

import (
	"encoding/csv"
	"math/rand"
	"os"
	"time"
)

func GenerateMockData(filePath string, count int) {
	file, _ := os.Create(filePath)
	defer file.Close()
	writer := csv.NewWriter(file)
	defer writer.Flush()

	writer.Write([]string{"ad_id", "user_id", "category", "device", "region", "clicked"})

	devices := []string{"mobile", "desktop"}
	regions := []string{"north", "south", "east", "west"}
	cats := []string{"beauty", "tech", "home", "food"}

	rand.Seed(time.Now().UnixNano())
	for i := 0; i < count; i++ {
		clicked := 0
		if rand.Float64() < 0.2 { // 20%点击率随机分布
			clicked = 1
		}
		writer.Write([]string{
			"A" + string(i+'0'),
			"U" + string(rand.Intn(1000)+'0'),
			cats[rand.Intn(len(cats))],
			devices[rand.Intn(len(devices))],
			regions[rand.Intn(len(regions))],
			string(clicked + '0'),
		})
	}
}
