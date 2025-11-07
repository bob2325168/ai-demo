package api

import (
	"bytes"
	"encoding/json"
	"net/http"
)

func PredictCTR(features map[string]string) (float64, error) {
	jsonData, _ := json.Marshal(features)
	resp, err := http.Post("http://localhost:8000/predict_ctr", "application/json", bytes.NewBuffer(jsonData))
	if err != nil {
		return 0.0, err
	}
	defer resp.Body.Close()
	var result CTRResponse
	json.NewDecoder(resp.Body).Decode(&result)
	return result.CTR, nil
}
