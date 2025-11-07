from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()
model = joblib.load("ctr_model.joblib")

@app.post("/predict_ctr")
def predict_ctr(features: dict):
    df = pd.DataFrame([features])
    X = pd.get_dummies(df)
    # 确保输入列对齐
    X = X.reindex(columns=model.get_booster().feature_names, fill_value=0)
    ctr_pred = model.predict_proba(X)[0][1]
    return {"ctr": float(ctr_pred)}