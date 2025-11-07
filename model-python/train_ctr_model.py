import pandas as pd
import xgboost as xgb
import joblib

# 加载数据
df = pd.read_csv("../data/ads.csv")
X = pd.get_dummies(df[["category", "device", "region"]])
y = df["clicked"]

# 训练模型
model = xgb.XGBClassifier(max_depth=5, n_estimators=100, learning_rate=0.1)
model.fit(X, y)
joblib.dump(model, "ctr_model.joblib")
print("✅ 模型已训练完成并保存")