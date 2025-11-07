# ctr_deepseek_xgb_full.py
# DeepSeek‑V2 + XGBoost 多模态 CTR 预测架构（逻辑改进版）
# 安装依赖: pip install pandas numpy scikit-learn xgboost matplotlib

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss, precision_score, roc_curve
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import json
from datetime import datetime

# ---------------------------------------
# 1️⃣ 模拟广告数据（带点击逻辑）
# ---------------------------------------
np.random.seed(42)
N = 3000
df = pd.DataFrame({
    "ad_id": [f"A{i}" for i in range(N)],
    "text": np.random.choice([
        "限时优惠，学生专属折扣！",
        "新品发布，高性能旗舰手机",
        "家庭好物，品质生活",
        "美味零食，买一送一",
        "节能电器，绿色生活"
    ], N),
    "image_path": np.random.choice(["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"], N),
    "video_path": np.random.choice(["video1.mp4", "video2.mp4", "video3.mp4"], N),
    "category": np.random.choice(["tech", "beauty", "home", "food"], N),
    "device": np.random.choice(["mobile", "desktop"], N),
    "region": np.random.choice(["north", "south", "east", "west"], N),
    "hour": np.random.randint(0, 24, N)
})

# 点击率与类目、设备、时间有关
def calc_click_prob(row):
    p = 0.05
    if row["category"] == "food":      # 美食易点击
        p += 0.15
    elif row["category"] == "beauty":
        p += 0.10
    if row["device"] == "mobile":      # 移动端点击高
        p += 0.10
    if 18 <= row["hour"] <= 23:        # 晚上点击高
        p += 0.10
    return np.random.binomial(1, p=min(p, 0.85))

df["clicked"] = df.apply(calc_click_prob, axis=1)
print("点击样本占比：")
print(df["clicked"].value_counts(normalize=True))

# ---------------------------------------
# 2️⃣ 模拟 DeepSeek‑V2 多模态嵌入向量
# ---------------------------------------
# 实际项目替换为 DeepSeek‑V2 encode(text=image=video=...)
emb_dim = 512
df["embedding"] = df["text"].apply(lambda _: np.random.randn(emb_dim))

# ---------------------------------------
# 3️⃣ 特征融合（结构化 + 嵌入）
# ---------------------------------------
structured = pd.get_dummies(df[["category", "device", "region", "hour"]])
embed_matrix = np.vstack(df["embedding"].values)
X_total = np.concatenate([structured.values, embed_matrix], axis=1)
y = df["clicked"].values

X_train, X_val, y_train, y_val = train_test_split(X_total, y, test_size=0.25, random_state=42)

# ---------------------------------------
# 4️⃣ 训练 XGBoost CTR 模型
# ---------------------------------------
print("[INFO] 开始训练 XGBoost CTR 模型 ...")
model_ctr = XGBClassifier(
    max_depth=6,
    n_estimators=200,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss"
)
model_ctr.fit(X_train, y_train)
print("[INFO] 训练完成 ✅")

# ---------------------------------------
# 5️⃣ 模型评估
# ---------------------------------------
prob = model_ctr.predict_proba(X_val)[:, 1]
label = (prob > 0.5).astype(int)

auc = roc_auc_score(y_val, prob)
logloss = log_loss(y_val, prob)
precision = precision_score(y_val, label)

print("\n=== CTR 模型评估结果 ===")
print(f"AUC       = {auc:.3f}")
print(f"LogLoss   = {logloss:.3f}")
print(f"Precision = {precision:.3f}")

# ---------------------------------------
# 6️⃣ ROC 曲线与点击概率分布
# ---------------------------------------
fpr, tpr, _ = roc_curve(y_val, prob)
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}", color="blue")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.subplot(1, 2, 2)
plt.hist(prob, bins=30, color="#6ab7ff", alpha=0.8)
plt.title("Predicted CTR Probability Distribution")
plt.xlabel("Predicted CTR")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# ---------------------------------------
# 7️⃣ 报告文件输出
# ---------------------------------------
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
report = {
    "time": timestamp,
    "samples": len(df),
    "metrics": {
        "AUC": round(auc, 3),
        "LogLoss": round(logloss, 3),
        "Precision": round(precision, 3)
    },
    "note": "嵌入向量为模拟数据；可替换为真实 DeepSeek‑V2 输出。"
}
with open("ctr_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=4)
print("\n✅ 已生成报告: ctr_report.json")

# ---------------------------------------
# 8️⃣ 模型保存
# ---------------------------------------
model_ctr.save_model("ctr_model_deepseek_xgb.json")
print("✅ 模型已保存: ctr_model_deepseek_xgb.json")