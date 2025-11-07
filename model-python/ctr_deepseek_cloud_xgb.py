# ctr_deepseek_xgb_full.py
# DeepSeek‑V2 + XGBoost 多模态 CTR 预测系统（云接口版）
#

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss, precision_score, roc_curve
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import json
from datetime import datetime
import os
from tqdm import tqdm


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

def calc_click_prob(row):
    """根据类目、设备、时间生成点击概率"""
    p = 0.05
    if row["category"] == "food":
        p += 0.15
    elif row["category"] == "beauty":
        p += 0.10
    if row["device"] == "mobile":
        p += 0.10
    if 18 <= row["hour"] <= 23:
        p += 0.10
    return np.random.binomial(1, p=min(p, 0.85))

df["clicked"] = df.apply(calc_click_prob, axis=1)
print("点击样本占比：")
print(df["clicked"].value_counts(normalize=True))


# ⚠️ 真实项目请使用有效 API Key，这里为示意代码
from openai import OpenAI

def batch_get_embeddings(text_list, model_name="deepseek-embedding", batch_size=32):
    """批量调用 DeepSeek 云接口获取嵌入"""
    client = OpenAI(
        api_key="YOUR_DEEPSEEK_API_KEY",       # 替换为你的真实 key
        base_url="https://api.deepseek.com/v1" # 根据实际情况修改
    )
    all_embeddings = []
    for i in tqdm(range(0, len(text_list), batch_size), desc="Batch embedding"):
        batch = text_list[i:i + batch_size]
        try:
            # 云端调用生成批量嵌入
            resp = client.embeddings.create(model=model_name, input=batch)
            batch_embeddings = [item.embedding for item in resp.data]
            all_embeddings.extend(batch_embeddings)
        except Exception as e:
            print(f"[ERROR] 批次 {i} 调用失败: {e}")
            # 出错时生成随机向量作为占位
            all_embeddings.extend(list(np.random.randn(len(batch), 512)))
    return np.array(all_embeddings)

def generate_and_cache_embeddings(df, cache_path="deepseek_embeddings.npy"):
    """检测缓存文件，否则调用云接口并保存嵌入"""
    if os.path.exists(cache_path):
        print(f"[INFO] 检测到缓存文件: {cache_path}，直接加载。")
        embeddings = np.load(cache_path)
    else:
        print("[INFO] 未检测到缓存，开始调用云接口生成嵌入 ...")
        text_list = df["text"].tolist()
        embeddings = batch_get_embeddings(text_list)
        np.save(cache_path, embeddings)
        print(f"[INFO] 已生成并保存嵌入文件: {cache_path}")
    return embeddings

# 调用云接口或加载缓存
embed_matrix = generate_and_cache_embeddings(df)

# ========================================================================
# 3️⃣ 特征融合与模型训练
# ========================================================================
structured = pd.get_dummies(df[["category", "device", "region", "hour"]])
X_total = np.concatenate([structured.values, embed_matrix], axis=1)
y = df["clicked"].values

X_train, X_val, y_train, y_val = train_test_split(X_total, y, test_size=0.25, random_state=42)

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

# ========================================================================
# 4️⃣ 模型评估与可视化
# ========================================================================
prob = model_ctr.predict_proba(X_val)[:, 1]
labels = (prob > 0.5).astype(int)

auc = roc_auc_score(y_val, prob)
logloss = log_loss(y_val, prob)
precision = precision_score(y_val, labels)

print("\n=== CTR 模型评估结果 ===")
print(f"AUC       = {auc:.3f}")
print(f"LogLoss   = {logloss:.3f}")
print(f"Precision = {precision:.3f}")

# 绘制 ROC 曲线与预测概率分布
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

# ========================================================================
# 5️⃣ 报告生成与模型保存
# ========================================================================
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
report = {
    "time": timestamp,
    "samples": len(df),
    "metrics": {
        "AUC": round(auc, 3),
        "LogLoss": round(logloss, 3),
        "Precision": round(precision, 3)
    },
    "note": "嵌入向量来源于 DeepSeek 云接口；若离线运行则为占位模拟数据。"
}
with open("ctr_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=4)
print("\n✅ 已生成模型报告: ctr_report.json")

model_ctr.save_model("ctr_model_deepseek_xgb.json")
print("✅ 模型已保存: ctr_model_deepseek_xgb.json")