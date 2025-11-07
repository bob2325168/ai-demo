# ctr_multimodal_xgb_full.py
# 支持文字 + 图片 + 视频 的多模态 CTR 预测系统
# --------------------------------------------------------------
# 安装依赖:
# pip install torch transformers xgboost scikit-learn pandas numpy matplotlib pillow opencv-python tqdm

import os, cv2, json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from datetime import datetime
from PIL import Image
import matplotlib.pyplot as plt
from transformers import (
    AutoTokenizer, AutoModel,
    CLIPProcessor, CLIPModel,
    VideoMAEFeatureExtractor, VideoMAEModel
)
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss, precision_score, roc_curve

# --------------------------------------------------------------
# 1️⃣ 模拟广告数据（包含文字、图片、视频）
# --------------------------------------------------------------
np.random.seed(42)
N = 200   # 减少数据量方便展示
df = pd.DataFrame({
    "ad_id":[f"A{i}" for i in range(N)],
    "text": np.random.choice([
        "限时优惠，学生专属折扣！",
        "新品发布，高性能旗舰手机",
        "家庭好物，品质生活",
        "美味零食，买一送一",
        "节能电器，绿色生活"
    ], N),
    "image_path": np.random.choice(["img1.jpg","img2.jpg","img3.jpg"],N),
    "video_path": np.random.choice(["video1.mp4","video2.mp4"],N),
    "category": np.random.choice(["tech","beauty","home","food"],N),
    "device": np.random.choice(["mobile","desktop"],N),
    "region": np.random.choice(["north","south","east","west"],N),
    "hour": np.random.randint(0,24,N)
})

def calc_click_prob(row):
    p = 0.05
    if row["category"]=="food": p += 0.15
    elif row["category"]=="beauty": p += 0.10
    if row["device"]=="mobile": p += 0.10
    if 18 <= row["hour"] <= 23: p += 0.10
    return np.random.binomial(1,p=min(p,0.85))
df["clicked"] = df.apply(calc_click_prob,axis=1)
print(df["clicked"].value_counts(normalize=True))

# --------------------------------------------------------------
# 2️⃣ 加载多模态编码模型
# --------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] 使用设备: {device}")

# 文案编码器
tok = AutoTokenizer.from_pretrained("moka-ai/m3e-base")
txt_model = AutoModel.from_pretrained("moka-ai/m3e-base").to(device)

# 图像编码器
clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)

# 视频编码器
vid_proc = VideoMAEFeatureExtractor.from_pretrained("MCG-NJU/videomae-base")
vid_model = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base").to(device)

# --------------------------------------------------------------
# 3️⃣ 嵌入生成函数
# --------------------------------------------------------------
def get_text_emb(text):
    with torch.no_grad():
        tok_in = tok(text, return_tensors="pt", truncation=True, max_length=128).to(device)
        emb = txt_model(**tok_in).last_hidden_state.mean(dim=1)
    return emb.cpu().numpy()[0]

def get_image_emb(img_path):
    try:
        image = Image.open(img_path).convert("RGB")
    except:
        return np.zeros(512)
    with torch.no_grad():
        inputs = clip_proc(images=image, return_tensors="pt").to(device)
        emb = clip_model.get_image_features(**inputs)
    return emb.cpu().numpy()[0]

def get_video_emb(video_path):
    frames = []
    cap = cv2.VideoCapture(video_path)
    for _ in range(8):  # 取8帧采样
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    if len(frames)==0: return np.zeros(768)
    inputs = vid_proc(frames, return_tensors="pt").to(device)
    with torch.no_grad():
        emb = vid_model(**inputs).last_hidden_state.mean(dim=1)
    return emb.cpu().numpy()[0]

# --------------------------------------------------------------
# 4️⃣ 批量生成嵌入并缓存
# --------------------------------------------------------------
CACHE_PATH="multi_embeddings.npy"
if os.path.exists(CACHE_PATH):
    print(f"[INFO] 检测到缓存 {CACHE_PATH}，加载中 ...")
    embed_matrix = np.load(CACHE_PATH)
else:
    print("[INFO] 开始生成多模态嵌入 ...")
    embeddings=[]
    for i,row in tqdm(df.iterrows(),total=len(df),desc="Embedding"):
        t = get_text_emb(row["text"])
        img = get_image_emb(row["image_path"])
        vid = get_video_emb(row["video_path"])
        all_vec = np.concatenate([t,img,vid])
        embeddings.append(all_vec)
    embed_matrix = np.array(embeddings)
    np.save(CACHE_PATH,embed_matrix)
    print("[INFO] 嵌入生成完成并缓存 ✅")

print("嵌入矩阵维度:",embed_matrix.shape)

# --------------------------------------------------------------
# 5️⃣ 训练 XGBoost CTR 模型
# --------------------------------------------------------------
structured = pd.get_dummies(df[["category","device","region","hour"]])
X_total = np.concatenate([structured.values, embed_matrix], axis=1)
y = df["clicked"].values

X_train, X_val, y_train, y_val = train_test_split(X_total,y,test_size=0.25,random_state=42)
print("[INFO] 开始训练 XGBoost CTR 模型 ...")
model_ctr = XGBClassifier(
    max_depth=6,n_estimators=200,learning_rate=0.05,
    subsample=0.8,colsample_bytree=0.8,eval_metric="logloss"
)
model_ctr.fit(X_train,y_train)
print("[INFO] 训练完成 ✅")

# --------------------------------------------------------------
# 6️⃣ 模型评估与可视化
# --------------------------------------------------------------
prob = model_ctr.predict_proba(X_val)[:,1]
labels = (prob>0.5).astype(int)
auc=roc_auc_score(y_val,prob)
logloss=log_loss(y_val,prob)
precision=precision_score(y_val,labels)
print(f"\n=== CTR 模型评估结果 ===\nAUC={auc:.3f}  LogLoss={logloss:.3f}  Precision={precision:.3f}")

fpr,tpr,_=roc_curve(y_val,prob)
plt.figure(figsize=(9,4))
plt.subplot(1,2,1)
plt.plot(fpr,tpr,label=f"AUC={auc:.3f}",color='blue')
plt.plot([0,1],[0,1],'--',color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.subplot(1,2,2)
plt.hist(prob,bins=30,color="#6ab7ff",alpha=0.8)
plt.title("Predicted CTR Probability Distribution")
plt.xlabel("Predicted CTR")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# --------------------------------------------------------------
# 7️⃣ 报告与模型保存
# --------------------------------------------------------------
timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
report={
    "time":timestamp,
    "samples":len(df),
    "metrics":{"AUC":round(auc,3),"LogLoss":round(logloss,3),"Precision":round(precision,3)},
    "note":"嵌入通过 M3E+CLIP+VideoMAE 模型生成"
}
with open("ctr_multimodal_report.json","w",encoding="utf-8") as f:
    json.dump(report,f,ensure_ascii=False,indent=4)
print("✅ 已生成模型报告 ctr_multimodal_report.json")
model_ctr.save_model("ctr_multimodal_xgb.json")
print("✅ 模型已保存 ctr_multimodal_xgb.json")