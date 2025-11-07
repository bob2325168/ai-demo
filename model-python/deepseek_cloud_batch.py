from openai import OpenAI
import numpy as np
import pandas as pd
import os
from tqdm import tqdm

# 初始化 DeepSeek 云端客户端
client = OpenAI(
    api_key="YOUR_DEEPSEEK_API_KEY",           # 替换为你的实际密钥
    base_url="https://api.deepseek.com/v1"     # 按实际服务地址配置
)

def batch_get_embeddings(text_list, model_name="deepseek-embedding", batch_size=32):
    """
    批量获取文本嵌入向量
    :param text_list: 文案列表
    :param model_name: 使用的 embedding 模型名
    :param batch_size: 每批请求条数
    :return: np.ndarray 嵌入向量矩阵
    """
    all_embeddings = []
    for i in tqdm(range(0, len(text_list), batch_size), desc="Batch embedding"):
        batch = text_list[i:i + batch_size]
        try:
            resp = client.embeddings.create(
                model=model_name,
                input=batch
            )
            batch_embeddings = [item.embedding for item in resp.data]
            all_embeddings.extend(batch_embeddings)
        except Exception as e:
            print(f"[ERROR] 批次 {i} 调用失败: {e}")
    return np.array(all_embeddings)


def generate_and_cache_embeddings(df, cache_path="deepseek_embeddings.npy"):
    """
    读取或生成广告文案嵌入矩阵
    """
    if os.path.exists(cache_path):
        print(f"[INFO] 检测到缓存文件: {cache_path}，直接加载。")
        embeddings = np.load(cache_path)
    else:
        print("[INFO] 未检测到缓存，开始调用 DeepSeek 云接口批量生成嵌入 ...")
        text_list = df["text"].tolist()
        embeddings = batch_get_embeddings(text_list)
        np.save(cache_path, embeddings)
        print(f"[INFO] 已生成并保存嵌入文件: {cache_path}")
    return embeddings