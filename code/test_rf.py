import time
import numpy as np
import pandas as pd
import json
import torch
import torch.nn as nn
import function.Functions as fun
import function.RuleFunctions as rfun
import function.ModelFunctions as mfun
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from openai import OpenAI
warnings.filterwarnings('ignore')
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

# 读取数据
df = pd.read_csv("/data/sunjing/ed_zju/exp4_1/test_400.csv")

# 特征列
feature_cols = ['年龄', '性别', '体温', '脉搏','呼吸','血氧饱和度',
                '意识', 'MEWS评分','疼痛评分','收缩压', '舒张压']

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """特征工程"""
    print("执行特征工程...")
    consciousness_map = {
        'A': 0, 'V': 1, 'P': 2, 'U': 3
    }
    df['意识'] = df['意识'].map(consciousness_map).fillna(0)
    
    return df

df = feature_engineering(df)

X = df[feature_cols]
y = df['预检分级'].astype(int)  

import pickle
import numpy as np
import joblib

# 加载模型
MODEL_PATH = '/data/sunjing/ed_zju/models/random_forest_triage_best.pkl'

loaded_data = joblib.load(MODEL_PATH)
model = loaded_data['model'] 

prediction = model.predict(X)
def save_predictions(predictions, y, filename='predictions.csv'):
    # 确保predictions和y是numpy数组
    pred_array = np.array(predictions)
    y_array = np.array(y)
    
    # 展平predictions如果是(1, 200)形状
    if pred_array.ndim > 1:
        pred_array = pred_array.flatten()
    
    # 创建DataFrame
    df = pd.DataFrame({
        '预测分级': pred_array,
        '预检分级': y_array
    })
    
    # 保存为CSV
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f'已保存到: {filename}')
    return df

# 使用示例
# predictions1 = np.array([[prediction]])  # (1, 200)或(200,)
# y = [标签列表]  # (200,)
save_predictions(prediction, y, './result/llm/test400_pred_rf.csv')

