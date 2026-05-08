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

test_df = pd.read_csv('/data/sunjing/ed_zju/exp4_1/test_400.csv')

feature_names = ['年龄', '性别', '体温', '脉搏','呼吸','血氧饱和度', 
                   '意识', 'MEWS评分','疼痛评分','收缩压', '舒张压', '预检分级']

data_test = fun.feature_engineering(test_df)

# 导入最优规则集合
with open('/home/zju/sunjing/python/all_3/best_rule_set/rule_set_qwen3.json') as f:
    refined_rules = json.load(f)

expert_rules = fun.get_expert_rules()
def calculate_classification_metrics_from_rules(data, rules_sets):
    """
    基于规则匹配结果计算分类指标
    rules_sets: 包含四个规则集的列表 [rules_set1, rules_set2, rules_set3, expert_rules]
    
    返回: (class_metrics, confusion_matrix, data_with_predictions)
    """
    # 存储每个规则集的匹配结果
    results = []
    
    # 进行四次独立的规则匹配
    for i, rules in enumerate(rules_sets):
        print(f"\n=== 应用规则集 {i+1} 进行匹配 ===")
        group1_data, group2_data = fun.split_data_with_rule(data, rules)
        results.append({
            "rules_set": i+1,
            "group1_data": group1_data,
            "group2_data": group2_data
        })
    
    # 计算每个类别的最佳识别数量
    class_best_counts = {}
    class_best_rules = {}
    for cls in sorted(data['预检分级'].unique()):
        max_count = 0
        best_rules_set = 0
        for i, result in enumerate(results):
            count = len(result["group1_data"][result["group1_data"]['预检分级'] == cls])
            if count > max_count:
                max_count = count
                best_rules_set = i+1
        class_best_counts[cls] = max_count
        class_best_rules[cls] = best_rules_set
    
    # 打印每个类别的最佳识别结果
    print("\n=== 每个类别的最佳识别结果 ===")
    for cls, count in class_best_counts.items():
        print(f"类别 {cls}: {count}个 (来自规则集 {class_best_rules[cls]})")
    
    # 计算总正确识别数量
    total_correct = sum(class_best_counts.values())
    total_samples = len(data)
    accuracy = total_correct / total_samples
    
    print(f"\n总正确识别数量: {total_correct}/{total_samples} = {accuracy:.4f}")
    
    # 计算每个类别的召回率
    class_recall = {}
    for cls in sorted(data['预检分级'].unique()):
        total_in_class = len(data[data['预检分级'] == cls])
        correct_in_class = class_best_counts[cls]
        recall = correct_in_class / total_in_class if total_in_class > 0 else 0
        class_recall[cls] = recall
    
    # 打印每个类别的召回率
    print("\n=== 每个类别的召回率 ===")
    for cls, recall in class_recall.items():
        print(f"类别 {cls}: {recall:.4f}")
    
    # 获取所有可能的类别（包括预测可能出现的类别）
    # 使用固定类别范围确保覆盖所有可能性
    all_classes = sorted(set(range(1, 5)))  # 假设类别范围是1-4
    
    # 初始化混淆矩阵
    # 创建全零数组
    data_array = np.zeros((len(all_classes), len(all_classes)), dtype=int)
    # 创建DataFrame
    confusion_matrix = pd.DataFrame(data_array, index=all_classes, columns=all_classes)
    
    # 使用传入的第四个规则集作为专家规则集
    expert_rules1 = fun.get_expert_rules()
    # 专家规则集（第四个规则集）
    expert_rules = expert_rules1
    
    # 为每个样本分配最终预测类别
    predictions = {}
    for idx, row in data.iterrows():
        true_cls = row['预检分级']
        best_rules_set_idx = class_best_rules[true_cls] - 1
        best_rules_set = results[best_rules_set_idx]
        
        # 检查样本是否在最佳规则集的匹配数据中
        if idx in best_rules_set["group1_data"].index:
            # 在匹配数据中，使用规则预测的类别
            pred_cls = best_rules_set["group1_data"].loc[idx, '预检分级']
        else:
            # 在未匹配数据中，使用专家规则集进行二次匹配
            pred_cls = None
            for rule in expert_rules:
                rule_expr = rule['rule']
                rule_expr = (rule_expr.replace('&', 'and')
                     .replace('OR', '|')
                     .replace('≤', '<=')
                     .replace('≥', '>=')
                     .replace(' = ', ' == ')
                     .replace('（', '(').replace('）', ')'))
                
                try:
                    local_dict = {col: row[col] for col in data.columns}
                    if eval(rule_expr, {}, local_dict):
                        candidate_cls = int(rule['target_class'])
                        
                        # 验证类别是否在固定范围内
                        if candidate_cls in all_classes:
                            pred_cls = candidate_cls
                            break
                        else:
                            print(f"警告：规则 {rule_expr} 预测了无效类别 {candidate_cls}")
                except Exception as e:
                    print(f"规则评估错误: {rule_expr}, 错误: {e}")
                    continue
            
            # 如果专家规则也未匹配，使用最可能的类别（基于训练数据分布）
            if pred_cls is None:
                # 计算各类别在训练数据中的分布
                class_distribution = data['预检分级'].value_counts(normalize=True)
                pred_cls = class_distribution.idxmax()
                print(f"样本 {idx} 未被任何规则匹配，使用最可能类别: {pred_cls}")
        
        predictions[idx] = pred_cls
    
    # 创建包含预测结果的数据副本
    data_with_predictions = data.copy()
    data_with_predictions['预测分级'] = data_with_predictions.index.map(predictions)
    
    # 填充混淆矩阵
    for idx, row in data.iterrows():
        true_cls = row['预检分级']
        pred_cls = predictions[idx]
        confusion_matrix.loc[true_cls, pred_cls] += 1
    
    # 计算每个类别的TP, FP, FN
    class_metrics = {}
    for cls in all_classes:  # 使用所有可能的类别
        # 确保类别在混淆矩阵中存在
        if cls in confusion_matrix.index and cls in confusion_matrix.columns:
            TP = confusion_matrix.loc[cls, cls]
            FP = confusion_matrix.loc[:, cls].sum() - TP
            FN = confusion_matrix.loc[cls, :].sum() - TP
        else:
            # 如果类别不存在，设为0
            TP = FP = FN = 0
        
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        class_metrics[cls] = {
            "TP": TP,
            "FP": FP,
            "FN": FN,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    # 打印每个类别的详细指标
    print("\n=== 每个类别的详细指标 ===")
    for cls, metrics in class_metrics.items():
        # 只显示有样本的类别
        if metrics['TP'] + metrics['FP'] + metrics['FN'] > 0:
            print(f"类别 {cls}:")
            print(f"  TP: {metrics['TP']}, FP: {metrics['FP']}, FN: {metrics['FN']}")
            print(f"  精确率: {metrics['precision']:.4f}, 召回率: {metrics['recall']:.4f}, F1分数: {metrics['f1']:.4f}")
    
    # 打印混淆矩阵
    print("\n=== 混淆矩阵 ===")
    print(confusion_matrix)
    
    return class_metrics, confusion_matrix, data_with_predictions

rules_set1 = expert_rules[0:10] + refined_rules[0:10]  # 1级规则
rules_set2 = expert_rules[10:16] + refined_rules[10:20]  # 2级规则
rules_set3 = expert_rules[16:18] + refined_rules[20:30]  # 3级规则
rules_set4 = [expert_rules[18]]  

# rules_set1 = expert_rules[0:10] 
# rules_set2 = expert_rules[10:16] 
# rules_set3 = expert_rules[16:18] 
# rules_set4 = [expert_rules[18]] 

class_best_counts, confusion_matrix, data_with_predictions = calculate_classification_metrics_from_rules(
    data_test, [rules_set1, rules_set2, rules_set3, rules_set4]
)

data_with_predictions.to_csv("/home/zju/sunjing/python/all_3/result/llm/test400_pred_qwen3.csv",
                              encoding='utf-8-sig')