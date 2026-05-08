import numpy as np
import pandas as pd
import json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from treeinterpreter import treeinterpreter as ti
from collections import Counter

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:  
    """特征工程：示例性将 '意识' 编码为数值，按需扩展"""  
    print("执行特征工程...")  
    df = df.copy()  
    consciousness_map = {  
        'A': 0, 'V': 1, 'P': 2, 'U': 3 
    }  
    if '意识' in df.columns:  
        df['意识'] = df['意识'].map(consciousness_map).fillna(0).astype(int)  
    else:  
        print("警告：DataFrame 中未找到列 '意识'，请确认列名")  
    return df  

def safe_train_test_split(X, y, test_size, random_state, stratify=True):
    """
    安全的数据划分函数，处理样本数量不足的情况
    """
    # 检查每个类别的样本数量
    class_counts = Counter(y)
    min_samples = min(class_counts.values())
    
    # 如果最小样本数小于2或者测试集比例会导致某些类别没有样本，则不使用分层抽样
    if min_samples < 2 or any(count * test_size < 1 for count in class_counts.values()):
        print(f"警告: 某些类别样本数量不足，不使用分层抽样")
        stratify = False
    
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if stratify else None
    )

def split_and_combine_data(df1, label_col, feature_cols, random_state=42):
    """
    按照要求划分和合并数据集，处理样本数量不足的情况
    """
    # 计算df1的分割比例
    df1_train_ratio = 0.8
    df1_val_ratio = 0.1
    df1_test_ratio = 0.1
    
    # 分割df1
    X1 = df1[feature_cols]
    y1 = df1[label_col]
    
    # 第一次分割：分出测试集
    X1_train_val, X1_test, y1_train_val, y1_test = safe_train_test_split(
        X1, y1, test_size=df1_test_ratio, random_state=random_state)
    
    # 第二次分割：分出训练集和验证集
    val_ratio_adjusted = df1_val_ratio / (df1_train_ratio + df1_val_ratio)
    X1_train, X1_val, y1_train, y1_val = safe_train_test_split(
        X1_train_val, y1_train_val, test_size=val_ratio_adjusted, random_state=random_state)
    
    # 返回结果
    return X1_train, X1_val, X1_test, y1_train, y1_val, y1_test

from sklearn.preprocessing import LabelEncoder
def encode_labels(y_train, y_val, y_test1, y_test2):
    """
    将标签编码为从0开始的整数
    """
    # 创建标签编码器
    le = LabelEncoder()
    
    # 使用训练集拟合编码器
    y_train_encoded = le.fit_transform(y_train)
    
    # 转换其他标签
    y_val_encoded = le.transform(y_val)
    y_test1_encoded = le.transform(y_test1)
    y_test2_encoded = le.transform(y_test2)
    
    # 打印映射关系以便调试
    print("标签映射关系:")
    for original, encoded in zip(le.classes_, range(len(le.classes_))):
        print(f"{original} -> {encoded}")
    
    return y_train_encoded, y_val_encoded, y_test1_encoded, y_test2_encoded, le

def train_and_evaluate(model, X_train, X_val, X_test1,  y_train, y_val, y_test1):
    """
    训练模型并评估性能
    
    参数:
    model: 机器学习模型
    X_train, y_train: 训练集特征和标签
    X_val, y_val: 验证集特征和标签
    X_test1, y_test1: 第一个测试集特征和标签
    X_test2, y_test2: 第二个测试集特征和标签
    
    返回:
    验证集准确率和两个测试集的准确率
    """
    # 训练模型
    model.fit(X_train, y_train)
    
    # 预测验证集
    y_val_pred = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, y_val_pred)
    
    # 预测测试集1
    y_test1_pred = model.predict(X_test1)
    test1_accuracy = accuracy_score(y_test1, y_test1_pred)

    
    return val_accuracy, test1_accuracy, y_val_pred,y_test1_pred

import os  
from typing import List, Dict  

def collect_misclassified_cases(model, X_val: pd.DataFrame, y_val: pd.Series,  
                                feature_cols: List[str], label_col: str, top_k_per_case=50) -> Dict[int, pd.DataFrame]:  
    """  
    收集验证集上的错误分类案例，返回字典 keyed by true_label：  
      miscases_by_true_label[true_label] = DataFrame (包含原始字段、特征、true/predicted)  
    要求：  
      - original_sampled_df 是在进行 train_test_split 前的 sampled DataFrame（未重置索引），  
        且 train_test_split 在内部没有重置索引，这样 X_val 的索引能直接对应 original_sampled_df 的索引。  
      - feature_cols 是特征列名列表  
    """  
    print("收集错误分类案例...")  
    # 预测  
    preds = model.predict(X_val)  
    # 构造 val dataframe，其中保留原始索引以与 original_sampled_df 对齐  
    val_df = X_val.copy()  
    val_df = val_df.reset_index()  # 这一列名为 'index'，包含 original_sampled_df 的 index  
    val_df = val_df.rename(columns={'index': '_orig_index'})  
    # y_val 也要对应索引和值  
    if isinstance(y_val, pd.Series):  
        y_val_reset = y_val.reset_index().rename(columns={'index': '_orig_index', y_val.name: 'true_level'})  
    else:  
        # 如果 y_val 是 numpy array 或其他，直接构造  
        y_val_reset = pd.DataFrame({'_orig_index': X_val.index, 'true_level': np.array(y_val)})  
    preds_df = pd.DataFrame({'_orig_index': X_val.index, 'predicted_level': preds})  
    # 合并  
    merged = val_df.merge(y_val_reset, on='_orig_index')  
    merged = merged.merge(preds_df, on='_orig_index')  
    # 将原始字段拼接回来（例如 主诉、其他文本字段），从 original_sampled_df 中取出对应行  
    # original_sampled_df 必须含有那些原始字段（未做 iloc 切片）  
    original_cols = [c for c in X_val.columns if c not in feature_cols]  # 原始非特征字段  
    # 取出对应的原始行  
    orig_subset = X_val.loc[merged['_orig_index'], original_cols].reset_index(drop=True)  
    merged = pd.concat([merged.reset_index(drop=True), orig_subset], axis=1)  

    # 现在筛选误判：predicted != true  
    mis_mask = merged['predicted_level'] != merged['true_level']  
    mis_df = merged[mis_mask].copy()  
    print(f"验证集中共发现 {len(mis_df)} 个被误判样本（predicted != true）")  

    # 按真标签分组，返回每个真标签对应的 DataFrame（限制每类最多 top_k_per_case 条）  
    miscases_by_true_label = {}  
    
    # 获取所有唯一的真实标签（过滤 NaN）
    unique_true_labels = mis_df['true_level'].dropna().unique()
    
    for true_label in sorted(unique_true_labels):  
        # 确保 true_label 不是 NaN
        if pd.isna(true_label):
            continue
            
        try:
            # 尝试转换为整数
            true_label_int = int(true_label)
        except (ValueError, TypeError):
            print(f"警告: 无法将标签 {true_label} 转换为整数，跳过")
            continue
            
        sub = mis_df[mis_df['true_level'] == true_label].copy()  
        # 可以进一步分为：被高估（pred>true）、被低估（pred<true）、错分类为特定类等  
        # 这里只返回全部错分样本（可按需扩展）  
        sub = sub.sort_values(by='predicted_level')  # 可按任意策略排序  
        miscases_by_true_label[true_label_int] = sub.head(top_k_per_case).reset_index(drop=True)  
        print(f"真标签 {true_label_int}： {len(sub)} 个误判，返回 top {min(len(sub), top_k_per_case)} 条")    

    return miscases_by_true_label  


def get_expert_rules():
    """
    返回专家规则
    """
    expert_rules = []
    # 规则1的拆分
    rule1_conditions = [
        "呼吸 <= 8",
        "呼吸 > 30",
        "脉搏 <= 40",
        "脉搏 > 180",
        "收缩压 < 70",
        "收缩压 >= 220",
        "体温 < 32",
        "体温 > 41",
        "MEWS评分 >= 6",
        "血氧饱和度 < 80"
    ]

    for condition in rule1_conditions:
        expert_rules.append({
            "rule": condition,
            "target_class": "1"
        })

    # 规则2的拆分
    rule2_conditions = [
        "(脉搏 >= 41 & 脉搏 <= 50)",
        "(脉搏 >= 141 & 脉搏 <= 180)",
        "(收缩压 >= 200 & 收缩压 <= 219)",
        "(MEWS评分 >= 4 & MEWS评分 <= 5)",
        "(血氧饱和度 >= 80 & 血氧饱和度 <= 89)",
        "(疼痛评分 >= 7 & 疼痛评分 <= 10)"
    ]
    rule3_conditions = [
        "(MEWS评分 >= 2 & MEWS评分 <= 3)",
        "(疼痛评分 >= 4 & 疼痛评分 <= 6)"
    ]
    rule4_conditions = [
        "(MEWS评分 <= 1.5)"
    ]
    for condition in rule2_conditions:
        expert_rules.append({
            "rule": condition,
            "target_class": "2"
        })
    for condition in rule3_conditions:
        expert_rules.append({
            "rule": condition,
            "target_class": "3"
        })
    for condition in rule4_conditions:
        expert_rules.append({
            "rule": condition,
            "target_class": "4"
        })
    
    return expert_rules

def split_data_with_rule(data, rules):
    """
    应用带优先级的规则（level值越小优先级越高），每个人只匹配一次规则（最高优先级）
    返回两个分组掩码：
        group1_mask: 规则匹配的target_class与样本的'预检分级'相同的样本
        group2_mask: 其他所有样本（包括未匹配和匹配但分类不同的样本）
    """
    processed_rules = [dict(rule) for rule in rules]  # 浅拷贝字典
    for rule in processed_rules:
        # 将target_class转换为整数
        rule['target_class'] = int(rule['target_class'])
    # 按优先级排序（level升序，值越小优先级越高）
    sorted_rules = sorted(processed_rules, key=lambda x: x['target_class'])
    
    # 初始化结果：每个人最终匹配的规则索引（0表示未匹配）
    rule_matches = np.zeros(data.shape[0], dtype=int)  # 存储匹配的规则索引（从1开始）
    priority_levels = np.zeros(data.shape[0], dtype=int)  # 存储匹配的规则级别
    
    feature_columns = ['年龄', '性别', '体温', '脉搏', '呼吸', '血氧饱和度', '意识',
                       'MEWS评分', '疼痛评分', '收缩压', '舒张压']
    # 创建未匹配样本的掩码（初始所有样本都未匹配）
    unmatched_mask = np.ones(data.shape[0], dtype=bool)
    
    for i, rule_data in enumerate(sorted_rules):
        rule_expr = rule_data['rule']
        rule_level = rule_data['target_class']
        
        # 转换规则表达式为可执行格式
        rule_expr = (rule_expr.replace('AND', '&')
                     .replace('OR', '|')
                     .replace('≤', '<=')
                     .replace('≥', '>=')
                     .replace(' = ', ' == ')
                     .replace('（', '(').replace('）', ')'))
        
        try:
            local_dict = {col: data[col] for col in feature_columns}
            # 计算当前规则匹配的样本
            current_mask = data.eval(rule_expr, local_dict=local_dict)
            
            # 只考虑尚未匹配的样本
            new_matches = current_mask & unmatched_mask
            
            # 更新匹配结果
            rule_matches[new_matches] = i + 1  # 记录规则索引（从1开始）
            priority_levels[new_matches] = rule_level  # 记录规则级别
            
            # 更新未匹配样本掩码
            unmatched_mask &= ~new_matches
            
            # print(f"规则 {i+1} (级别 {rule_level}): {rule_expr}")
            # print(f"  新增匹配数量: {new_matches.sum()}")
            # print(f"  累计未匹配数量: {unmatched_mask.sum()}")
            
            # 如果所有样本都已匹配，提前终止
            if not unmatched_mask.any():
                print("所有样本已匹配，提前终止规则应用")
                break
                
        except Exception as e:
            print(f"规则解析错误: {rule_expr}")
            print(f"错误信息: {str(e)}")
    
    # 创建分组掩码
    # group1: 匹配的规则target_class与样本的'预检分级'相同
    group1_mask = (priority_levels == data['预检分级'].astype(int))
    
    # group2: 其他所有样本（包括未匹配和匹配但分类不同的样本）
    group2_mask = ~group1_mask
    
    # 根据掩码划分数据集
    group1_data = data[group1_mask].copy()
    group2_data = data[group2_mask].copy()
    
    # 打印分组统计信息
    print(f"专家规则和预检分级匹配的数量: {len(group1_data)}，占比: {(len(group1_data) / len(data) * 100):.2f}%")
    print(f"专家规则和预检分级不匹配的数量: {len(group2_data)}，占比: {(len(group2_data) / len(data) * 100):.2f}%")

    # 打印每个类别在匹配数据集中的数量和比例
    # print("\n匹配数据集（规则与预检分级一致）中每个类别的分布:")
    # for cls in sorted(data['预检分级'].unique()):
    #     count = len(group1_data[group1_data['预检分级'] == cls])
    #     proportion = count / len(group1_data) * 100 if len(group1_data) > 0 else 0
    #     print(f"  类别 {cls}: {count}个 ({proportion:.2f}%)")
    
    # # 打印每个类别在不匹配数据集中的数量和比例
    # print("\n不匹配数据集（规则与预检分级不一致）中每个类别的分布:")
    # for cls in sorted(data['预检分级'].unique()):
    #     count = len(group2_data[group2_data['预检分级'] == cls])
    #     proportion = count / len(group2_data) * 100 if len(group2_data) > 0 else 0
    #     print(f"  类别 {cls}: {count}个 ({proportion:.2f}%)")
    return group1_data, group2_data

def train_random_forest_with_cv(data):
    """
    使用随机森林模型和5折交叉验证训练模型
    参数:
        data: DataFrame, 包含特征和标签列，其中'预检分级'为标签列
    
    返回:
        最优的随机森林模型
    """
    # 分离特征和标签
    X = data.drop(columns=['预检分级'])
    y = data['预检分级']
    
    # 获取所有类别
    classes = np.unique(y)
    
    # 处理分类变量 - 使用标签编码
    label_encoders = {}
    for col in X.columns:
        if X[col].dtype == 'object':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
    
    # 初始化随机森林分类器
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced'  # 处理类别不平衡
    )
    
    # 设置5折分层交叉验证（保持类别分布）
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 初始化存储结果的列表
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    models = []
    
    # 初始化每个类别的召回率存储
    class_recalls = {cls: [] for cls in classes}
    
    print("开始5折交叉验证...")
    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # 训练模型
        model = rf.fit(X_train, y_train)
        models.append(model)
        
        # 预测
        y_pred = model.predict(X_test)
        
        # 计算整体指标
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        accuracies.append(acc)
        precisions.append(prec)
        recalls.append(rec)
        f1_scores.append(f1)
        
        # 计算每个类别的召回率 - 修复索引错误
        # 使用混淆矩阵确保正确处理所有类别
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        class_recall_values = []
        for i, cls in enumerate(classes):
            if cm[i, :].sum() > 0:  # 确保分母不为零
                recall = cm[i, i] / cm[i, :].sum()
            else:
                recall = 0.0
            class_recall_values.append(recall)
            class_recalls[cls].append(recall)
        
        # print(f"折 {fold_idx+1}:")
        # print(f"  准确率: {acc:.4f}, 加权精准率: {prec:.4f}, 加权召回率: {rec:.4f}, 加权F1值: {f1:.4f}")
        # print(f"  各类别召回率: {', '.join([f'{cls}:{val:.4f}' for cls, val in zip(classes, class_recall_values)])}")
    
    # 计算平均指标和标准差
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    mean_prec = np.mean(precisions)
    std_prec = np.std(precisions)
    mean_rec = np.mean(recalls)
    std_rec = np.std(recalls)
    mean_f1 = np.mean(f1_scores)
    std_f1 = np.std(f1_scores)
    
    # 计算每个类别的平均召回率和标准差
    class_mean_recall = {}
    class_std_recall = {}
    for cls in classes:
        class_mean_recall[cls] = np.mean(class_recalls[cls])
        class_std_recall[cls] = np.std(class_recalls[cls])
    
    # 打印结果
    print("\n5折交叉验证平均结果:")
    print(f"平均准确率: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"平均加权精准率: {mean_prec:.4f} ± {std_prec:.4f}")
    print(f"平均加权召回率: {mean_rec:.4f} ± {std_rec:.4f}")
    print(f"平均加权F1值: {mean_f1:.4f} ± {std_f1:.4f}")
    
    # 打印每个类别的召回率矩阵
    print("\n每个类别的平均召回率:")
    for cls in classes:
        print(f"  类别 {cls}: {class_mean_recall[cls]:.4f} ± {class_std_recall[cls]:.4f}")
    
    # 找到最优模型（加权F1值最高的折）
    best_idx = np.argmax(f1_scores)
    best_model = models[best_idx]
    
    print(f"\n选择第 {best_idx+1} 折的模型作为最优模型（加权F1值: {f1_scores[best_idx]:.4f})")

    return best_model

def extract_important_rules(model, feature_names, top_n=10):
    """
    提取最重要的规则（基于特征重要性）
    """
    # 获取特征重要性
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    important_rules = []
    
    for i in indices[:top_n]:
        feature = feature_names[i]
        importance = importances[i]
        
        # 对于每个特征，提取相关的规则
        for tree in model.estimators_:
            tree_ = tree.tree_
            for node in range(tree_.node_count):
                if tree_.feature[node] == i:
                    threshold = tree_.threshold[node]
                    rule = f"{feature} <= {threshold:.2f}"
                    important_rules.append({
                        "feature": feature,
                        "rule": rule,
                        "importance": importance
                    })
    
    # 去重并排序
    unique_rules = {}
    for rule in important_rules:
        key = rule["rule"]
        if key not in unique_rules or rule["importance"] > unique_rules[key]["importance"]:
            unique_rules[key] = rule
    
    return sorted(unique_rules.values(), key=lambda x: x["importance"], reverse=True)[:top_n]

def extract_rules(model, feature_names) -> list:
    """从随机森林模型提取决策规则"""
    print("提取初始规则 (规则引擎V1)...")
    
    rules = []
    for i, tree in enumerate(model.estimators_):
        tree_rules = _extract_tree_rules(tree, feature_names, f"Tree_{i+1}")
        rules.extend(tree_rules)
    
    print(f"提取了 {len(rules)} 条决策规则")
    return rules

def _extract_tree_rules(tree, feature_names, tree_name):
    """递归提取单棵树的规则"""
    children_left = tree.tree_.children_left
    children_right = tree.tree_.children_right
    feature = tree.tree_.feature
    threshold = tree.tree_.threshold
    
    rules = []
    node_stack = [(0, [])]  # (节点ID, 当前路径规则)
    
    while node_stack:
        node_id, path_rules = node_stack.pop()
        
        # 如果是叶节点
        if children_left[node_id] == children_right[node_id]:
            # 获取类概率
            class_probs = tree.tree_.value[node_id][0]
            primary_level = np.argmax(class_probs) + 1
            
            rule_str = " AND ".join(path_rules)
            rules.append({
                "source": tree_name,
                "rule": rule_str,
                "level": int(primary_level),
                "confidence": max(class_probs) / sum(class_probs)
            })
        else:
            # 处理内部节点
            feat_name = feature_names[feature[node_id]]
            left_rule = f"({feat_name} <= {threshold[node_id]:.2f})"
            right_rule = f"({feat_name} > {threshold[node_id]:.2f})"
            
            node_stack.append((children_left[node_id], path_rules + [left_rule]))
            node_stack.append((children_right[node_id], path_rules + [right_rule]))
    
    return rules


def save_rules(rules, name):
    for level in [ 1, 2, 3,4]:
        level_rules = [r for r in rules if r['level'] == level]
        # 按置信度排序
        level_rules.sort(key=lambda r: r['confidence'], reverse=True)
        # 保存为JSON文件
        filename = f"./rule/rules_{name}_level_{level}.json"
        # 使用JSON格式保存，确保中文字符正常显示
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    "level": level,
                    "count": len(level_rules),
                    "rules": level_rules
                },
                f,
                ensure_ascii=False,  # 确保中文字符正常显示
                indent=2  # 增加缩进提高可读性
            ) 
        print(f"保存 {len(level_rules)} 条 {level}级规则到 {filename}")

def calculate_classification_metrics_from_rules(data, rules_sets):
    """
    基于规则匹配结果计算分类指标
    rules_sets: 包含四个规则集的列表 [rules_set1, rules_set2, rules_set3, expert_rules]
    """
    # 存储每个规则集的匹配结果
    results = []
    
    # 进行四次独立的规则匹配
    for i, rules in enumerate(rules_sets):
        print(f"\n=== 应用规则集 {i+1} 进行匹配 ===")
        group1_data, group2_data = split_data_with_rule(data, rules)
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
    
    expert_rules1 = get_expert_rules()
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
    
    return class_metrics, confusion_matrix