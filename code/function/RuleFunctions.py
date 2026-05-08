"""  
RuleFunctions.py

功能：  
1. 解析随机森林按树拆出的规则（rule 字符串 -> 原子条件）  
2. 规则标准化与离散化（阈值保留1位）  
3. 用 mlxtend 挖掘频繁项集，或统计频率，得到候选规则  
4. 将规则二值向量化并做聚类，选出每簇代表性规则  
5. 构建 prompt（候选规则 + 错误案例），调用 qwen3-8B（需替换 send_to_qwen 实现）  
6. 解析 LLM 输出规则  
7. 将 LLM 规则作为后处理应用于验证集，计算指标（Precision/Recall/F1）  
"""  

import os
import re
import json
import numpy as np
import itertools
from collections import Counter
from sklearn.feature_extraction import DictVectorizer
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


# ======================
# 1. 规则解析与原子化
# ======================
def parse_rules(rules_list):
    """
    将原始规则解析为原子条件集合
    返回: 
        atomic_rules: 每条规则对应的原子条件集合列表
        all_atoms: 所有原子条件的唯一集合
        rule_sources: 规则来源信息
    """
    atomic_rules = []
    all_atoms = set()
    rule_sources = []
    
    for rule_dict in rules_list:
        source = rule_dict["source"]
        rule_str = rule_dict["rule"]
        
        # 解析规则字符串中的原子条件
        atoms = set()
        matches = re.findall(r'\(([^)]+)\)', rule_str)
        for match in matches:
            # 标准化原子条件格式
            parts = match.split()
            if len(parts) >= 3:
                feature = parts[0]
                operator = parts[1]
                value = ''.join(parts[2:])
                # 标准化运算符
                if operator == "<=": operator = "≤"
                if operator == ">=": operator = "≥"
                atom_str = f"{feature} {operator} {value}"
                atoms.add(atom_str)
                all_atoms.add(atom_str)
        
        atomic_rules.append(frozenset(atoms))
        rule_sources.append({
            "source": source,
            "original_rule": rule_str,
            "confidence": rule_dict["confidence"]
        })
    
    return atomic_rules, all_atoms, rule_sources

# ===========================
# 2. 频繁项集挖掘 (Apriori)
# ===========================
def get_frequent_atoms(atomic_rules, min_support=0.1):
    """
    计算高频原子条件
    min_support: 最小支持度阈值 (0-1)
    返回: 按频率排序的原子条件列表
    """
    atom_counter = Counter()
    for atoms in atomic_rules:
        atom_counter.update(atoms)
    
    total_rules = len(atomic_rules)
    return sorted(
        [atom for atom, count in atom_counter.items() if count/total_rules >= min_support],
        key=lambda x: atom_counter[x],
        reverse=True
    )

def generate_candidate_itemsets(level_k, frequent_items):
    """
    生成候选k-项集
    """
    candidates = []
    k = len(level_k[0]) if level_k else 1
    
    # 对于k=1生成所有原子项
    if k == 1:
        for i in range(len(frequent_items)):
            for j in range(i+1, len(frequent_items)):
                candidates.append(frozenset([frequent_items[i], frequent_items[j]]))
        return candidates
    
    # 对于k>1使用Apriori-gen
    for i in range(len(level_k)):
        for j in range(i+1, len(level_k)):
            # 如果前k-1个项相同
            if list(level_k[i])[:-1] == list(level_k[j])[:-1]:
                new_candidate = level_k[i] | level_k[j]
                # 检查所有子集是否频繁
                all_subsets_frequent = True
                for subset in itertools.combinations(new_candidate, k):
                    if frozenset(subset) not in level_k:
                        all_subsets_frequent = False
                        break
                if all_subsets_frequent:
                    candidates.append(new_candidate)
    return candidates

def apriori(atomic_rules, max_length=3, min_support=0.05):
    """
    Apriori算法挖掘频繁项集
    返回: 所有频繁项集的列表，按支持度排序
    """
    total_rules = len(atomic_rules)
    frequent_atoms = get_frequent_atoms(atomic_rules, min_support)
    all_frequent_itemsets = [frozenset([atom]) for atom in frequent_atoms]
    
    k = 2
    previous_level = all_frequent_itemsets
    
    while k <= max_length and previous_level:
        candidates = generate_candidate_itemsets(previous_level, frequent_atoms)
        candidate_counts = Counter()
        
        for rule in atomic_rules:
            for candidate in candidates:
                if candidate.issubset(rule):
                    candidate_counts[candidate] += 1
        
        # 筛选满足支持度的候选项
        new_level = [
            itemset for itemset, count in candidate_counts.items()
            if count/total_rules >= min_support
        ]
        
        all_frequent_itemsets.extend(new_level)
        previous_level = new_level
        k += 1
    
    # 按支持度排序
    return sorted(all_frequent_itemsets, key=lambda x: candidate_counts[x], reverse=True)

# =================
# 3. 规则聚类
# =================
def cluster_rules(atomic_rules, all_atoms, n_clusters=10):
    """
    基于原子条件对规则进行聚类
    返回: 聚类标签和每个聚类的代表规则
    """
    # 创建规则特征矩阵
    vectorizer = DictVectorizer(sparse=True)
    rule_features = []
    
    for atoms in atomic_rules:
        features = {atom: 1 for atom in atoms}
        rule_features.append(features)
    
    X = vectorizer.fit_transform(rule_features)
    
    # K-means聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X)
    
    # 获取每个聚类的代表规则 (距中心最近的规则)
    centroids = kmeans.cluster_centers_
    cluster_representatives = []
    
    for cluster_id in range(n_clusters):
        cluster_indices = np.where(labels == cluster_id)[0]
        centroid_vec = centroids[cluster_id]
        
        # 找到离中心最近的规则
        min_distance = float('inf')
        best_rule_idx = None
        
        for idx in cluster_indices:
            # 转换为稠密数组计算距离
            rule_vec = X[idx].toarray()
            distance = np.linalg.norm(centroid_vec - rule_vec)
            if distance < min_distance:
                min_distance = distance
                best_rule_idx = idx
        
        cluster_representatives.append(best_rule_idx)
    
    return labels, cluster_representatives

# ======================
# 4. 候选规则选择
# ======================
def select_candidate_rules(atomic_rules, rule_sources, frequent_itemsets, cluster_reps, top_n=50):
    """
    合并频繁项集和聚类代表选择候选规则
    """
    candidate_rules = set()
    
    # 添加高频原子条件
    for atom in frequent_itemsets[:min(20, len(frequent_itemsets))]:
        # 确保添加的是字符串而不是 frozenset
        if isinstance(atom, frozenset):
            # 如果 atom 是 frozenset，添加它的第一个元素
            if atom:
                candidate_rules.add(next(iter(atom)))
        else:
            candidate_rules.add(atom)
    
    # 添加高频组合
    for itemset in frequent_itemsets[:min(20, len(frequent_itemsets))]:
        # 直接添加 itemset（它是 frozenset 类型）
        candidate_rules.add(itemset)
    
    # 添加聚类代表
    for idx in cluster_reps[:min(20, len(cluster_reps))]:
        # 聚类代表是原子条件集合
        candidate_rules.add(atomic_rules[idx])
    
    # 转换为排序列表
    candidate_list = sorted(list(candidate_rules), key=len)[:top_n]
    
    # 添加元信息
    enhanced_candidates = []
    for candidate in candidate_list:
        # 查找包含此候选的原始规则
        related_rules = []
        for i, rule in enumerate(atomic_rules):
            # 根据候选类型处理子集关系
            if isinstance(candidate, frozenset):
                # 如果候选是集合，检查子集关系
                if candidate.issubset(rule):
                    related_rules.append({
                        "source": rule_sources[i]["source"],
                        "confidence": rule_sources[i]["confidence"]
                    })
            else:
                # 如果候选是单个原子条件，检查是否在原子规则中
                if candidate in rule:
                    related_rules.append({
                        "source": rule_sources[i]["source"],
                        "confidence": rule_sources[i]["confidence"]
                    })
        
        # 计算平均置信度
        if related_rules:
            avg_confidence = sum(r["confidence"] for r in related_rules) / len(related_rules)
        else:
            avg_confidence = 0.0
        
        # 将候选转换为字符串表示
        if isinstance(candidate, frozenset):
            # 如果是集合，连接所有元素
            condition_str = " AND ".join(sorted(candidate))
        else:
            # 如果是单个条件，直接使用
            condition_str = candidate
        
        enhanced_candidates.append({
            "condition": condition_str,
            "covered_rules": len(related_rules),
            "avg_confidence": avg_confidence
        })
    
    return enhanced_candidates[:top_n]

def extract_rules(rules_dir):
    current_dir = os.path.dirname(os.path.abspath(__file__))

    for level in [ 1, 2, 3, 4]:
        full_path = os.path.join(current_dir, f'.{rules_dir}/rules_level_{level}.json')
        normalized_path = os.path.normpath(full_path)
        with open(normalized_path, 'r') as f:
            original_rules = json.load(f)["rules"]
        # 1. 规则原子化
        atomic_rules, all_atoms, rule_sources = parse_rules(original_rules)
        print(f"rules_level_{level}解析完成: {len(atomic_rules)}条规则, {len(all_atoms)}个唯一原子条件")

        # 2. 频繁项集挖掘
        frequent_itemsets = apriori(atomic_rules, max_length=3, min_support=0.1)
        print(f"rules_level_{level}发现{len(frequent_itemsets)}个频繁项集")

        # 3. 规则聚类
        cluster_labels, cluster_reps = cluster_rules(atomic_rules, all_atoms, n_clusters=15)
        print(f"rules_level_{level}聚类完成: {len(cluster_reps)}个代表规则")

        # 4. 候选规则选择
        candidate_rules = select_candidate_rules(
            atomic_rules, rule_sources, 
            frequent_itemsets, cluster_reps,
            top_n=100
        )
        print(f"rules_level_{level}选择{len(candidate_rules)}条候选规则")

        full_path = os.path.join(current_dir, f'.{rules_dir}/rules_candidate_level_{level}.json')
        filename = os.path.normpath(full_path)
        # 使用JSON格式保存，确保中文字符正常显示
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    "level": level,
                    "count": len(candidate_rules),
                    "rules": candidate_rules
                },
                f,
                ensure_ascii=False,  # 确保中文字符正常显示
                indent=2  # 增加缩进提高可读性
            )