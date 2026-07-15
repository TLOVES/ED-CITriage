"""Helper functions for offline AITriage rule development.

This module keeps compatibility with the original main_3.py workflow while using
English comments and clear function descriptions. Original clinical column names
are preserved where needed because the source data use Chinese field names.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Map AVPU-style consciousness values to numeric codes and preserve other columns."""
    out = df.copy()
    consciousness_map = {
        "A": 0, "Alert": 0, "alert": 0, "清醒": 0, "清楚": 0, "意识清醒": 0, "0": 0, 0: 0,
        "V": 1, "Voice": 1, "voice": 1, "对声音有反应": 1, "声音反应": 1, "1": 1, 1: 1,
        "P": 2, "Pain": 2, "pain": 2, "对疼痛有反应": 2, "疼痛反应": 2, "2": 2, 2: 2,
        "U": 3, "Unresponsive": 3, "unresponsive": 3, "无反应": 3, "昏迷": 3, "3": 3, 3: 3,
    }
    if "意识" in out.columns:
        out["意识"] = out["意识"].map(lambda x: consciousness_map.get(str(x).strip(), x)).fillna(0).astype(int)
    return out


def safe_train_test_split(X, y, test_size, random_state, stratify=True):
    """Split data safely when some classes are rare."""
    class_counts = Counter(y)
    min_samples = min(class_counts.values()) if class_counts else 0
    if min_samples < 2 or any(count * test_size < 1 for count in class_counts.values()):
        stratify = False
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if stratify else None)


def split_and_combine_data(df, label_col, feature_cols, random_state=42):
    """Split the rule-development cohort into train, validation, and development-test sets."""
    X = df[feature_cols]
    y = df[label_col]
    X_train_val, X_test, y_train_val, y_test = safe_train_test_split(X, y, test_size=0.1, random_state=random_state)
    X_train, X_val, y_train, y_val = safe_train_test_split(X_train_val, y_train_val, test_size=0.1 / 0.9, random_state=random_state)
    return X_train, X_val, X_test, y_train, y_val, y_test


def encode_labels(y_train, y_val, y_test1, y_test2=None):
    """Encode labels to zero-based integers for algorithms that require it."""
    encoder = LabelEncoder()
    y_train_encoded = encoder.fit_transform(y_train)
    y_val_encoded = encoder.transform(y_val)
    y_test1_encoded = encoder.transform(y_test1)
    if y_test2 is None:
        return y_train_encoded, y_val_encoded, y_test1_encoded, encoder
    y_test2_encoded = encoder.transform(y_test2)
    return y_train_encoded, y_val_encoded, y_test1_encoded, y_test2_encoded, encoder


def train_and_evaluate(model, X_train, X_val, X_test, y_train, y_val, y_test):
    """Fit a model and return validation/test accuracy and predictions."""
    model.fit(X_train, y_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)
    return accuracy_score(y_val, y_val_pred), accuracy_score(y_test, y_test_pred), y_val_pred, y_test_pred


def collect_misclassified_cases(model, X_val: pd.DataFrame, y_val: pd.Series, feature_cols: List[str], label_col: str, top_k_per_case: int = 50) -> Dict[int, pd.DataFrame]:
    """Collect validation errors by true triage level for LLM-based rule refinement."""
    preds = model.predict(X_val)
    val_df = X_val.copy().reset_index().rename(columns={"index": "_orig_index"})
    if isinstance(y_val, pd.Series):
        y_df = y_val.reset_index().rename(columns={"index": "_orig_index", y_val.name: "true_level"})
    else:
        y_df = pd.DataFrame({"_orig_index": X_val.index, "true_level": np.asarray(y_val)})
    pred_df = pd.DataFrame({"_orig_index": X_val.index, "predicted_level": preds})
    merged = val_df.merge(y_df, on="_orig_index").merge(pred_df, on="_orig_index")
    mis_df = merged[merged["predicted_level"] != merged["true_level"]].copy()
    out: Dict[int, pd.DataFrame] = {}
    for true_label in sorted(mis_df["true_level"].dropna().unique()):
        try:
            level = int(true_label)
        except Exception:
            continue
        sub = mis_df[mis_df["true_level"] == true_label].sort_values(by="predicted_level")
        out[level] = sub.head(top_k_per_case).reset_index(drop=True)
    return out


def get_expert_rules():
    """Return the CETIS-2020-CI objective rules used as clinical anchors."""
    expert_rules = []
    level1 = [
        "呼吸 <= 8", "呼吸 > 30", "脉搏 <= 40", "脉搏 > 180", "收缩压 < 70",
        "收缩压 >= 220", "体温 < 32", "体温 > 41", "MEWS评分 >= 6", "血氧饱和度 < 80",
    ]
    level2 = [
        "(脉搏 >= 41 & 脉搏 <= 50)", "(脉搏 >= 141 & 脉搏 <= 180)",
        "(收缩压 >= 200 & 收缩压 <= 219)", "(MEWS评分 >= 4 & MEWS评分 <= 5)",
        "(血氧饱和度 >= 80 & 血氧饱和度 <= 89)", "(疼痛评分 >= 7 & 疼痛评分 <= 10)",
    ]
    level3 = ["(MEWS评分 >= 2 & MEWS评分 <= 3)", "(疼痛评分 >= 4 & 疼痛评分 <= 6)"]
    level4 = ["(MEWS评分 <= 1.5)"]
    for condition in level1:
        expert_rules.append({"rule": condition, "target_class": "1", "source": "CETIS"})
    for condition in level2:
        expert_rules.append({"rule": condition, "target_class": "2", "source": "CETIS"})
    for condition in level3:
        expert_rules.append({"rule": condition, "target_class": "3", "source": "CETIS"})
    for condition in level4:
        expert_rules.append({"rule": condition, "target_class": "4", "source": "CETIS"})
    return expert_rules


def train_random_forest_with_cv(data: pd.DataFrame):
    """Train a balanced Random Forest with five-fold cross-validation and return the best fold model."""
    X = data.drop(columns=["预检分级"])
    y = data["预检分级"]
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_model, best_acc = None, -1.0
    for train_idx, test_idx in cv.split(X, y):
        model = rf.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(X.iloc[test_idx])
        acc = accuracy_score(y.iloc[test_idx], pred)
        if acc > best_acc:
            best_model, best_acc = model, acc
    return best_model


def extract_rules(model, feature_names) -> list:
    """Extract decision-path rules from all trees in a Random Forest."""
    rules = []
    for i, tree in enumerate(model.estimators_):
        rules.extend(_extract_tree_rules(tree, feature_names, source=f"Tree_{i + 1}"))
    return rules


def _extract_tree_rules(tree, feature_names, source="Tree") -> list:
    tree_ = tree.tree_
    feature_name = [feature_names[i] if i != -2 else "undefined" for i in tree_.feature]
    rules = []

    def recurse(node: int, conditions: list):
        if tree_.feature[node] != -2:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            recurse(tree_.children_left[node], conditions + [f"({name} <= {threshold:.2f})"])
            recurse(tree_.children_right[node], conditions + [f"({name} > {threshold:.2f})"])
        else:
            values = tree_.value[node][0]
            cls_idx = int(np.argmax(values))
            target_class = int(tree.classes_[cls_idx]) if hasattr(tree, "classes_") else cls_idx + 1
            confidence = float(values[cls_idx] / values.sum()) if values.sum() > 0 else 0.0
            support = int(values.sum())
            rule_text = " AND ".join(conditions) if conditions else "TRUE"
            rules.append({"rule": rule_text, "level": target_class, "target_class": target_class, "confidence": confidence, "support": support, "source": source})

    recurse(0, [])
    return rules


def save_rules(rules, output_path: str):
    """Save rules as JSON."""
    import json
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(rules, f, ensure_ascii=False, indent=2)
