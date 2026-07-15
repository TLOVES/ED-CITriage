"""Column schema utilities for AITriage.

The public code uses English column aliases. For compatibility with the original
clinical datasets, Chinese column names are automatically mapped to English aliases.
"""

from __future__ import annotations

from typing import Dict, Iterable
import pandas as pd

COLUMN_ALIASES: Dict[str, str] = {
    "年龄": "age",
    "性别": "sex",
    "体温": "temperature",
    "脉搏": "pulse",
    "呼吸": "respiration",
    "血氧饱和度": "spo2",
    "意识": "consciousness",
    "MEWS评分": "mews_score",
    "疼痛评分": "pain_score",
    "收缩压": "sbp",
    "舒张压": "dbp",
    "预检分级": "reference_triage_level",
    "核查后分级": "reference_triage_level",
    "预测分级": "predicted_triage_level",
    "预测紧急度分数": "urgency_score",
    "预测紧急度原始分数": "urgency_raw_score",
    "预测高危二分类分数": "high_acuity_score",
    "预测来源": "prediction_source",
    "匹配规则集": "matched_rule_set",
}

REQUIRED_FEATURES = [
    "age", "sex", "temperature", "pulse", "respiration", "spo2",
    "consciousness", "mews_score", "pain_score", "sbp", "dbp",
]


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename known Chinese clinical columns to English aliases when needed."""
    rename_map = {c: COLUMN_ALIASES[c] for c in df.columns if c in COLUMN_ALIASES}
    return df.rename(columns=rename_map).copy()


def validate_required_features(df: pd.DataFrame, required: Iterable[str] = REQUIRED_FEATURES) -> None:
    """Raise a clear error if required input features are missing."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")


def normalize_consciousness(value):
    """Map AVPU-compatible consciousness values to numeric codes.

    0 = Alert, 1 = Voice response, 2 = Pain response, 3 = Unresponsive.
    """
    if pd.isna(value):
        return pd.NA
    mapping = {
        "A": 0, "Alert": 0, "alert": 0, "清醒": 0, "清楚": 0, "意识清醒": 0, "0": 0, 0: 0,
        "V": 1, "Voice": 1, "voice": 1, "对声音有反应": 1, "声音反应": 1, "1": 1, 1: 1,
        "P": 2, "Pain": 2, "pain": 2, "对疼痛有反应": 2, "疼痛反应": 2, "2": 2, 2: 2,
        "U": 3, "Unresponsive": 3, "unresponsive": 3, "无反应": 3, "昏迷": 3, "3": 3, 3: 3,
    }
    key = str(value).strip() if not isinstance(value, int) else value
    return mapping.get(key, value)


def preprocess_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply column aliasing, consciousness mapping and numeric conversion."""
    out = standardize_columns(df)
    if "consciousness" in out.columns:
        out["consciousness"] = out["consciousness"].map(normalize_consciousness)
    for col in REQUIRED_FEATURES:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out
