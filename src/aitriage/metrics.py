"""Evaluation metrics for AITriage prediction files.

This module calculates classification, ordinal ranking, high-acuity, bootstrap
confidence interval, and decision curve analysis outputs from a prediction CSV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    cohen_kappa_score,
    roc_auc_score,
    average_precision_score,
)

try:
    from scipy.stats import spearmanr, kendalltau
except Exception:  # pragma: no cover
    spearmanr = None
    kendalltau = None

from .schema import standardize_columns
from .rule_engine import add_urgency_scores


def safe_read_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV file using common UTF encodings used in Chinese clinical exports."""
    last_error = None
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb18030"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as exc:
            last_error = exc
    raise last_error


def specificity_per_class(cm: np.ndarray) -> np.ndarray:
    """Calculate one-vs-rest specificity for each class from a confusion matrix."""
    values = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        values.append(tn / (tn + fp) if (tn + fp) > 0 else np.nan)
    return np.asarray(values, dtype=float)


def percentile_ci(values, lower: float = 2.5, upper: float = 97.5) -> Tuple[float, float]:
    """Return percentile confidence interval after dropping NaN values."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    return float(np.percentile(arr, lower)), float(np.percentile(arr, upper))


def add_ci_columns(df: pd.DataFrame, ci_map: Dict[str, Tuple[float, float]], metric_col: str = "metric", value_col: str = "value") -> pd.DataFrame:
    """Attach CI and error-bar columns to a long metric table."""
    out = df.copy()
    lows, highs, ci_text, err_minus, err_plus = [], [], [], [], []
    for _, row in out.iterrows():
        metric = str(row[metric_col])
        point = float(row[value_col]) if pd.notna(row[value_col]) else np.nan
        lo, hi = ci_map.get(metric, (np.nan, np.nan))
        lows.append(lo)
        highs.append(hi)
        ci_text.append("" if pd.isna(lo) or pd.isna(hi) else f"{lo:.3f}-{hi:.3f}")
        err_minus.append(point - lo if pd.notna(point) and pd.notna(lo) else np.nan)
        err_plus.append(hi - point if pd.notna(point) and pd.notna(hi) else np.nan)
    out["ci95_lower"] = lows
    out["ci95_upper"] = highs
    out["ci95"] = ci_text
    out["error_minus_for_origin"] = err_minus
    out["error_plus_for_origin"] = err_plus
    return out


def pairwise_ranking_concordance(y_true_level, pred_score, max_pairs: int = 200000, random_state: int = 42) -> Tuple[float, int]:
    """Calculate pairwise urgency ranking concordance.

    A pair is concordant when the patient with the lower true triage level also
    receives a higher predicted urgency score. Ties receive half credit.
    """
    rng = np.random.default_rng(random_state)
    y = np.asarray(y_true_level, dtype=float)
    s = np.asarray(pred_score, dtype=float)
    valid = np.isfinite(y) & np.isfinite(s)
    y, s = y[valid], s[valid]
    n = len(y)
    if n < 2:
        return np.nan, 0
    total_pairs = n * (n - 1) // 2
    if total_pairs <= max_pairs:
        i, j = np.triu_indices(n, k=1)
    else:
        i = rng.integers(0, n, size=max_pairs)
        j = rng.integers(0, n, size=max_pairs)
        keep = i != j
        i, j = i[keep], j[keep]
    keep = y[i] != y[j]
    i, j = i[keep], j[keep]
    if len(i) == 0:
        return np.nan, 0
    true_order = np.sign(y[j] - y[i])
    pred_order = np.sign(s[i] - s[j])
    correct = (true_order * pred_order) > 0
    ties = pred_order == 0
    score = np.where(correct, 1.0, np.where(ties, 0.5, 0.0))
    return float(np.mean(score)), int(len(score))


def top_fraction_high_acuity_capture(y_true_level, pred_score, fraction: float, high_acuity_levels: Iterable[int], random_state: int = 42) -> Tuple[float, float]:
    """Capture and precision of true high-acuity patients among top-ranked patients."""
    rng = np.random.default_rng(random_state)
    y = np.asarray(y_true_level, dtype=float)
    s = np.asarray(pred_score, dtype=float)
    valid = np.isfinite(y) & np.isfinite(s)
    y, s = y[valid], s[valid]
    if len(y) == 0:
        return np.nan, np.nan
    high = np.isin(y, [int(x) for x in high_acuity_levels]).astype(int)
    total_high = int(high.sum())
    if total_high == 0:
        return np.nan, np.nan
    top_n = max(1, min(len(y), int(np.ceil(fraction * len(y)))))
    tie = rng.random(len(y))
    order = np.lexsort((tie, -s))
    selected = order[:top_n]
    selected_high = int(high[selected].sum())
    return selected_high / total_high, selected_high / top_n


def calculate_core_metrics(y_true, y_pred, score, classes: Iterable[int], high_acuity_levels: Iterable[int], random_state: int = 42) -> Dict[str, float]:
    """Calculate all scalar metrics used by the manuscript evaluation scripts."""
    classes = [int(c) for c in classes]
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    score = np.asarray(score, dtype=float)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    spec = specificity_per_class(cm)

    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", labels=classes, zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", labels=classes, zero_division=0),
        "macro_specificity": float(np.nanmean(spec)),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=classes, zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, average="weighted", labels=classes, zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, average="weighted", labels=classes, zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=classes, zero_division=0),
        "MAE_of_triage_level": float(np.mean(np.abs(y_true - y_pred))),
        "RMSE_of_triage_level": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "quadratic_weighted_kappa": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }
    max_level, min_level = max(classes), min(classes)
    denom = max_level - min_level
    true_urgency = (max_level - y_true) / denom if denom > 0 else np.zeros_like(y_true, dtype=float)
    if spearmanr is not None:
        out["Spearman_correlation_true_vs_pred_urgency"] = spearmanr(true_urgency, score, nan_policy="omit").correlation
    if kendalltau is not None:
        out["Kendall_tau_true_vs_pred_urgency"] = kendalltau(true_urgency, score, nan_policy="omit").correlation
    pairwise, usable_pairs = pairwise_ranking_concordance(y_true, score, random_state=random_state)
    out["pairwise_ranking_concordance"] = pairwise
    out["usable_pairs_for_pairwise_concordance"] = usable_pairs

    for frac in [0.10, 0.20]:
        capture, precision = top_fraction_high_acuity_capture(y_true, score, frac, high_acuity_levels, random_state=random_state)
        out[f"top{int(frac*100)}pct_high_acuity_capture"] = capture
        out[f"top{int(frac*100)}pct_high_acuity_precision"] = precision

    high_true = np.isin(y_true, [int(x) for x in high_acuity_levels]).astype(int)
    high_pred = np.isin(y_pred, [int(x) for x in high_acuity_levels]).astype(int)
    out.update({
        "high_acuity_sensitivity": recall_score(high_true, high_pred, zero_division=0),
        "high_acuity_specificity": recall_score(1 - high_true, 1 - high_pred, zero_division=0),
        "high_acuity_precision": precision_score(high_true, high_pred, zero_division=0),
        "high_acuity_f1": f1_score(high_true, high_pred, zero_division=0),
    })
    if len(np.unique(high_true)) == 2 and np.isfinite(score).all():
        out["high_acuity_AUROC"] = roc_auc_score(high_true, score)
        out["high_acuity_AUPRC"] = average_precision_score(high_true, score)
    return out


def calculate_class_table(y_true, y_pred, classes: Iterable[int]) -> pd.DataFrame:
    """Calculate per-class one-vs-rest classification metrics."""
    classes = [int(c) for c in classes]
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    spec = specificity_per_class(cm)
    return pd.DataFrame({
        "triage_level": classes,
        "precision": precision_score(y_true, y_pred, average=None, labels=classes, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, average=None, labels=classes, zero_division=0),
        "specificity": spec,
        "f1": f1_score(y_true, y_pred, average=None, labels=classes, zero_division=0),
        "support": [(np.asarray(y_true) == c).sum() for c in classes],
    })


def bootstrap_metric_ci(y_true, y_pred, score, classes, high_acuity_levels, n_bootstrap: int = 1000, seed: int = 42) -> Dict[str, Tuple[float, float]]:
    """Patient-level bootstrap confidence intervals for scalar metrics."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    store: Dict[str, list] = {}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        try:
            vals = calculate_core_metrics(
                np.asarray(y_true)[idx],
                np.asarray(y_pred)[idx],
                np.asarray(score)[idx],
                classes=classes,
                high_acuity_levels=high_acuity_levels,
                random_state=int(rng.integers(0, 1_000_000)),
            )
        except Exception:
            continue
        for k, v in vals.items():
            if k == "usable_pairs_for_pairwise_concordance":
                continue
            store.setdefault(k, []).append(v)
    return {k: percentile_ci(v) for k, v in store.items()}


def decision_curve(y_true_binary, score, thresholds: Iterable[float]) -> pd.DataFrame:
    """Decision curve analysis for high-acuity identification."""
    y = np.asarray(y_true_binary, dtype=int)
    s = np.asarray(score, dtype=float)
    n = len(y)
    prevalence = y.mean() if n else np.nan
    rows = []
    for pt in thresholds:
        pred = s >= pt
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        nb_model = tp / n - fp / n * (pt / (1 - pt)) if n and pt < 1 else np.nan
        nb_all = prevalence - (1 - prevalence) * (pt / (1 - pt)) if pt < 1 else np.nan
        rows.append({"threshold": pt, "net_benefit_model": nb_model, "net_benefit_treat_all": nb_all, "net_benefit_treat_none": 0.0})
    return pd.DataFrame(rows)


def evaluate_prediction_dataframe(
    df: pd.DataFrame,
    true_col: str = "reference_triage_level",
    pred_col: str = "predicted_triage_level",
    score_col: str = "urgency_score",
    classes: Iterable[int] = (1, 2, 3, 4),
    high_acuity_levels: Iterable[int] = (1, 2),
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 42,
    dca_thresholds: Iterable[float] = tuple(np.arange(0.01, 0.99, 0.01)),
) -> Dict[str, pd.DataFrame]:
    """Evaluate predictions after inference has already been completed."""
    out_df = standardize_columns(df)
    classes = [int(c) for c in classes]
    if true_col not in out_df.columns:
        raise ValueError(f"Evaluation requires true labels in column: {true_col}")
    if pred_col not in out_df.columns:
        raise ValueError(f"Prediction column not found: {pred_col}")
    if score_col not in out_df.columns:
        out_df = add_urgency_scores(out_df, classes=classes, high_acuity_levels=high_acuity_levels, pred_col=pred_col)
    clean = out_df.dropna(subset=[true_col, pred_col, score_col]).copy()
    y_true = pd.to_numeric(clean[true_col], errors="coerce").astype(int).to_numpy()
    y_pred = pd.to_numeric(clean[pred_col], errors="coerce").astype(int).to_numpy()
    score = pd.to_numeric(clean[score_col], errors="coerce").to_numpy()

    scalar = calculate_core_metrics(y_true, y_pred, score, classes, high_acuity_levels, random_state=bootstrap_seed)
    ci = bootstrap_metric_ci(y_true, y_pred, score, classes, high_acuity_levels, n_bootstrap=n_bootstrap, seed=bootstrap_seed) if n_bootstrap > 0 else {}
    all_metrics = add_ci_columns(pd.DataFrame([{"metric": k, "value": v} for k, v in scalar.items()]), ci)

    class_df = calculate_class_table(y_true, y_pred, classes)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cm_df = pd.DataFrame(cm, index=[f"actual_{c}" for c in classes], columns=[f"predicted_{c}" for c in classes])
    high_true = np.isin(y_true, [int(x) for x in high_acuity_levels]).astype(int)
    dca_df = decision_curve(high_true, score, dca_thresholds)
    return {
        "all_metrics_with_ci": all_metrics,
        "class_metrics": class_df,
        "confusion_matrix": cm_df,
        "decision_curve": dca_df,
    }


def save_evaluation_to_excel(results: Dict[str, pd.DataFrame], output_xlsx: str | Path) -> None:
    """Save all evaluation tables into an Excel workbook."""
    Path(output_xlsx).parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        for name, table in results.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)


def plot_dca(dca_df: pd.DataFrame, output_png: str | Path) -> None:
    """Save a decision-curve plot from a DCA table."""
    Path(output_png).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.plot(dca_df["threshold"], dca_df["net_benefit_model"], label="AITriage")
    plt.plot(dca_df["threshold"], dca_df["net_benefit_treat_all"], label="Treat all")
    plt.plot(dca_df["threshold"], dca_df["net_benefit_treat_none"], label="Treat none")
    plt.xlabel("Threshold probability")
    plt.ylabel("Net benefit")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    plt.close()
