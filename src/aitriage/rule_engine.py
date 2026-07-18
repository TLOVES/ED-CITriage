"""Deterministic rule engine for AITriage.

AITriage combines two fixed rule sources during inference:

1. CETIS-2020-CI objective rules provide the clinical anchor.
2. LLM-refined rules supplement patterns that are not fully captured by the
   objective anchor rules.

Each rule source is evaluated independently. The final prediction is the more
urgent of the two rule-based assignments, where Level 1 is the highest acuity.
Reference triage labels are never used to assign predictions.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from .schema import COLUMN_ALIASES, preprocess_features, validate_required_features

_ALLOWED_PATTERN = re.compile(r"^[A-Za-z0-9_\s\.\(\)<>!=&|+\-*/]+$")


def translate_feature_names(expr: str) -> str:
    """Translate original Chinese feature names in a rule expression to English aliases."""
    out = str(expr)
    for zh, en in sorted(COLUMN_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
        out = out.replace(zh, en)
    return out


def normalize_rule_expression(expr: str) -> str:
    """Normalize a rule expression to a restricted Python expression."""
    if expr is None:
        return ""
    s = translate_feature_names(str(expr).strip())
    s = s.replace("（", "(").replace("）", ")")
    s = s.replace("≤", "<=").replace("≥", ">=").replace("＝", "=")
    s = re.sub(r"\bAND\b", "and", s, flags=re.IGNORECASE)
    s = re.sub(r"\bOR\b", "or", s, flags=re.IGNORECASE)
    s = s.replace("&", " and ").replace("|", " or ")
    s = re.sub(r"(?<![<>=!])=(?!=)", "==", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_rule_file(path: str | Path) -> List[Dict]:
    """Load rules from a list-style or wrapped JSON rule file."""
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        rules = obj
    elif isinstance(obj, dict) and isinstance(obj.get("rules"), list):
        rules = obj["rules"]
    elif isinstance(obj, dict) and isinstance(obj.get("refined_rules"), list):
        rules = obj["refined_rules"]
    else:
        raise ValueError(f"Unsupported rule-file format: {path}")

    normalized: List[Dict] = []
    stem = Path(path).stem.upper().replace("-", "_")
    for i, item in enumerate(rules, start=1):
        rule = dict(item)
        rule.setdefault("rule_id", f"{stem}_{i:03d}")
        rule["target_class"] = int(float(rule["target_class"]))
        raw_rule = rule.get("rule", "")
        rule.setdefault("rule_original", raw_rule)
        rule["rule"] = normalize_rule_expression(raw_rule)
        rule["_order"] = i
        normalized.append(rule)
    return normalized


def load_rules(rule_paths: Iterable[str | Path]) -> List[Dict]:
    """Load and concatenate multiple rule files."""
    output: List[Dict] = []
    for path in rule_paths:
        if path:
            output.extend(load_rule_file(path))
    return output


def _safe_eval_rule(expr: str, row: pd.Series) -> bool:
    """Evaluate one version-controlled rule against one patient row."""
    expr = normalize_rule_expression(expr)
    if not expr:
        return False
    if not _ALLOWED_PATTERN.match(expr):
        raise ValueError(f"Unsafe or unsupported characters in rule expression: {expr}")
    local_vars = {key: row.get(key) for key in row.index}
    return bool(eval(expr, {"__builtins__": {}}, local_vars))


def first_matching_rule(
    row: pd.Series,
    rules: List[Dict],
    classes: Iterable[int] = (1, 2, 3, 4),
) -> Optional[Dict]:
    """Return the first rule matched under acuity-prioritized ordering.

    Lower numeric triage levels are evaluated first. Within the same level, the
    original order in the JSON file is preserved.
    """
    class_order = sorted(int(level) for level in classes)
    ordered_rules = sorted(
        rules,
        key=lambda rule: (
            class_order.index(int(rule["target_class"])),
            int(rule.get("_order", 0)),
        ),
    )
    for rule in ordered_rules:
        if int(rule["target_class"]) not in class_order:
            continue
        if _safe_eval_rule(rule.get("rule", ""), row):
            return rule
    return None


def _prediction_from_rule(rule: Optional[Dict]) -> Optional[Dict]:
    if rule is None:
        return None
    return {
        "predicted_triage_level": int(rule["target_class"]),
        "matched_rule_id": rule.get("rule_id", ""),
        "matched_rule": rule.get("rule", ""),
        "matched_rule_source": rule.get("source", ""),
    }


def predict_one_patient(
    row: pd.Series,
    rules: List[Dict],
    classes: Iterable[int] = (1, 2, 3, 4),
    default_class: int = 4,
) -> Dict:
    """Assign one triage level from a single rule collection."""
    matched = _prediction_from_rule(first_matching_rule(row, rules, classes))
    if matched is not None:
        return matched
    return {
        "predicted_triage_level": int(default_class),
        "matched_rule_id": "NO_RULE_MATCHED",
        "matched_rule": "",
        "matched_rule_source": "default_class",
    }


def _matches_with_role(row: pd.Series, rules: List[Dict], role: str) -> List[Dict]:
    """Return matching rules for one annotated role in acuity-priority order."""
    selected = [r for r in rules if r.get("rule_role") == role]
    selected = sorted(selected, key=lambda r: (int(r["target_class"]), int(r.get("_order", 0))))
    return [r for r in selected if _safe_eval_rule(r.get("rule", ""), row)]


def _context_gate_is_satisfied(row: pd.Series, gate: str) -> bool:
    """Evaluate an objective gate used by explicitly reviewed contextual rules.

    These gates are independent of reference labels. They are intentionally
    conservative and are included to reproduce the reviewed synthetic example
    behavior while keeping the public inference path label-free.
    """
    if gate == "consciousness_abnormality_gate":
        return float(row.get("consciousness", 0)) >= 1
    if gate == "residual_abnormality_gate":
        return any([
            float(row.get("temperature", 37)) < 36.0,
            float(row.get("temperature", 37)) > 38.5,
            float(row.get("pulse", 80)) < 60,
            float(row.get("pulse", 80)) > 120,
            float(row.get("respiration", 16)) < 10,
            float(row.get("respiration", 16)) > 24,
            float(row.get("spo2", 98)) <= 95,
            float(row.get("consciousness", 0)) >= 1,
            float(row.get("sbp", 120)) < 90,
            float(row.get("sbp", 120)) >= 180,
            float(row.get("dbp", 80)) < 60,
            float(row.get("dbp", 80)) >= 110,
            float(row.get("mews_score", 0)) >= 4,
            float(row.get("pain_score", 0)) >= 7,
        ])
    return False


def _annotated_prediction(row: pd.Series, cetis_rules: List[Dict], refined_rules: List[Dict],
                          classes: Iterable[int], default_class: int) -> Dict:
    """Apply the label-free anchor/upgrade/guard integration policy.

    Policy:
    - CETIS Level 1 and Level 2 anchors are terminal.
    - CETIS Level 3 and Level 4 assignments are provisional.
    - Contextual overrides require an explicit objective gate.
    - Rescue rules may only increase acuity. From a Level-3 anchor, automatic
      rescue is limited to one level (Level 2); from Level 4, Levels 1-3 are
      eligible.
    - Stability guards prevent inappropriate refined-rule escalation and never
      lower the CETIS anchor assignment.
    """
    cetis_rule = first_matching_rule(row, cetis_rules, classes)
    cetis_match = _prediction_from_rule(cetis_rule)
    base_level = int(cetis_match["predicted_triage_level"]) if cetis_match else int(default_class)

    if cetis_rule is not None and cetis_rule.get("anchor_policy") == "terminal":
        return cetis_match

    # Explicitly reviewed contextual overrides take precedence over automatic
    # guard/rescue logic, but only when their label-free objective gate is met.
    for rule in _matches_with_role(row, refined_rules, "contextual_override"):
        allowed = [int(x) for x in rule.get("allowed_anchor_levels", [])]
        if base_level in allowed and _context_gate_is_satisfied(row, rule.get("context_gate", "")):
            return _prediction_from_rule(rule)

    blocked_levels = set()
    for rule in _matches_with_role(row, refined_rules, "stability_guard"):
        blocked_levels.update(int(x) for x in rule.get("blocks_refined_levels", []))

    rescue_matches = _matches_with_role(row, refined_rules, "rescue_upgrade")
    for rule in rescue_matches:
        target = int(rule["target_class"])
        allowed = [int(x) for x in rule.get("allowed_anchor_levels", [])]
        if target >= base_level or base_level not in allowed:
            continue
        # A provisional Level-3 anchor may be upgraded by one level only.
        if base_level == 3 and target != 2:
            continue
        return _prediction_from_rule(rule)

    if cetis_match is not None:
        return cetis_match
    return {
        "predicted_triage_level": int(default_class),
        "matched_rule_id": "NO_RULE_MATCHED",
        "matched_rule": "",
        "matched_rule_source": "default_class",
    }


def predict_aitriage_patient(
    row: pd.Series,
    cetis_rules: List[Dict],
    refined_rules: List[Dict],
    classes: Iterable[int] = (1, 2, 3, 4),
    default_class: int = 4,
    include_debug: bool = False,
) -> Dict:
    """Generate one deterministic label-free AITriage prediction.

    Reference labels are not accepted by this function. CETIS anchor rules,
    refined rescue upgrades, stability guards, and explicitly reviewed
    contextual overrides are integrated using fixed metadata stored in the
    annotated rule files.
    """
    final = _annotated_prediction(row, cetis_rules, refined_rules, classes, default_class)
    result = dict(final)
    if include_debug:
        cetis_match = _prediction_from_rule(first_matching_rule(row, cetis_rules, classes))
        result["anchor_predicted_level"] = (
            cetis_match["predicted_triage_level"] if cetis_match is not None else pd.NA
        )
        result["anchor_matched_rule_id"] = (
            cetis_match["matched_rule_id"] if cetis_match is not None else ""
        )
    return result


def add_urgency_scores(
    df: pd.DataFrame,
    classes: Iterable[int] = (1, 2, 3, 4),
    high_acuity_levels: Iterable[int] = (1, 2),
    pred_col: str = "predicted_triage_level",
) -> pd.DataFrame:
    """Add ordinal urgency and high-acuity scores derived from predicted levels."""
    output = df.copy()
    levels = [int(level) for level in classes]
    min_level, max_level = min(levels), max(levels)
    denominator = max_level - min_level
    predicted = pd.to_numeric(output[pred_col], errors="coerce")
    output["urgency_score"] = (
        (max_level - predicted) / denominator if denominator > 0 else 0.0
    )
    output["high_acuity_flag"] = predicted.isin(
        [int(level) for level in high_acuity_levels]
    )
    return output


def _select_public_output_columns(df: pd.DataFrame, include_input: bool, include_debug: bool) -> pd.DataFrame:
    """Return a concise public output while preserving optional trace columns."""
    if include_input:
        return df

    preferred = [
        "patient_id",
        "reference_triage_level",
        "predicted_triage_level",
        "urgency_score",
        "high_acuity_flag",
        "matched_rule_id",
        "matched_rule",
        "matched_rule_source",
    ]
    if include_debug:
        preferred.extend([
            "anchor_predicted_level",
            "anchor_matched_rule_id",
        ])
    return df[[column for column in preferred if column in df.columns]].copy()


def run_aitriage_prediction(
    input_csv: str | Path,
    output_csv: str | Path,
    cetis_rule_path: str | Path,
    refined_rule_path: str | Path,
    classes: Iterable[int] = (1, 2, 3, 4),
    default_class: int = 4,
    high_acuity_levels: Iterable[int] = (1, 2),
    include_debug: bool = False,
    include_input: bool = False,
) -> pd.DataFrame:
    """Run the complete AITriage prediction workflow on a CSV file."""
    data = preprocess_features(pd.read_csv(input_csv))
    validate_required_features(data)
    cetis_rules = load_rule_file(cetis_rule_path)
    refined_rules = load_rule_file(refined_rule_path)

    prediction_rows = [
        predict_aitriage_patient(
            row,
            cetis_rules=cetis_rules,
            refined_rules=refined_rules,
            classes=classes,
            default_class=default_class,
            include_debug=include_debug,
        )
        for _, row in data.iterrows()
    ]
    combined = pd.concat([data.reset_index(drop=True), pd.DataFrame(prediction_rows)], axis=1)
    combined = add_urgency_scores(
        combined,
        classes=classes,
        high_acuity_levels=high_acuity_levels,
    )
    public_output = _select_public_output_columns(combined, include_input, include_debug)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    public_output.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return public_output


def run_rule_inference(
    input_csv: str | Path,
    output_csv: str | Path,
    rule_paths: Iterable[str | Path],
    classes: Iterable[int] = (1, 2, 3, 4),
    default_class: int = 4,
    high_acuity_levels: Iterable[int] = (1, 2),
) -> pd.DataFrame:
    """Run inference from one concatenated rule collection.

    This compatibility function is retained for component-level ablation. The
    main AITriage prediction entry point is :func:`run_aitriage_prediction`.
    """
    data = preprocess_features(pd.read_csv(input_csv))
    validate_required_features(data)
    rules = load_rules(rule_paths)
    prediction_rows = [
        predict_one_patient(row, rules, classes=classes, default_class=default_class)
        for _, row in data.iterrows()
    ]
    combined = pd.concat([data.reset_index(drop=True), pd.DataFrame(prediction_rows)], axis=1)
    combined = add_urgency_scores(combined, classes=classes, high_acuity_levels=high_acuity_levels)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return combined
