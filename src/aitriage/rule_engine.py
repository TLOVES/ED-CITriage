"""Deterministic rule engine for AITriage.

The manuscript-facing inference policy is an acuity-prioritized, anchor-guided
sequential integration strategy:

1. CETIS-2020-CI objective rules are evaluated first to establish an anchor
   triage level.
2. CETIS Level-1 and Level-2 matches are terminal and cannot be downgraded or
   replaced by supplementary rules.
3. CETIS Level-3 and Level-4 matches are provisional. Only pre-reviewed
   LLM-refined rules with an eligible role may modify these assignments.
4. Contextual overrides are evaluated first, followed by stability guards and
   rescue-upgrade rules. Rescue rules may increase acuity only; they may never
   lower the CETIS anchor level.
5. If no eligible supplementary rule applies, the CETIS anchor is retained.

LLMs are not called during inference, and reference triage labels are never used
to assign predictions.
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
    output = str(expr)
    for chinese_name, english_name in sorted(
        COLUMN_ALIASES.items(), key=lambda item: len(item[0]), reverse=True
    ):
        output = output.replace(chinese_name, english_name)
    return output


def normalize_rule_expression(expr: str) -> str:
    """Normalize a rule expression to a restricted Python expression."""
    if expr is None:
        return ""
    normalized = translate_feature_names(str(expr).strip())
    normalized = normalized.replace("（", "(").replace("）", ")")
    normalized = normalized.replace("≤", "<=").replace("≥", ">=").replace("＝", "=")
    normalized = re.sub(r"\bAND\b", "and", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bOR\b", "or", normalized, flags=re.IGNORECASE)
    normalized = normalized.replace("&", " and ").replace("|", " or ")
    normalized = re.sub(r"(?<![<>=!])=(?!=)", "==", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def load_rule_file(path: str | Path) -> List[Dict]:
    """Load rules from a list-style or wrapped JSON rule file."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        rule_object = json.load(file)

    if isinstance(rule_object, list):
        rules = rule_object
    elif isinstance(rule_object, dict) and isinstance(rule_object.get("rules"), list):
        rules = rule_object["rules"]
    elif isinstance(rule_object, dict) and isinstance(rule_object.get("refined_rules"), list):
        rules = rule_object["refined_rules"]
    else:
        raise ValueError(f"Unsupported rule-file format: {path}")

    normalized_rules: List[Dict] = []
    file_stem = path.stem.upper().replace("-", "_")
    for rule_index, item in enumerate(rules, start=1):
        rule = dict(item)
        if "target_class" not in rule and "level" in rule:
            rule["target_class"] = rule["level"]
        if "target_class" not in rule:
            raise ValueError(f"Rule {rule_index} in {path} has no target_class or level.")
        rule.setdefault("rule_id", f"{file_stem}_{rule_index:03d}")
        rule["target_class"] = int(float(rule["target_class"]))
        original_expression = rule.get("rule", "")
        rule.setdefault("rule_original", original_expression)
        rule["rule"] = normalize_rule_expression(original_expression)
        rule["_order"] = rule_index
        normalized_rules.append(rule)
    return normalized_rules


def load_rules(rule_paths: Iterable[str | Path]) -> List[Dict]:
    """Load and concatenate multiple rule files."""
    combined_rules: List[Dict] = []
    for path in rule_paths:
        if path:
            combined_rules.extend(load_rule_file(path))
    return combined_rules


def _safe_eval_rule(expr: str, row: pd.Series) -> bool:
    """Evaluate one version-controlled rule against one patient row."""
    normalized = normalize_rule_expression(expr)
    if not normalized:
        return False
    if not _ALLOWED_PATTERN.fullmatch(normalized):
        raise ValueError(f"Unsafe or unsupported characters in rule expression: {normalized}")
    local_variables = {column: row.get(column) for column in row.index}
    try:
        return bool(eval(normalized, {"__builtins__": {}}, local_variables))
    except (NameError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not evaluate rule expression '{normalized}': {exc}") from exc


def first_matching_rule(
    row: pd.Series,
    rules: List[Dict],
    classes: Iterable[int] = (1, 2, 3, 4),
) -> Optional[Dict]:
    """Return the first rule matched under acuity-prioritized ordering."""
    class_order = sorted({int(level) for level in classes})
    allowed_levels = set(class_order)
    ordered_rules = sorted(
        enumerate(rules),
        key=lambda pair: (
            class_order.index(int(pair[1]["target_class"]))
            if int(pair[1]["target_class"]) in allowed_levels
            else len(class_order),
            pair[0],
        ),
    )
    for _, rule in ordered_rules:
        if int(rule["target_class"]) not in allowed_levels:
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
        "matched_rule": rule.get("rule_original", rule.get("rule", "")),
        "matched_rule_source": rule.get("source", ""),
        "matched_rule_role": rule.get("rule_role", ""),
    }


def _default_prediction(default_class: int) -> Dict:
    return {
        "predicted_triage_level": int(default_class),
        "matched_rule_id": "NO_RULE_MATCHED",
        "matched_rule": "",
        "matched_rule_source": "default_class",
        "matched_rule_role": "default",
    }


def predict_one_patient(
    row: pd.Series,
    rules: List[Dict],
    classes: Iterable[int] = (1, 2, 3, 4),
    default_class: int = 4,
) -> Dict:
    """Assign one triage level from a single rule collection."""
    prediction = _prediction_from_rule(first_matching_rule(row, rules, classes))
    return prediction if prediction is not None else _default_prediction(default_class)


def _matching_rules_with_role(row: pd.Series, rules: List[Dict], role: str) -> List[Dict]:
    """Return matching rules for one reviewed role in acuity-priority order."""
    selected_rules = [rule for rule in rules if rule.get("rule_role") == role]
    selected_rules = sorted(
        selected_rules,
        key=lambda rule: (int(rule["target_class"]), int(rule.get("_order", 0))),
    )
    return [
        rule for rule in selected_rules
        if _safe_eval_rule(rule.get("rule", ""), row)
    ]


def _context_gate_is_satisfied(row: pd.Series, gate: str) -> bool:
    """Evaluate an objective eligibility gate for a reviewed contextual rule."""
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


def _anchor_guided_prediction(
    row: pd.Series,
    cetis_rules: List[Dict],
    refined_rules: List[Dict],
    classes: Iterable[int],
    default_class: int,
) -> Dict:
    """Apply the clinically constrained anchor/guard/rescue integration policy.

    Terminal high-acuity CETIS anchors are retained. Provisional Level-3/4
    anchors may be modified only by pre-reviewed supplementary roles. Stability
    guards block standard upgrades to specified levels. A rule explicitly marked
    ``rescue_strength='strong'`` may proceed despite a general stability guard,
    reflecting its stricter multi-parameter rescue condition.
    """
    cetis_rule = first_matching_rule(row, cetis_rules, classes)
    cetis_prediction = _prediction_from_rule(cetis_rule)
    base_level = (
        int(cetis_prediction["predicted_triage_level"])
        if cetis_prediction is not None
        else int(default_class)
    )

    if cetis_rule is not None and cetis_rule.get("anchor_policy") == "terminal":
        return cetis_prediction

    for rule in _matching_rules_with_role(row, refined_rules, "contextual_override"):
        allowed_anchor_levels = {
            int(level) for level in rule.get("allowed_anchor_levels", [])
        }
        if (
            base_level in allowed_anchor_levels
            and _context_gate_is_satisfied(row, rule.get("context_gate", ""))
        ):
            return _prediction_from_rule(rule)

    blocked_refined_levels: set[int] = set()
    for rule in _matching_rules_with_role(row, refined_rules, "stability_guard"):
        blocked_refined_levels.update(
            int(level) for level in rule.get("blocks_refined_levels", [])
        )

    for rule in _matching_rules_with_role(row, refined_rules, "rescue_upgrade"):
        target_level = int(rule["target_class"])
        allowed_anchor_levels = {
            int(level) for level in rule.get("allowed_anchor_levels", [])
        }
        if target_level >= base_level or base_level not in allowed_anchor_levels:
            continue
        if base_level == 3 and target_level != 2:
            continue
        if (
            target_level in blocked_refined_levels
            and rule.get("rescue_strength") != "strong"
        ):
            continue
        return _prediction_from_rule(rule)

    return cetis_prediction if cetis_prediction is not None else _default_prediction(default_class)


def predict_aitriage_patient(
    row: pd.Series,
    cetis_rules: List[Dict],
    refined_rules: List[Dict],
    classes: Iterable[int] = (1, 2, 3, 4),
    default_class: int = 4,
    include_debug: bool = False,
) -> Dict:
    """Generate one label-free AITriage prediction using reviewed rule roles."""
    result = _anchor_guided_prediction(
        row,
        cetis_rules=cetis_rules,
        refined_rules=refined_rules,
        classes=classes,
        default_class=default_class,
    )

    if include_debug:
        cetis_match = _prediction_from_rule(first_matching_rule(row, cetis_rules, classes))
        result["anchor_predicted_level"] = (
            cetis_match["predicted_triage_level"] if cetis_match else pd.NA
        )
        result["anchor_matched_rule_id"] = cetis_match["matched_rule_id"] if cetis_match else ""
    return result


def add_urgency_scores(
    dataframe: pd.DataFrame,
    classes: Iterable[int] = (1, 2, 3, 4),
    high_acuity_levels: Iterable[int] = (1, 2),
    pred_col: str = "predicted_triage_level",
) -> pd.DataFrame:
    """Add ordinal urgency and high-acuity scores derived from predicted levels."""
    output = dataframe.copy()
    levels = [int(level) for level in classes]
    minimum_level, maximum_level = min(levels), max(levels)
    denominator = maximum_level - minimum_level
    predicted = pd.to_numeric(output[pred_col], errors="coerce")
    output["urgency_score"] = (
        (maximum_level - predicted) / denominator if denominator > 0 else 0.0
    )
    output["high_acuity_flag"] = predicted.isin(
        [int(level) for level in high_acuity_levels]
    )
    return output


def _select_public_output_columns(
    dataframe: pd.DataFrame,
    include_input: bool,
    include_debug: bool,
) -> pd.DataFrame:
    """Return a concise public output while preserving optional trace columns."""
    if include_input:
        return dataframe

    preferred_columns = [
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
        preferred_columns.extend([
            "anchor_predicted_level",
            "anchor_matched_rule_id",
        ])
    return dataframe[
        [column for column in preferred_columns if column in dataframe.columns]
    ].copy()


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
    """Run the complete manuscript-facing AITriage prediction workflow."""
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
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    public_output.to_csv(output_path, index=False, encoding="utf-8-sig")
    return public_output


def run_rule_inference(
    input_csv: str | Path,
    output_csv: str | Path,
    rule_paths: Iterable[str | Path],
    classes: Iterable[int] = (1, 2, 3, 4),
    default_class: int = 4,
    high_acuity_levels: Iterable[int] = (1, 2),
) -> pd.DataFrame:
    """Run simple acuity-prioritized inference for component-level ablation."""
    data = preprocess_features(pd.read_csv(input_csv))
    validate_required_features(data)
    rules = load_rules(rule_paths)
    prediction_rows = [
        predict_one_patient(row, rules, classes=classes, default_class=default_class)
        for _, row in data.iterrows()
    ]
    combined = pd.concat([data.reset_index(drop=True), pd.DataFrame(prediction_rows)], axis=1)
    combined = add_urgency_scores(
        combined,
        classes=classes,
        high_acuity_levels=high_acuity_levels,
    )
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False, encoding="utf-8-sig")
    return combined
