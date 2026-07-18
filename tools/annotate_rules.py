#!/usr/bin/env python
"""Pre-annotate CETIS anchor rules and LLM-refined supplementary rules.

The annotation separates four executable roles:
- anchor: objective CETIS rule
- rescue_upgrade: supplementary rule intended to correct under-triage
- stability_guard: rule intended to prevent inappropriate escalation
- contextual_override: explicitly reviewed compatibility rule that is only
  allowed when an objective abnormality gate is present

Automatic labels are derived from the original rationale and are exported with
review flags. They are not a substitute for clinical review.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

FALSE_POSITIVE_TERMS = (
    "预测过高", "阻止", "避免", "不应", "抑制过高", "防止", "非危急", "总体平稳", "生命体征稳定",
)
FALSE_NEGATIVE_TERMS = (
    "预测过低", "低估", "漏判", "捕捉", "升级", "提高警惕", "需识别", "应识别", "风险增加",
)

# These two original DeepSeek rules reproduce the manuscript-style demo
# behavior only when an objective abnormality is also present. They remain
# prominently flagged for clinical review because their rationale and original
# target assignment are not naturally aligned.
CONTEXTUAL_OVERRIDES = {
    "DEEPSEEK_R1_L1_008": "consciousness_abnormality_gate",
    "DEEPSEEK_R1_L1_010": "residual_abnormality_gate",
}


def load(path: Path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    return obj, obj.get("rules", obj if isinstance(obj, list) else [])


def rationale(rule):
    return str(rule.get("rationale_zh") or rule.get("rationale_en") or rule.get("rationale") or "")


def annotate_refined(rule):
    r = dict(rule)
    text = rationale(r)
    has_fp = any(term in text for term in FALSE_POSITIVE_TERMS)
    has_fn = any(term in text for term in FALSE_NEGATIVE_TERMS)
    target = int(r["target_class"])

    if r.get("rule_id") in CONTEXTUAL_OVERRIDES:
        role = "contextual_override"
        status = "manual_review_required"
        reason = "Compatibility override retained for the public synthetic demo; rationale-target alignment requires clinical confirmation."
        r["context_gate"] = CONTEXTUAL_OVERRIDES[r["rule_id"]]
        r["allowed_anchor_levels"] = [3, 4]
    elif has_fp:
        role = "stability_guard"
        status = "auto_prelabelled_review_required"
        reason = "Rationale indicates prevention of over-triage; rule must not be executed as a direct acuity assignment."
        r["blocks_refined_levels"] = [1] if target <= 2 else [1, 2]
    elif has_fn:
        role = "rescue_upgrade"
        status = "auto_prelabelled"
        reason = "Rationale indicates correction of under-triage or missed acuity."
        expression = str(r.get("rule", "")).lower()
        strong_markers = ("sbp < 100", "dbp < 60", "consciousness >= 2", "spo2 <= 88", "respiration <= 8")
        strength = "strong" if any(marker in expression for marker in strong_markers) else "standard"
        r["rescue_strength"] = strength
        if target == 2 and strength != "strong":
            r["allowed_anchor_levels"] = [4]
        else:
            r["allowed_anchor_levels"] = list(range(target + 1, 5))
    else:
        role = "manual_review"
        status = "manual_review_required"
        reason = "Rationale is ambiguous or contains both over- and under-triage language."

    r["rule_role"] = role
    r["annotation_status"] = status
    r["annotation_reason"] = reason
    r["development_error_type"] = (
        "false_positive" if role == "stability_guard" else
        "false_negative" if role == "rescue_upgrade" else
        "mixed_or_contextual"
    )
    return r


def annotate_cetis(rule):
    r = dict(rule)
    target = int(r["target_class"])
    r["rule_role"] = "anchor"
    r["anchor_policy"] = "terminal" if target in (1, 2) else "provisional"
    r["annotation_status"] = "predefined_standard_rule"
    r["annotation_reason"] = (
        "Explicit high-acuity CETIS anchor retained without supplementary override."
        if target in (1, 2)
        else "CETIS baseline assignment may be supplemented by a validated higher-acuity rule."
    )
    return r


def write_wrapped(template, rules, output):
    if isinstance(template, dict):
        out = dict(template)
        out["rules"] = rules
        out["annotation_version"] = "1.0"
        out["annotation_note"] = "Automatic pre-annotation; rules marked for review require clinical confirmation."
    else:
        out = rules
    output.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()
    root = Path(args.repo_root).resolve()
    annotated_dir = root / "rules" / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    suspicious = []
    summary = []

    cetis_path = root / "rules" / "cetis_2020_ci_rules.json"
    template, rules = load(cetis_path)
    annotated = [annotate_cetis(r) for r in rules]
    write_wrapped(template, annotated, annotated_dir / "cetis_2020_ci_annotated_rules.json")
    for r in annotated:
        summary.append([r["rule_id"], r["source"], r["target_class"], r["rule_role"], r["annotation_status"]])

    for path in sorted((root / "rules" / "llm_refined").glob("*_llm_refined_rules.json")):
        template, rules = load(path)
        annotated = [annotate_refined(r) for r in rules]
        write_wrapped(template, annotated, annotated_dir / path.name.replace("_rules.json", "_annotated_rules.json"))
        for r in annotated:
            summary.append([r["rule_id"], r["source"], r["target_class"], r["rule_role"], r["annotation_status"]])
            if "review_required" in r["annotation_status"] or r["rule_role"] == "manual_review":
                suspicious.append([
                    r["rule_id"], r["source"], r["target_class"], r["rule_role"],
                    r.get("rule", ""), rationale(r), r["annotation_reason"], r["annotation_status"],
                ])

    with (root / "rules" / "rule_annotation_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule_id", "source", "target_class", "rule_role", "annotation_status"])
        w.writerows(summary)

    with (root / "rules" / "suspicious_rules.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule_id", "source", "target_class", "prelabelled_role", "rule", "original_rationale", "review_reason", "review_status"])
        w.writerows(suspicious)

    print(f"Annotated rules written to: {annotated_dir}")
    print(f"Suspicious rules requiring review: {len(suspicious)}")


if __name__ == "__main__":
    main()
