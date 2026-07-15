#!/usr/bin/env python
"""Run AITriage prediction and export a concise, auditable result file.

The script evaluates CETIS-2020-CI anchor rules and LLM-refined supplementary
rules independently. The final prediction is the more urgent of the two rule
assignments. Reference labels, when present, are preserved only for subsequent
performance evaluation and never affect prediction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from aitriage.rule_engine import run_aitriage_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run deterministic AITriage prediction.")
    parser.add_argument("--input", required=True, help="Input CSV with objective clinical indicators.")
    parser.add_argument("--output", required=True, help="Output CSV with final AITriage predictions.")
    parser.add_argument("--cetis-rules", default="rules/cetis_2020_ci_rules.json")
    parser.add_argument("--refined-rules", required=True, help="Final LLM-refined supplementary rule JSON.")
    parser.add_argument("--classes", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--high-acuity-levels", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--default-class", type=int, default=4)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Include intermediate CETIS and refined-rule matches for local debugging.",
    )
    parser.add_argument(
        "--retrospective-evaluation",
        action="store_true",
        help="Reproduce the labelled manuscript-testing sequence. Omit for prospective/local prediction.",
    )
    parser.add_argument(
        "--reference-col",
        default="reference_triage_level",
        help="Reference label column used only with --retrospective-evaluation.",
    )
    parser.add_argument(
        "--include-input-columns",
        action="store_true",
        help="Keep all standardized input columns in the output instead of the concise public format.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_aitriage_prediction(
        input_csv=args.input,
        output_csv=args.output,
        cetis_rule_path=args.cetis_rules,
        refined_rule_path=args.refined_rules,
        classes=args.classes,
        default_class=args.default_class,
        high_acuity_levels=args.high_acuity_levels,
        include_debug=args.debug,
        include_input=args.include_input_columns,
        retrospective_evaluation=args.retrospective_evaluation,
        reference_col=args.reference_col,
    )
    print(f"Saved predictions: {Path(args.output).resolve()}")
    print(f"Processed patients: {len(result)}")
    print("Prediction distribution:")
    print(result["predicted_triage_level"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
