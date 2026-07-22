#!/usr/bin/env python
"""Run AITriage prediction and export a concise, auditable result file.

The script applies the clinically constrained, anchor-guided integration policy.
CETIS-2020-CI rules establish the anchor level. Reviewed LLM-refined rules may
supplement provisional Level-3/4 assignments through contextual overrides,
stability guards, and rescue upgrades. Reference labels are preserved only for
evaluation and never affect prediction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from aitriage.rule_engine import run_aitriage_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run deterministic AITriage prediction.")
    parser.add_argument("--input", required=True, help="Input CSV with objective clinical indicators.")
    parser.add_argument("--output", required=True, help="Output CSV with final AITriage predictions.")
    parser.add_argument(
        "--cetis-rules",
        default="rules/annotated/cetis_2020_ci_annotated_rules.json",
        help="Reviewed CETIS anchor-rule JSON.",
    )
    parser.add_argument(
        "--refined-rules",
        default="rules/annotated/deepseek_r1_llm_refined_annotated_rules.json",
        help="Reviewed LLM-refined supplementary-rule JSON.",
    )
    parser.add_argument("--classes", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--high-acuity-levels", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--default-class", type=int, default=4)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Include the initial CETIS anchor match for local troubleshooting.",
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
    )
    print(f"Saved predictions: {Path(args.output).resolve()}")
    print(f"Processed patients: {len(result)}")
    print("Prediction distribution:")
    print(result["predicted_triage_level"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
