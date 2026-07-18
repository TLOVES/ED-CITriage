#!/usr/bin/env python
"""Run the public component ablation available from published rule files.

The public ablation includes:
1. CETIS-2020-CI rules only.
2. LLM-refined supplementary rules only.
3. Final AITriage integration of both rule sources.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.aitriage.metrics import evaluate_prediction_dataframe
from src.aitriage.rule_engine import run_aitriage_prediction, run_rule_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the public AITriage ablation.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--cetis-rules", required=True)
    parser.add_argument("--refined-rules", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--true-col", default="reference_triage_level")
    parser.add_argument("--classes", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--default-class", type=int, default=4)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_files = {}
    prediction_files["cetis_only"] = output_dir / "cetis_only_predictions.csv"
    run_rule_inference(
        args.input,
        prediction_files["cetis_only"],
        [args.cetis_rules],
        classes=args.classes,
        default_class=args.default_class,
    )

    prediction_files["refined_rules_only"] = output_dir / "refined_rules_only_predictions.csv"
    run_rule_inference(
        args.input,
        prediction_files["refined_rules_only"],
        [args.refined_rules],
        classes=args.classes,
        default_class=args.default_class,
    )

    prediction_files["aitriage"] = output_dir / "aitriage_predictions.csv"
    run_aitriage_prediction(
        input_csv=args.input,
        output_csv=prediction_files["aitriage"],
        cetis_rule_path=args.cetis_rules,
        refined_rule_path=args.refined_rules,
        classes=args.classes,
        default_class=args.default_class,
    )

    summaries = []
    for system, prediction_file in prediction_files.items():
        prediction_df = pd.read_csv(prediction_file)
        results = evaluate_prediction_dataframe(
            prediction_df,
            true_col=args.true_col,
            classes=args.classes,
            n_bootstrap=args.n_bootstrap,
        )
        table = results["all_metrics_with_ci"].copy()
        table.insert(0, "system", system)
        summaries.append(table)

    pd.concat(summaries, ignore_index=True).to_csv(
        output_dir / "ablation_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(f"Saved ablation outputs: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
