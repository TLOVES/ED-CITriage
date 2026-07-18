#!/usr/bin/env python
"""Evaluate AITriage predictions with ranking, DCA, and bootstrap CIs.

This is the cleaned public version of the original
perfomance_eval_with_ranking_dca_ci_top10_top20_errorbars.py. It removes personal
paths and uses command-line arguments.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from src.aitriage.metrics import safe_read_csv, evaluate_prediction_dataframe, save_evaluation_to_excel, plot_dca


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate AITriage prediction outputs.")
    parser.add_argument("--input", required=True, help="Prediction CSV produced by the rule-matching script.")
    parser.add_argument("--output-xlsx", required=True, help="Excel workbook for metric tables.")
    parser.add_argument("--output-dca-png", default="", help="Optional DCA plot PNG path.")
    parser.add_argument("--true-col", default="reference_triage_level", help="Reference label column. Chinese aliases are also supported.")
    parser.add_argument("--pred-col", default="predicted_triage_level", help="Predicted label column.")
    parser.add_argument("--score-col", default="urgency_score", help="Predicted urgency score column.")
    parser.add_argument("--classes", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--high-acuity-levels", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = safe_read_csv(args.input)
    results = evaluate_prediction_dataframe(
        df,
        true_col=args.true_col,
        pred_col=args.pred_col,
        score_col=args.score_col,
        classes=args.classes,
        high_acuity_levels=args.high_acuity_levels,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.random_state,
        dca_thresholds=np.arange(0.01, 0.99, 0.01),
    )
    save_evaluation_to_excel(results, args.output_xlsx)
    print(f"Saved evaluation workbook: {Path(args.output_xlsx).resolve()}")
    if args.output_dca_png:
        plot_dca(results["decision_curve"], args.output_dca_png)
        print(f"Saved DCA plot: {Path(args.output_dca_png).resolve()}")


if __name__ == "__main__":
    main()
