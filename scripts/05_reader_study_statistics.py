#!/usr/bin/env python
"""Nurse reader-study summary workflow.

The full reader-study analysis should use the de-identified local reader-study
files. The script demonstrates the expected long-format workflow and avoids hard-coded private paths. It accepts one long-format CSV with columns:
case_id, nurse_id, experience_group, system, reference_triage_level, predicted_triage_level.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize nurse reader-study results.")
    parser.add_argument("--input-long", required=True)
    parser.add_argument("--output-xlsx", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input_long)
    df["correct"] = (df["reference_triage_level"].astype(int) == df["predicted_triage_level"].astype(int)).astype(int)
    by_system = df.groupby("system", observed=True)["correct"].agg(["count", "mean", "std"]).reset_index()
    by_group = df.groupby(["system", "experience_group"], observed=True)["correct"].agg(["count", "mean", "std"]).reset_index()
    by_nurse = df.groupby(["system", "nurse_id"], observed=True)["correct"].mean().reset_index(name="accuracy")
    Path(args.output_xlsx).parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.output_xlsx, engine="openpyxl") as writer:
        by_system.to_excel(writer, sheet_name="system_summary", index=False)
        by_group.to_excel(writer, sheet_name="group_summary", index=False)
        by_nurse.to_excel(writer, sheet_name="nurse_accuracy", index=False)
    print(f"Saved reader-study summary to: {Path(args.output_xlsx).resolve()}")


if __name__ == "__main__":
    main()
