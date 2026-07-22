#!/usr/bin/env python
"""Offline candidate-rule generation and LLM-based rule refinement.

This is a cleaned, configurable version of the original main_3.py workflow. It
removes hard-coded personal paths and API keys. API settings are read from
environment variables:

    OPENAI_API_KEY
    OPENAI_BASE_URL
    AITRIAGE_LLM_MODEL

This script is intended for the rule-development cohort only. It should not be
used during local clinical inference. Independent validation should use the fixed
rule set with scripts/02_run_aitriage_prediction.py and then evaluate completed predictions with
scripts/03_evaluate_predictions.py.

Offline development helpers are provided under ``aitriage.development`` and
are installed with the main package.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from aitriage.development import functions as development_utils
from aitriage.development import model_functions as llm_rule_utils
from aitriage.development import rule_functions as candidate_rule_utils
from aitriage.development.rule_loader import RuleLoader


DEFAULT_FEATURE_COLUMNS = [
    "年龄", "性别", "体温", "脉搏", "呼吸", "血氧饱和度", "意识",
    "MEWS评分", "疼痛评分", "收缩压", "舒张压",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline AITriage rule refinement experiments.")
    parser.add_argument("--data", required=True, help="Rule-development CSV file.")
    parser.add_argument("--output-dir", required=True, help="Output directory for experiments.")
    parser.add_argument("--label-col", default="预检分级")
    parser.add_argument("--feature-cols", nargs="+", default=DEFAULT_FEATURE_COLUMNS)
    parser.add_argument("--n-experiments", type=int, default=50)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--rf-n-estimators", type=int, default=100)
    parser.add_argument("--rf-max-depth", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=3)
    return parser.parse_args()


def call_llm(prompt: str, temperature: float, top_p: float, max_retries: int) -> str:
    """Call the configured LLM API for offline rule refinement."""
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model_name = os.getenv("AITRIAGE_LLM_MODEL")
    if not api_key or not model_name:
        raise RuntimeError(
            "Missing LLM configuration. Please set OPENAI_API_KEY and AITRIAGE_LLM_MODEL. "
            "OPENAI_BASE_URL is optional depending on the provider."
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is required for offline LLM rule refinement. Install requirements.txt first.") from exc

    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
                temperature=temperature,
                top_p=top_p,
            )
            response = ""
            for chunk in completion:
                if chunk.choices and chunk.choices[0].delta.content:
                    response += chunk.choices[0].delta.content
            return response.strip()
        except Exception as exc:
            print(f"LLM call failed on attempt {attempt + 1}/{max_retries}: {exc}")
            time.sleep(2)
    return "API_ERROR"


def run_one_experiment(args: argparse.Namespace, experiment_id: int, random_seed: int) -> None:
    print(f"===== Experiment {experiment_id} | seed={random_seed} =====")
    exp_dir = Path(args.output_dir) / f"exp_{experiment_id}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    df = development_utils.feature_engineering(df)
    df[args.label_col] = development_utils.normalize_triage_labels(df[args.label_col])

    X_train, X_val, X_test, y_train, y_val, y_test = development_utils.split_and_combine_data(
        df, args.label_col, args.feature_cols, random_state=random_seed
    )

    rf_model = RandomForestClassifier(
        n_estimators=args.rf_n_estimators,
        max_depth=args.rf_max_depth,
        random_state=random_seed,
        n_jobs=-1,
    )
    rf_val_acc, rf_test_acc, _, _ = development_utils.train_and_evaluate(
        rf_model, X_train, X_val, X_test, y_train, y_val, y_test
    )
    print(f"Random Forest validation accuracy: {rf_val_acc:.4f}; development-test accuracy: {rf_test_acc:.4f}")

    miscases_by_true_label = development_utils.collect_misclassified_cases(
        model=rf_model,
        X_val=X_val,
        y_val=y_val,
        feature_cols=args.feature_cols,
        label_col=args.label_col,
        top_k_per_case=200,
    )
    mis_dir = exp_dir / "misclassified_cases"
    mis_dir.mkdir(exist_ok=True)
    for true_label, df_err in miscases_by_true_label.items():
        df_err.to_csv(mis_dir / f"misclassified_true_{true_label}.csv", index=False, encoding="utf-8-sig")

    data_dir = exp_dir / "datasets"
    data_dir.mkdir(exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv(data_dir / "train_data.csv", index=False, encoding="utf-8-sig")
    pd.concat([X_val, y_val], axis=1).to_csv(data_dir / "validation_data.csv", index=False, encoding="utf-8-sig")
    pd.concat([X_test, y_test], axis=1).to_csv(data_dir / "development_test_data.csv", index=False, encoding="utf-8-sig")

    initial_rules = development_utils.extract_rules(rf_model, args.feature_cols)
    rules_dir = exp_dir / "initial_rules"
    rules_dir.mkdir(exist_ok=True)
    for level in [1, 2, 3, 4]:
        level_rules = [r for r in initial_rules if int(r.get("level")) == level]
        level_rules.sort(key=lambda r: r.get("confidence", 0), reverse=True)
        with open(rules_dir / f"rules_level_{level}.json", "w", encoding="utf-8") as f:
            json.dump({"level": level, "count": len(level_rules), "rules": level_rules}, f, ensure_ascii=False, indent=2)
    candidate_rule_utils.extract_rules(str(rules_dir))

    refined_rules_dir = exp_dir / "refined_rules"
    refined_rules_dir.mkdir(exist_ok=True)
    for level in [1, 2, 3]:
        print(f"Refining Level {level} rules...")
        error_path = mis_dir / f"misclassified_true_{level}.csv"
        error_cases = (
            pd.read_csv(error_path)
            if error_path.exists()
            else pd.DataFrame(columns=[*args.feature_cols, "true_level", "predicted_level"])
        )
        with open(rules_dir / f"rules_candidate_level_{level}.json", "r", encoding="utf-8") as f:
            candidate_rules = json.load(f)["rules"]
        prompt = llm_rule_utils.build_enhanced_prompt(candidate_rules, error_cases, args.feature_cols, level)
        llm_output = call_llm(prompt, args.temperature, args.top_p, args.max_retries)
        refined_rules = llm_rule_utils.parse_llm_output(llm_output)
        with open(refined_rules_dir / f"level_{level}_refined_rules.json", "w", encoding="utf-8") as f:
            json.dump({"category": level, "refined_rules": refined_rules, "llm_output": llm_output}, f, ensure_ascii=False, indent=2)

    loader = RuleLoader(str(refined_rules_dir))
    all_refined_rules = loader.load_all_rules()
    with open(refined_rules_dir / "combined_rules.json", "w", encoding="utf-8") as f:
        json.dump(all_refined_rules, f, ensure_ascii=False, indent=2)
    print(f"Experiment {experiment_id} finished. Outputs: {exp_dir}")


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.random_seed)
    for experiment_id in range(1, args.n_experiments + 1):
        seed = int(rng.integers(1, 100000))
        run_one_experiment(args, experiment_id, seed)


if __name__ == "__main__":
    main()
