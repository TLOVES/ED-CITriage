from pathlib import Path

import pandas as pd

from aitriage.rule_engine import run_aitriage_prediction


def test_predictions_do_not_depend_on_reference_labels(tmp_path):
    root = Path(__file__).resolve().parents[1]
    original = pd.read_csv(root / "data" / "example_input.csv")

    def run(input_df, filename):
        input_path = tmp_path / f"{filename}_input.csv"
        output_path = tmp_path / f"{filename}_output.csv"
        input_df.to_csv(input_path, index=False)
        return run_aitriage_prediction(
            input_csv=input_path,
            output_csv=output_path,
            cetis_rule_path=root / "rules" / "cetis_2020_ci_rules.json",
            refined_rule_path=root / "rules" / "llm_refined" / "deepseek_r1_llm_refined_rules.json",
        )

    base = run(original, "base")

    shuffled = original.copy()
    shuffled["reference_triage_level"] = shuffled["reference_triage_level"].sample(
        frac=1, random_state=42
    ).values
    shuffled_result = run(shuffled, "shuffled")

    without_label = original.drop(columns=["reference_triage_level"])
    without_label_result = run(without_label, "without_label")

    assert base["predicted_triage_level"].tolist() == shuffled_result["predicted_triage_level"].tolist()
    assert base["predicted_triage_level"].tolist() == without_label_result["predicted_triage_level"].tolist()
