from pathlib import Path

import pandas as pd

from aitriage.rule_engine import (
    load_rule_file,
    predict_aitriage_patient,
    run_aitriage_prediction,
)


def test_example_prediction_file(tmp_path):
    root = Path(__file__).resolve().parents[1]
    input_csv = root / "data" / "example_input.csv"
    input_df = pd.read_csv(input_csv)
    output_csv = tmp_path / "predictions.csv"

    result = run_aitriage_prediction(
        input_csv=input_csv,
        output_csv=output_csv,
        cetis_rule_path=root / "rules" / "cetis_2020_ci_rules.json",
        refined_rule_path=root / "rules" / "llm_refined" / "deepseek_r1_llm_refined_rules.json",
    )

    assert output_csv.exists()
    assert len(result) == len(input_df)
    assert result["predicted_triage_level"].notna().all()
    assert "cetis_predicted_level" not in result.columns
    assert "refined_predicted_level" not in result.columns


def test_final_prediction_uses_more_urgent_assignment():
    row = pd.Series({
        "age": 50,
        "sex": 0,
        "temperature": 37.0,
        "pulse": 100,
        "respiration": 18,
        "spo2": 97,
        "consciousness": 0,
        "mews_score": 1,
        "pain_score": 0,
        "sbp": 120,
        "dbp": 80,
    })
    cetis_rules = [{"rule_id": "CETIS_TEST", "rule": "mews_score <= 1.5", "target_class": 4, "source": "CETIS"}]
    refined_rules = [{"rule_id": "REFINED_TEST", "rule": "pulse >= 90", "target_class": 2, "source": "refined", "rule_role": "rescue_upgrade", "allowed_anchor_levels": [4]}]

    result = predict_aitriage_patient(row, cetis_rules, refined_rules)
    assert result["predicted_triage_level"] == 2
    assert result["matched_rule_id"] == "REFINED_TEST"
