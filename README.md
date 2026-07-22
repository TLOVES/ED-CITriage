# AITriage

Objective clinical indicator-based AI triage for emergency patients under resource constraints.

AITriage is a deterministic rule-based emergency triage framework. Large language models are used only during offline rule refinement. Patient-level inference uses fixed CETIS-2020-CI objective rules and reviewed LLM-refined supplementary rules; no LLM API call is made during prediction.

The original patient-level clinical datasets are not included because of patient privacy and institutional data-use restrictions. Synthetic example data are provided to demonstrate the public workflow.

Exact numerical reproduction of the manuscript results requires access to the original institutional clinical datasets under appropriate approval. The public repository supports code-level reproducibility and synthetic-data workflow demonstration.

## Installation

```bash
conda create -n aitriage python=3.11 -y
conda activate aitriage
pip install -r requirements.txt
```

The project uses a standard `pyproject.toml` package configuration. Manual `PYTHONPATH` modification is not required.

## Public workflow

| Step | Script | Purpose |
|---|---|---|
| 01 | `scripts/01_rule_development_refinement.py` | Generate candidate rules and refine them with an LLM using private labelled development data. |
| 02 | `scripts/02_run_aitriage_prediction.py` | Generate AITriage predictions from objective clinical indicators using reviewed annotated rules. |
| 03 | `scripts/03_evaluate_predictions.py` | Calculate classification, ordinal, ranking, high-acuity, DCA, AUROC/AUPRC, and bootstrap 95% CI metrics. |
| 04 | `scripts/04_run_ablation.py` | Compare CETIS-only, refined-rule-only, and integrated rule configurations. |
| 05 | `scripts/05_reader_study_statistics.py` | Analyze local de-identified nurse reader-study files. |

## Run AITriage prediction

```bash
python scripts/02_run_aitriage_prediction.py \
  --input data/example_input.csv \
  --cetis-rules rules/annotated/cetis_2020_ci_annotated_rules.json \
  --refined-rules rules/annotated/deepseek_r1_llm_refined_annotated_rules.json \
  --output outputs/example_predictions.csv
```

The default output contains:

- `patient_id`
- `reference_triage_level`, when available
- `predicted_triage_level`
- `urgency_score`
- `high_acuity_flag`
- `matched_rule_id`
- `matched_rule`
- `matched_rule_source`

Use `--debug` only for local troubleshooting when the initial CETIS anchor match is needed. Use `--include-input-columns` to retain all standardized input features.

## Evaluate completed predictions

```bash
python scripts/03_evaluate_predictions.py \
  --input outputs/example_predictions.csv \
  --output-xlsx outputs/example_evaluation.xlsx \
  --output-dca-png outputs/example_dca.png \
  --true-col reference_triage_level \
  --pred-col predicted_triage_level \
  --score-col urgency_score \
  --n-bootstrap 1000
```

Evaluation is separate from prediction. Reference labels are used only after predictions have been generated.

## Local interactive demo

```bash
streamlit run demo/streamlit_app.py
```

The demo returns the final predicted triage level, urgency score, high-acuity flag, and matched rule. It loads the reviewed annotated rule files, runs locally, and does not call an LLM during inference.

## Example and validation outputs

The folder `examples/outputs/` contains a concise prediction CSV, an evaluation workbook, and a DCA plot generated from synthetic labelled data. These files demonstrate the executable workflow and output format only; they should not be interpreted as clinical performance evidence.

## Data availability

The original patient-level data are not publicly redistributed. Synthetic data are provided in `data/example_input.csv`.
