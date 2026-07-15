# AITriage

Objective clinical indicator-based AI triage for emergency patients under resource constraints.

AITriage is a deterministic rule-based emergency triage framework. LLMs are used only during **offline rule refinement**. During prediction, fixed CETIS-2020-CI objective rules and fixed LLM-refined supplementary rules are evaluated locally. The final output is the more urgent matched triage level, together with the rule that supports the assignment.

The original patient-level clinical datasets are not included because of patient privacy and institutional data-use restrictions. Synthetic example data are provided to demonstrate the complete public workflow.

## Repository contents

- Synthetic example data and an English data dictionary.
- CETIS-2020-CI objective anchor rules.
- Final LLM-refined supplementary rules for DeepSeek-r1, Qwen3, GPT-5, and Gemini3.
- Cleaned scripts for rule development, prediction, performance evaluation, ablation, and reader-study analysis.
- A local Streamlit demonstration interface.
- Documentation for prediction, evaluation, and potential local deployment.

Exact numerical reproduction of the manuscript results requires access to the original institutional clinical datasets under appropriate approval. The public repository supports code-level reproducibility and synthetic-data workflow demonstration.

## Installation

```bash
conda create -n aitriage python=3.11 -y
conda activate aitriage
pip install -r requirements.txt
export PYTHONPATH=$PWD/src:$PWD
```

## Public workflow

| Step | Script | Purpose |
|---|---|---|
| 01 | `scripts/01_rule_development_refinement.py` | Offline candidate-rule generation and LLM-based rule refinement using private labelled development data. |
| 02 | `scripts/02_run_aitriage_prediction.py` | Generate final AITriage predictions from objective clinical indicators. |
| 03 | `scripts/03_evaluate_predictions.py` | Calculate classification, ordinal, ranking, high-acuity, DCA, AUROC/AUPRC, and bootstrap 95% CI metrics. |
| 04 | `scripts/04_run_ablation.py` | Run the public component ablation available from the published rule files. |
| 05 | `scripts/05_reader_study_statistics.py` | Analyze local de-identified nurse reader-study files. |

## Step 02: run AITriage prediction

```bash
python scripts/02_run_aitriage_prediction.py \
  --input data/example_input.csv \
  --cetis-rules rules/cetis_2020_ci_rules.json \
  --refined-rules rules/llm_refined/deepseek_r1_llm_refined_rules.json \
  --output outputs/example_predictions.csv
```

The prediction script evaluates the two fixed rule sources independently and selects the more urgent matched level. Reference labels are not required and do not influence prediction. When a reference label exists in a labelled example or local test file, it is preserved only for the subsequent evaluation step.

The default output is concise:

- `patient_id`
- `reference_triage_level`, when available
- `predicted_triage_level`
- `urgency_score`
- `high_acuity_flag`
- `matched_rule_id`
- `matched_rule`
- `matched_rule_source`

Use `--debug` only for local troubleshooting when intermediate rule-source matches are needed. Use `--include-input-columns` to retain all standardized input features in the output.

For labelled retrospective experiments that reproduce the manuscript testing sequence, append `--retrospective-evaluation`. This option is not used by the interactive local interface or prospective prediction path, and it does not add intermediate process columns to the default output.

## Step 03: evaluate completed predictions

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

The evaluation script is separate from prediction. It uses reference labels only after predictions have been generated.

## Step 01: offline rule development

```bash
python scripts/01_rule_development_refinement.py \
  --data /path/to/private_rule_development_data.csv \
  --output-dir outputs/rule_development \
  --n-experiments 50
```

Personal paths and hard-coded API keys have been removed. LLM settings are read from environment variables defined locally through `.env.example`. Never commit a real `.env` file or API key.

## Step 04: public ablation

```bash
python scripts/04_run_ablation.py \
  --input data/example_input.csv \
  --cetis-rules rules/cetis_2020_ci_rules.json \
  --refined-rules rules/llm_refined/deepseek_r1_llm_refined_rules.json \
  --output-dir outputs/ablation_demo
```

The public ablation compares CETIS-2020-CI rules only, LLM-refined rules only, and the final AITriage integration. The complete manuscript ablation additionally requires private RF model and rule files that are not included in the public repository.

## Local interactive demo

```bash
streamlit run demo/streamlit_app.py
```

The demo accepts objective clinical indicators and returns the final predicted triage level, urgency score, high-acuity flag, and matched rule. It runs locally and does not call an LLM during prediction.

## Example outputs

The folder `examples/demo_outputs/` contains a concise prediction CSV, an evaluation workbook, and a DCA plot generated from synthetic labelled example data using the retrospective evaluation option. These files demonstrate output format only and should not be interpreted as clinical performance evidence.

## Data availability

The original patient-level data are not publicly redistributed. Synthetic data are provided in `data/example_input.csv`. Local private data should be stored outside the repository, and `.gitignore` excludes common private-data and output locations.

## Clinical-use statement

AITriage is intended as clinical decision support and does not transfer responsibility from healthcare professionals to the algorithm. Site-specific validation, clinician override, audit logging, and ongoing safety monitoring are required before real-world implementation.
