# Prediction and evaluation workflow

AITriage uses two fixed rule sources during prediction:

1. CETIS-2020-CI objective rules provide the clinical anchor for clear physiological abnormalities.
2. LLM-refined rules supplement additional patterns identified during offline rule development.

Both rule sources are evaluated independently. The final assignment is the more urgent matched level, where Level 1 is the highest acuity. When both sources assign the same level, the CETIS rule is retained as the displayed explanation.

The public workflow contains two separate steps:

- `scripts/02_run_aitriage_prediction.py` generates final predictions from objective clinical indicators.
- `scripts/03_evaluate_predictions.py` compares completed predictions with reference labels and calculates performance metrics.

Reference labels are not required for prediction and do not affect rule matching. They may remain in a labelled example or local test file solely for subsequent evaluation.

The default prediction CSV is concise and contains the patient identifier, optional reference label, final predicted level, urgency score, high-acuity flag, and matched rule information. Intermediate rule-source results are available only through the optional `--debug` flag.

## Retrospective manuscript-testing option

The prediction script also provides `--retrospective-evaluation` for labelled local experiments that reproduce the manuscript testing sequence. The option requires a reference label column, but the public output remains concise and contains only the final prediction and matched-rule explanation. It is not used by the Streamlit interface or prospective prediction path.
