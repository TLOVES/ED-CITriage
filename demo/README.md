# Demo and example outputs

Run the local interface from the repository root after installation:

```bash
streamlit run demo/streamlit_app.py
```

The demo loads the reviewed annotated CETIS and LLM-refined rule files. Its core prediction workflow is the same as `scripts/02_run_aitriage_prediction.py`.

Static files generated from the synthetic `data/example_input.csv` dataset are stored in `examples/outputs/`:

- `example_predictions.csv`: concise patient-level predictions and matched-rule explanations.
- `example_evaluation.xlsx`: classification, ordinal, ranking, high-acuity, and DCA tables.
- `example_dca.png`: example decision-curve plot.

Rerun records are stored in `validation_outputs/`, including the default demo inputs for all four rule sets and batch predictions on the 16 synthetic examples.

These files demonstrate output format only. They are not patient data or evidence of clinical performance.
