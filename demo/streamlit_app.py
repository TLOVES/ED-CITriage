"""Local Streamlit demonstration for AITriage.

Run from the repository root:
    streamlit run demo/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aitriage.rule_engine import (
    add_urgency_scores,
    load_rule_file,
    predict_aitriage_patient,
)

st.set_page_config(page_title="AITriage demo", layout="wide")
st.title("AITriage local rule-engine demo")
st.caption("Research demonstration only. The output supports, but does not replace, clinical judgment.")

model_name = st.sidebar.selectbox(
    "Refined rule set",
    ["deepseek_r1", "qwen3", "gpt5", "gemini3"],
)

cetis_rules = load_rule_file(ROOT / "rules" / "annotated" / "cetis_2020_ci_annotated_rules.json")
refined_rules = load_rule_file(
    ROOT / "rules" / "annotated" / f"{model_name}_llm_refined_annotated_rules.json"
)

col1, col2, col3 = st.columns(3)
with col1:
    age = st.number_input("Age", min_value=0, max_value=120, value=65)
    sex = st.selectbox("Sex code", [0, 1], index=1)
    temperature = st.number_input("Temperature (°C)", min_value=25.0, max_value=45.0, value=37.0, step=0.1)
    pulse = st.number_input("Pulse (beats/min)", min_value=0, max_value=260, value=100)
with col2:
    respiration = st.number_input("Respiratory rate (breaths/min)", min_value=0, max_value=80, value=20)
    spo2 = st.number_input("SpO2 (%)", min_value=0, max_value=100, value=95)
    consciousness = st.selectbox(
        "Consciousness",
        [0, 1, 2, 3],
        format_func=lambda value: {
            0: "Alert",
            1: "Voice",
            2: "Pain",
            3: "Unresponsive",
        }[value],
    )
    mews_score = st.number_input("MEWS score", min_value=0.0, max_value=20.0, value=2.0, step=0.5)
with col3:
    pain_score = st.number_input("Pain score", min_value=0.0, max_value=10.0, value=3.0, step=0.5)
    sbp = st.number_input("Systolic BP (mmHg)", min_value=0, max_value=300, value=130)
    dbp = st.number_input("Diastolic BP (mmHg)", min_value=0, max_value=200, value=80)

patient = pd.Series({
    "age": age,
    "sex": sex,
    "temperature": temperature,
    "pulse": pulse,
    "respiration": respiration,
    "spo2": spo2,
    "consciousness": consciousness,
    "mews_score": mews_score,
    "pain_score": pain_score,
    "sbp": sbp,
    "dbp": dbp,
})

if st.button("Run AITriage"):
    result = predict_aitriage_patient(
        patient,
        cetis_rules=cetis_rules,
        refined_rules=refined_rules,
        classes=[1, 2, 3, 4],
        default_class=4,
    )
    scored = add_urgency_scores(pd.DataFrame([result]))
    level = int(scored.loc[0, "predicted_triage_level"])

    st.subheader(f"Predicted triage level: Level {level}")
    metric1, metric2 = st.columns(2)
    metric1.metric("Urgency score", f"{scored.loc[0, 'urgency_score']:.3f}")
    metric2.metric("High-acuity flag", "Yes" if bool(scored.loc[0, "high_acuity_flag"]) else "No")
    st.write("Matched rule ID:", result["matched_rule_id"])
    st.code(result["matched_rule"] or "No rule matched; the default level was used.")
    st.write("Rule source:", result["matched_rule_source"])
    st.info("The demo runs locally with fixed rules and does not call an LLM during prediction.")
