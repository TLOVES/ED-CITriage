# Clinical deployment guide

## Intended deployment

The recommended implementation is an offline or hospital-intranet rule engine. LLMs are used only during offline rule refinement. During prediction, the system loads fixed version-controlled JSON rules and applies deterministic matching to objective clinical indicators.

## Prediction logic

CETIS-2020-CI objective rules and LLM-refined supplementary rules are evaluated independently. The final triage assignment is the more urgent of the two matched levels. This preserves clear high-acuity decisions from the clinical anchor rules while allowing refined rules to identify additional urgent patterns.

## Input

The required input consists of age, sex, temperature, pulse, respiratory rate, SpO2, consciousness, MEWS score, pain score, systolic blood pressure, and diastolic blood pressure.

## Output

The default output contains the final predicted triage level, urgency score, high-acuity flag, matched rule ID, matched rule expression, and rule source. Intermediate rule-source results are excluded from the default clinical-facing output and are available only for local debugging.

## Human oversight

AITriage is intended for clinical decision support. Nurses or physicians should be able to override the recommendation, and override reasons should be logged for audit and safety monitoring.

## Safety monitoring

Before real-world use, each site should conduct local validation and monitor missing data, rule-match rates, override rates, under-triage, over-triage, alert fatigue, and performance drift.
