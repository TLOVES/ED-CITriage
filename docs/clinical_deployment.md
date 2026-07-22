# Clinical deployment considerations

AITriage is a deterministic decision-support rule engine based on objective clinical indicators. Before local deployment, institutions should validate the fixed rule sets against their own patient population, measurement practices, and triage workflow.

## Inference policy

The deployed engine should use the same anchor-guided integration policy reported in the manuscript. CETIS-2020-CI rules first establish the anchor triage level. Level-1 and Level-2 anchors are terminal. Level-3 and Level-4 anchors may be upgraded only by reviewed supplementary rules that satisfy predefined role, eligibility, and stability constraints. Supplementary rules cannot downgrade an anchor or override a terminal high-acuity assignment. If no eligible upgrade applies, the CETIS anchor is retained.

## Human oversight

AITriage is intended for clinical decision support rather than autonomous triage. Nurses or physicians should be able to override the recommendation, and override reasons should be logged for audit and safety monitoring.

## Local monitoring

Before real-world use, each site should conduct local validation and monitor missing data, rule-match rates, clinician override rates, high-acuity sensitivity, escalation frequency, alert fatigue, and performance drift.
