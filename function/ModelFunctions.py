"""Prompt construction and LLM-output parsing for offline rule refinement."""

from __future__ import annotations

import re
import time


def format_case(case, feature_cols):
    """Format one validation error case for the prompt."""
    features = ", ".join(f"{col}: {case[col]}" for col in feature_cols if col in case.index)
    return f"{features} | true_level: {case['true_level']}, predicted_level: {case['predicted_level']}"


def build_enhanced_prompt(candidate_rules, error_cases, feature_cols, target_level):
    """Build an English prompt for LLM-based refinement of one triage level."""
    rules_str = "\n".join([
        f"{i + 1}. {rule.get('condition', rule.get('rule', ''))} [covered_rules: {rule.get('covered_rules', 0)}, confidence: {rule.get('avg_confidence', 0):.2f}]"
        for i, rule in enumerate(candidate_rules)
    ]) if candidate_rules else "No candidate rules available."

    over_cases = []
    under_cases = []
    for _, row in error_cases.iterrows():
        if row.get("predicted_level") < target_level:
            over_cases.append(f"- {format_case(row, feature_cols)}")
        elif row.get("predicted_level") > target_level:
            under_cases.append(f"- {format_case(row, feature_cols)}")

    prompt = f"""
You are helping optimize a transparent emergency-triage decision-support rule set.
The current target is triage Level {target_level}.

Clinical feature definitions:
- consciousness follows AVPU coding: 0 Alert, 1 Voice response, 2 Pain response, 3 Unresponsive.
- Higher MEWS score indicates more severe physiologic instability.
- Higher pain score indicates more severe pain.
- Sex is coded as 1 male and 0 female.
- Triage Level 1 is the most urgent, followed by Level 2, Level 3, and Level 4.

Candidate rules:
{rules_str}

Representative over-estimated cases, where the model predicted a more severe level than the reference Level {target_level}:
{chr(10).join(over_cases) if over_cases else 'None.'}

Representative under-estimated cases, where the model predicted a less severe level than the reference Level {target_level}:
{chr(10).join(under_cases) if under_cases else 'None.'}

Task:
Generate 10 clinically interpretable rules to improve recognition of Level {target_level} patients.
Use only the listed objective features. Each rule should use comparisons connected by AND or OR.

Output format:
<new_rule>
rule: [condition expression]
rationale: [brief clinical rationale and error type addressed]
</new_rule>
"""
    return prompt.strip()


def predict_with_api(client, model, prompt, max_retries=3):
    """Call a chat-completion API with a retry mechanism."""
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], stream=True)
            reasoning_content, response = "", ""
            for chunk in completion:
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    if getattr(delta, "reasoning_content", None):
                        reasoning_content += delta.reasoning_content
                    if getattr(delta, "content", None):
                        response += delta.content
            return reasoning_content.strip(), response.strip()
        except Exception as exc:
            print(f"API call failed on attempt {attempt + 1}/{max_retries}: {exc}")
            time.sleep(2)
    return "", "API_ERROR"


def parse_llm_output(output):
    """Parse LLM output into a list of rule dictionaries."""
    refined_rules = []
    blocks = re.split(r"</?new_rule>", output, flags=re.IGNORECASE)
    for block in blocks:
        rule_match = re.search(r"(?:rule|规则)\s*[:：]\s*(.+)", block, flags=re.IGNORECASE)
        rationale_match = re.search(r"(?:rationale|理由)\s*[:：]\s*(.+)", block, flags=re.IGNORECASE)
        if rule_match:
            rule = rule_match.group(1).strip().strip("`")
            rationale = rationale_match.group(1).strip() if rationale_match else ""
            refined_rules.append({"rule": rule, "rationale": rationale})
    if refined_rules:
        return refined_rules

    current = {}
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("rule") or line.startswith("规则"):
            if current:
                refined_rules.append(current)
                current = {}
            if ":" in line or "：" in line:
                current["rule"] = re.split(r"[:：]", line, maxsplit=1)[1].strip().strip("`")
        elif line.lower().startswith("rationale") or line.startswith("理由"):
            if ":" in line or "：" in line:
                current["rationale"] = re.split(r"[:：]", line, maxsplit=1)[1].strip()
    if current:
        refined_rules.append(current)
    return refined_rules
