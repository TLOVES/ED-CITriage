"""Load LLM-refined rule files produced during offline rule development."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


class RuleLoader:
    """Load and merge all refined rule JSON files from a directory."""

    def __init__(self, rules_dir):
        self.rules_dir = Path(rules_dir)
        self.combined_rules = []
        self.category_stats = defaultdict(int)

    def load_all_rules(self):
        """Load and merge all category-level rule files."""
        for filepath in sorted(self.rules_dir.glob("*.json")):
            if filepath.name == "combined_rules.json":
                continue
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    file_data = json.load(f)
                category = file_data.get("category", file_data.get("level", "unknown"))
                refined_rules = file_data.get("refined_rules", file_data.get("rules", []))
                processed_rules = self._process_rules(refined_rules, category)
                self.combined_rules.extend(processed_rules)
                self.category_stats[category] += len(processed_rules)
                print(f"Loaded {filepath.name}: {len(processed_rules)} rules")
            except Exception as exc:
                print(f"Could not load {filepath.name}: {exc}")
        return self.combined_rules

    @staticmethod
    def _process_rules(rules_data, category):
        """Normalize rule records."""
        processed_rules = []
        for rule_item in rules_data:
            if isinstance(rule_item, str):
                rule_text = rule_item
                rule_item = {"rule": rule_text}
            else:
                rule_text = rule_item.get("rule", "")
            if not rule_text or ("(" not in rule_text and "<" not in rule_text and ">" not in rule_text):
                continue
            rule_obj = {"rule": rule_text, "target_class": int(category) if str(category).isdigit() else category}
            if isinstance(rule_item, dict):
                for key in ["rationale", "source", "confidence", "support"]:
                    if key in rule_item:
                        rule_obj[key] = rule_item[key]
            processed_rules.append(rule_obj)
        return processed_rules
