"""Candidate-rule extraction utilities for offline AITriage development."""

from __future__ import annotations

import itertools
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction import DictVectorizer


def parse_rules(rules_list):
    """Parse raw decision-path rules into atomic conditions."""
    atomic_rules, all_atoms, rule_sources = [], set(), []
    for rule_dict in rules_list:
        source = rule_dict.get("source", "unknown")
        rule_str = rule_dict.get("rule", "")
        atoms = set()
        matches = re.findall(r"\(([^)]+)\)", rule_str)
        for match in matches:
            parts = match.split()
            if len(parts) >= 3:
                feature, operator, value = parts[0], parts[1], "".join(parts[2:])
                operator = "≤" if operator == "<=" else "≥" if operator == ">=" else operator
                atom = f"{feature} {operator} {value}"
                atoms.add(atom)
                all_atoms.add(atom)
        atomic_rules.append(frozenset(atoms))
        rule_sources.append({"source": source, "original_rule": rule_str, "confidence": rule_dict.get("confidence", 0)})
    return atomic_rules, all_atoms, rule_sources


def get_frequent_atoms(atomic_rules, min_support=0.1):
    """Return atom conditions whose support is above the threshold."""
    counter = Counter()
    for atoms in atomic_rules:
        counter.update(atoms)
    total = max(1, len(atomic_rules))
    return sorted([atom for atom, count in counter.items() if count / total >= min_support], key=lambda x: counter[x], reverse=True)


def generate_candidate_itemsets(level_k, frequent_items):
    """Generate Apriori candidate itemsets."""
    if not level_k:
        return []
    k = len(next(iter(level_k))) if level_k else 1
    candidates = []
    if k == 1:
        for i in range(len(frequent_items)):
            for j in range(i + 1, len(frequent_items)):
                candidates.append(frozenset([frequent_items[i], frequent_items[j]]))
        return candidates
    level_k = list(level_k)
    for i in range(len(level_k)):
        for j in range(i + 1, len(level_k)):
            new_candidate = level_k[i] | level_k[j]
            if len(new_candidate) == k + 1:
                candidates.append(new_candidate)
    return candidates


def apriori(atomic_rules, max_length=3, min_support=0.05):
    """Mine frequent atomic-condition itemsets."""
    total = max(1, len(atomic_rules))
    frequent_atoms = get_frequent_atoms(atomic_rules, min_support)
    previous_level = [frozenset([atom]) for atom in frequent_atoms]
    all_sets = list(previous_level)
    k = 2
    while k <= max_length and previous_level:
        candidates = generate_candidate_itemsets(previous_level, frequent_atoms)
        counts = Counter()
        for rule in atomic_rules:
            for cand in candidates:
                if cand.issubset(rule):
                    counts[cand] += 1
        previous_level = [item for item, count in counts.items() if count / total >= min_support]
        all_sets.extend(previous_level)
        k += 1
    return sorted(all_sets, key=lambda x: len(x), reverse=True)


def cluster_rules(atomic_rules, all_atoms, n_clusters=10):
    """Cluster rules represented by atomic-condition vectors."""
    if not atomic_rules:
        return np.array([]), []
    n_clusters = max(1, min(n_clusters, len(atomic_rules)))
    vectorizer = DictVectorizer(sparse=True)
    X = vectorizer.fit_transform([{atom: 1 for atom in atoms} for atoms in atomic_rules])
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_
    reps = []
    for cluster_id in range(n_clusters):
        indices = np.where(labels == cluster_id)[0]
        if len(indices) == 0:
            continue
        distances = [np.linalg.norm(X[idx].toarray()[0] - centers[cluster_id]) for idx in indices]
        reps.append(int(indices[int(np.argmin(distances))]))
    return labels, reps


def select_candidate_rules(atomic_rules, rule_sources, frequent_itemsets, cluster_reps, top_n=50):
    """Select candidate rules from frequent itemsets and cluster representatives."""
    candidates = []
    seen = set()
    for itemset in list(frequent_itemsets)[: top_n * 2]:
        atoms = sorted(list(itemset)) if isinstance(itemset, frozenset) else [str(itemset)]
        condition = " AND ".join([f"({a})" for a in atoms])
        if condition not in seen:
            seen.add(condition)
            candidates.append({"condition": condition, "covered_rules": 0, "avg_confidence": 0.0})
    for idx in cluster_reps:
        atoms = sorted(list(atomic_rules[idx]))
        condition = " AND ".join([f"({a})" for a in atoms])
        if condition and condition not in seen:
            seen.add(condition)
            candidates.append({"condition": condition, "covered_rules": 1, "avg_confidence": rule_sources[idx].get("confidence", 0)})
    return candidates[:top_n]


def extract_rules(rules_dir):
    """Create rules_candidate_level_*.json files from rules_level_*.json files."""
    rules_dir = Path(rules_dir)
    for level in [1, 2, 3, 4]:
        path = rules_dir / f"rules_level_{level}.json"
        if not path.exists():
            print(f"Skipping missing rule file: {path}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            original_rules = json.load(f).get("rules", [])
        atomic_rules, all_atoms, rule_sources = parse_rules(original_rules)
        frequent_itemsets = apriori(atomic_rules, max_length=3, min_support=0.1)
        _, cluster_reps = cluster_rules(atomic_rules, all_atoms, n_clusters=15)
        candidate_rules = select_candidate_rules(atomic_rules, rule_sources, frequent_itemsets, cluster_reps, top_n=100)
        with open(rules_dir / f"rules_candidate_level_{level}.json", "w", encoding="utf-8") as f:
            json.dump({"level": level, "count": len(candidate_rules), "rules": candidate_rules}, f, ensure_ascii=False, indent=2)
        print(f"Level {level}: saved {len(candidate_rules)} candidate rules")
