"""Rule-only severity grader (baseline for H3).

Uses only the severity-rules file: what the claim is about decides the label.
It cannot say "none", and it cannot see *how* a sentence changed, so it is a
floor for the trained grader to beat on the reviewer's labels (H3).
On planted data it looks better than it is, because the planted labels were
made from the same rules.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import f1_score

from medscribe.config import p
from medscribe.text import categories_of, severity_rules

STATED_SEVERITY = {"danger_sign": "critical", "referral": "critical", "allergy": "critical",
                   "medication": "critical", "diagnosis": "critical", "symptom": "major",
                   "test_or_vital": "major", "follow_up": "major", "advice": "major", "history": "minor",
                   "other_clinical": "major", "nonmedical": "minor"}


def rule_grade(kind: str, claim: str) -> str:
    cats = categories_of(claim)
    if kind == "missing":
        table = severity_rules()["content_severity_for_omission"]
        for cat, sev in table.items():
            if cat in cats:
                return sev
        return "minor"
    return STATED_SEVERITY.get(cats[0], "minor")


def evaluate_rule_baseline(split: str = "test") -> dict:
    rows = [json.loads(line) for line in open(p(f"data/processed/planted/{split}.jsonl"), encoding="utf-8")]
    labels = ["none", "minor", "major", "critical"]
    y = [r["label"] for r in rows]
    pr = [rule_grade(r["kind"], r["claim"]) for r in rows]
    return {"n": len(rows), "accuracy": float(np.mean([a == b for a, b in zip(y, pr)])),
            "macro_f1": float(f1_score(y, pr, labels=labels, average="macro", zero_division=0))}
