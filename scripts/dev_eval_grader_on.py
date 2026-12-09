"""Evaluate a saved grader on any planted test file (fair old-vs-new comparisons).

  python scripts/dev_eval_grader_on.py --grader models/grader_v1 --test data/processed/planted_v1/test.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import load_config, p  # noqa: E402
from medscribe.train.train_grader import Collate, allowed, evaluate, predict, read_jsonl  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grader", required=True)
    ap.add_argument("--test", required=True)
    args = ap.parse_args()
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    cfg = load_config()
    tok = AutoTokenizer.from_pretrained(p(args.grader))
    model = AutoModelForSequenceClassification.from_pretrained(p(args.grader)).to("cuda")
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    rows = [r for r in read_jsonl(p(args.test)) if set(allowed(r)) <= set(labels)]   # keeps partial-label rows
    pr, _ = predict(model, rows, Collate(tok, labels, cfg["judge"]["max_len"]))
    m = evaluate(rows, pr, labels)
    keys = ("n", "accuracy", "macro_f1", "critical_recall", "critical_called_minor_or_none", "real_error_called_none",
            "real_error_graded_critical", "clinician_critical_graded_major_or_critical",
            "clinician_noncritical_graded_critical", "clinician_noncritical_graded_minor",
            "clinician_critical_minus_noncritical_mean_level", "predicted_share", "real_error_predicted_share")
    print(json.dumps({k: m.get(k) for k in keys}))
    print("unchanged acc:", m["accuracy_by_operator"].get("unchanged"), "| by family:",
          {k: v["acc"] for k, v in m["accuracy_by_family"].items()})
