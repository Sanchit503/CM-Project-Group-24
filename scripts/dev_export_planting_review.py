"""Export planted examples for the severity-rules role to audit the labels.

  python scripts/dev_export_planting_review.py --per-op 5
Out: outputs/grader/planted_examples_for_review.csv  (fill 'agree (y/n)' and 'your_label')
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import p  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-op", type=int, default=5)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(p("data/processed/planted/train.jsonl"), encoding="utf-8")]
    by = defaultdict(list)
    for r in rows:
        by[r["operator"]].append(r)
    rng = random.Random(0)
    out = []
    for op in sorted(by):
        for r in rng.sample(by[op], min(args.per_op, len(by[op]))):
            out.append({"family": r["family"], "operator": op, "what the note now does": r["kind"],
                        "original sentence": r["original"],
                        "changed / inserted / missing text": r["claim"], "assigned label": r["label"],
                        "agree (y/n)": "", "your_label": "", "comment": ""})
    f = p("outputs/grader/planted_examples_for_review.csv")
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(f, index=False, encoding="utf-8-sig")
    print(f"wrote {len(out)} rows -> {f}")
