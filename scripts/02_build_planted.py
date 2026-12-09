"""Build the grader's training data (planted errors + MEDEC).

Run:  python scripts/02_build_planted.py
Out:  data/processed/planted/{train,dev,test,medec_train,medec_dev,medec_test}.jsonl + stats.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.planting.build_dataset import build  # noqa: E402

if __name__ == "__main__":
    stats = build()
    print(json.dumps({k: v for k, v in stats.items() if k != "operators_train"}, indent=1))
    print("operators in train:")
    for op, n in stats["operators_train"].items():
        print(f"  {op:26s} {n}")
