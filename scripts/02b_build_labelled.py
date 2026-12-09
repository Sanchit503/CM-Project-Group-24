"""Grader examples from human-labelled error datasets (PriMock57 human eval, MedVAL-Bench).

  python scripts/02b_build_labelled.py
Out: data/processed/labelled/{primock,medval}_{train,dev,test}.jsonl + stats.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import load_config  # noqa: E402
from medscribe.planting.labelled_sources import build  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(build(load_config()), indent=1, default=int))
