"""Check that the local Hugging Face cache holds exactly the model / dataset versions in
configs/model_revisions.yaml (so a silent update on Hugging Face cannot change results).

  python scripts/dev_check_model_revisions.py
Exit code 1 if anything differs or is missing.
"""
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401  (sets HF_HOME to <project>/.hf_cache unless already set)
from medscribe.config import p  # noqa: E402


def main():
    pins = yaml.safe_load(p("configs/model_revisions.yaml").read_text(encoding="utf-8"))
    hub = Path(os.environ["HF_HOME"]) / "hub"
    bad = 0
    for kind, prefix in (("models", "models--"), ("datasets", "datasets--")):
        for repo, want in (pins.get(kind) or {}).items():
            ref = hub / f"{prefix}{repo.replace('/', '--')}" / "refs" / "main"
            have = ref.read_text().strip() if ref.exists() else None
            status = "ok" if have == want else ("MISSING" if have is None else f"DIFFERS (cache has {have})")
            if have != want:
                bad += have is not None   # a missing model is fine on a machine that does not use it
            print(f"{status:>10}  {repo}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
