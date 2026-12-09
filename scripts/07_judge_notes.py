"""Steps 2-4: judge every scribe note (Extract -> Compare -> Grade).

  python scripts/07_judge_notes.py --dataset primock57 --scribes S
  python scripts/07_judge_notes.py --dataset displace-m --scribes A B C D

The judge needs English transcripts. For PriMock57 the human transcript is
already English. For DISPLACE-M it reads the Step 0 output
(data/processed/translations/<rec>.json, from scripts/05_translate.py).

Out: outputs/judge/<dataset>/<scribe>/<rec>.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import apply_overrides, load_config, p  # noqa: E402
from medscribe.data import loaders  # noqa: E402
from medscribe.data.schema import Turn  # noqa: E402


def english_turns(dataset, enc):
    if dataset == "primock57":
        return enc.turns, enc.reference_note
    tr = p(f"data/processed/translations/{enc.eid}.json")
    if not tr.exists():
        raise FileNotFoundError(f"{tr} missing: run scripts/05_translate.py first")
    data = json.loads(tr.read_text(encoding="utf-8"))
    turns = [Turn(speaker=t["speaker"], text=t["en"], seg_id=t["seg_id"]) for u in data["units"] for t in u["turns"]]
    return turns, data.get("summary_en") or enc.reference_note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="primock57")
    ap.add_argument("--scribes", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--grader", default="model", choices=["model", "rules"])
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--judge-tag", default="", help="suffix for the output folder (variant runs)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. judge.statements.enabled=true")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(), args.set)
    from medscribe.judge.pipeline import Judge

    judge = Judge(cfg, grader=args.grader)
    encs = loaders.load_primock57(args.ids) if args.dataset == "primock57" else loaders.load_displace_m()
    if args.ids:
        encs = [e for e in encs if e.eid in args.ids]
    for s in args.scribes:
        src = p(f"outputs/scribes/{args.dataset}/{s}")
        out = p(f"outputs/judge/{args.dataset}/{s}" + ("" if args.grader == "model" else "_rules") + args.judge_tag)
        out.mkdir(parents=True, exist_ok=True)
        for e in encs:
            f = src / f"{e.eid}.json"
            if not f.exists():
                continue
            note = json.loads(f.read_text(encoding="utf-8"))["note"]
            turns, summary = english_turns(args.dataset, e)
            res = judge.judge(turns, note, summary)
            res.update({"recording": e.eid, "scribe": s, "note": note})
            (out / f"{e.eid}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{s}] {e.eid}: danger {res['danger_score']:.0f}  {res['counts']}")


if __name__ == "__main__":
    main()
