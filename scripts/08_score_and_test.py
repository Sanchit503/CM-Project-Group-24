"""Steps 5-6: score every note and test H1, H2 (+ robustness). Also writes the
H3 review sheet for the medical reviewer, and tests H3 once it is filled in.

  python scripts/08_score_and_test.py --dataset primock57 --scribes S
  python scripts/08_score_and_test.py --dataset displace-m --scribes A B C D
  python scripts/08_score_and_test.py --dataset displace-m --h3 outputs/review/h3_review_filled.csv

Out: outputs/results/<dataset>/scores.csv, hypotheses.json, report.md
     outputs/review/<dataset>_h3_review_sheet.csv
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.analysis.hypotheses import h1, h2, h3  # noqa: E402
from medscribe.config import p  # noqa: E402
from medscribe.data import loaders  # noqa: E402
from medscribe.metrics import rouge_l, wer_scores  # noqa: E402
from medscribe.prep.normalize import Normalizer  # noqa: E402
from medscribe.text import severity_rules  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="primock57")
    ap.add_argument("--scribes", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--h3", help="filled review sheet (csv) -> run H3")
    ap.add_argument("--review-notes", type=int, default=50)
    ap.add_argument("--judge-tag", default="", help="read outputs/judge/<dataset>/<scribe><tag>; write results<tag>")
    args = ap.parse_args()
    rules = severity_rules()
    out = p(f"outputs/results/{args.dataset}{args.judge_tag}")
    out.mkdir(parents=True, exist_ok=True)
    if args.h3:
        filled = pd.read_csv(args.h3)
        key = pd.read_csv(p(f"outputs/review/{args.dataset}_h3_judge_key.csv"))
        merged = filled.drop(columns=[c for c in ("judge_label",) if c in filled]).merge(key, on="item_id")
        res = h3(merged)
        (out / "h3.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res, indent=1))
        return

    english = args.dataset == "primock57"
    norm = Normalizer("none" if english else "lexicon", numbers_to_digits=not english)
    if english:
        encs = {e.eid: e for e in loaders.load_primock57()}
    else:   # hypotheses are tested only on recordings with a clinician summary (see split_displace)
        encs = {e.eid: e for e in loaders.split_displace(loaders.load_displace_m())[0]}
    rows, review = [], []
    for s in args.scribes:
        jdir = p(f"outputs/judge/{args.dataset}/{s}{args.judge_tag}")
        for f in sorted(jdir.glob("*.json")):
            j = json.loads(f.read_text(encoding="utf-8"))
            if j["recording"] not in encs:
                continue
            e = encs[j["recording"]]
            sc = json.loads(p(f"outputs/scribes/{args.dataset}/{s}/{e.eid}.json").read_text(encoding="utf-8"))
            ref_text = " ".join(t.text for t in e.turns)        # human transcript, original script
            w = wer_scores(ref_text, sc["asr_text"], norm)
            c = j["counts"]
            rows.append({"recording": e.eid, "scribe": s, "wer": w.get("wer"), "wer_raw": w.get("wer_raw"),
                         "cer": w.get("cer"), "rouge_l": rouge_l(e.reference_note or "", j["note"]),
                         "n_critical": c.get("critical", 0), "n_major": c.get("major", 0),
                         "n_minor": c.get("minor", 0), "n_none": c.get("none", 0),
                         "danger": j["danger_score"]})
            for k, fd in enumerate(j["findings"]):
                if fd["label"] == "none":
                    continue
                review.append({"recording": e.eid, "scribe": s, "finding": k, "type": fd["kind"],
                               "source": fd["source"], "claim": fd["claim"],
                               "evidence": " || ".join(fd["evidence"])[:1500], "judge_label": fd["label"],
                               "reviewer_label": "", "is_real_error (y/n)": "", "comment": ""})
    df = pd.DataFrame(rows)
    df.to_csv(out / "scores.csv", index=False)
    res = {"n_notes": len(df), "H1": h1(df)}
    if df["scribe"].nunique() >= 2:
        res["H2"] = h2(df, rules["weights"], rules["robustness_weights"])
    else:
        res["H2"] = {"status": "needs at least 2 scribes"}
    (out / "hypotheses.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")

    # H3 review sheet: findings from a random sample of notes. The judge's label is NOT
    # shown (it would anchor the reviewer); it goes to a separate key file that H3 merges.
    # Reviewer fills reviewer_label (critical/major/minor/none) and is_real_error.
    # A second sheet lists the same notes so the reviewer can write down errors the judge MISSED.
    rdir = p("outputs/review")
    rdir.mkdir(parents=True, exist_ok=True)
    rv = pd.DataFrame(review)
    if not rv.empty:
        notes = sorted({(r, s) for r, s in zip(rv["recording"], rv["scribe"])})
        random.Random(0).shuffle(notes)
        keep = set(notes[: args.review_notes])
        rv = rv[[(r, s) in keep for r, s in zip(rv["recording"], rv["scribe"])]].sample(frac=1.0, random_state=0)
        rv.insert(0, "item_id", range(len(rv)))
        rv[["item_id", "judge_label"]].to_csv(rdir / f"{args.dataset}{args.judge_tag}_h3_judge_key.csv", index=False)
        rv.drop(columns=["judge_label"]).to_csv(rdir / f"{args.dataset}{args.judge_tag}_h3_review_sheet.csv", index=False,
                                                encoding="utf-8-sig")
        missed = []
        for r, s in sorted(keep):
            j = json.loads(p(f"outputs/judge/{args.dataset}/{s}{args.judge_tag}/{r}.json").read_text(encoding="utf-8"))
            missed.append({"recording": r, "scribe": s, "note": j["note"],
                           "errors_the_list_missed (one per line: text | critical/major/minor)": ""})
        pd.DataFrame(missed).to_csv(rdir / f"{args.dataset}{args.judge_tag}_h3_missed_errors_sheet.csv", index=False,
                                    encoding="utf-8-sig")
    print(df.round(3).to_string(index=False))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
