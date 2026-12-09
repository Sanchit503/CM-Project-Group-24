"""End-to-end judge test on held-back ACI-Bench conversations.

For each test conversation:
  clean    : judge the correct note -> every finding graded above "none" is a false alarm
  planted  : put ONE planted test error into the note, judge it again, and check
             (a) was the error found (a finding on the changed / missing sentence)?
             (b) was its severity right?

This tests Extract + Compare + Grade together, on English text. It does NOT
test translation or Hindi speech; those need DISPLACE-M.

  python scripts/04_eval_judge_end_to_end.py --max-per-note 6
Out: outputs/judge_eval/end_to_end.json, end_to_end_rows.csv
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import apply_overrides, load_config, p  # noqa: E402
from medscribe.data.loaders import load_aci_bench  # noqa: E402
from medscribe.text import split_note  # noqa: E402


def perturb(note_sents, row):
    """Return (new note text, target text used to find the error among findings)."""
    sents = list(note_sents)
    op = row["operator"]
    if op.startswith("insert_"):
        k = random.Random(row["id"]).randrange(len(sents) + 1)
        sents.insert(k, row["claim"])
        return "\n".join(sents), row["claim"]
    if row["original"] not in sents:
        return None, None
    i = sents.index(row["original"])
    if op == "omit_sentence":
        del sents[i]
        return "\n".join(sents), row["original"]
    if row["kind"] == "missing":                       # list item / detail dropped
        new = row.get("new_sentence")
        if not new:                                    # older planted files did not store it
            return None, None
        sents[i] = new
        return "\n".join(sents), row["original"]
    sents[i] = row["claim"]                            # stated: changed sentence
    return "\n".join(sents), row["claim"]


def matches(f, target):
    return fuzz.token_set_ratio(f["claim"], target) >= 85 or (
        f["source"] == "transcript" and fuzz.partial_ratio(target.lower(), f["claim"].lower()) >= 85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-note", type=int, default=6)
    ap.add_argument("--max-notes", type=int, default=0)
    ap.add_argument("--grader", default="model", choices=["model", "rules"])
    ap.add_argument("--grader-dir", help="override judge.grader_dir (e.g. models/grader_v1)")
    ap.add_argument("--test-file", default="data/processed/planted/test.jsonl")
    ap.add_argument("--tag", default="", help="suffix for output files")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. judge.statements.enabled=true")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(), args.set)
    if args.grader_dir:
        cfg["judge"]["grader_dir"] = args.grader_dir
    from medscribe.judge.pipeline import Judge

    judge = Judge(cfg, grader=args.grader)
    test = [json.loads(line) for line in open(p(args.test_file), encoding="utf-8")]
    by_enc = defaultdict(list)
    for r in test:
        by_enc[r["encounter"]].append(r)
    encs = {e.eid: e for e in load_aci_bench()}
    ids = sorted(by_enc)
    if args.max_notes:
        ids = ids[: args.max_notes]
    rows, clean_rows, fa_rows = [], [], []
    retr = judge.comparer.retr

    def sem_match(f, target):   # omission findings may be rewritten statements: compare meaning, not letters
        if f["kind"] != "missing":
            return False
        return float((retr.embed([f["claim"]]) @ retr.embed([target]).T).max()) >= 0.75
    for n, eid in enumerate(ids, 1):
        e = encs[eid]
        sents = [s.text for s in split_note(e.reference_note)]
        clean = judge.judge(e.turns, "\n".join(sents))
        fa = [f for f in clean["findings"] if f["label"] != "none"]
        fa_rows += [{"encounter": eid, "claim": f["claim"], "kind": f["kind"], "reason": f["reason"],
                     "source": f["source"], "label": f["label"], "evidence": " || ".join(f["evidence"])[:600]}
                    for f in fa]
        clean_rows.append({"encounter": eid, "n_sentences": len(sents), "false_alarms": len(fa),
                           "findings_before_grading": len(clean["findings"]),
                           "findings_before_grading_sources": dict(Counter(f["source"] for f in clean["findings"])),
                           "false_alarm_labels": dict(Counter(f["label"] for f in fa)),
                           "false_alarm_sources": dict(Counter(f["source"] for f in fa)),
                           "clean_danger": clean["danger_score"]})
        cand = [r for r in by_enc[eid] if r["family"] != "none"]
        random.Random(eid).shuffle(cand)
        for r in cand[: args.max_per_note]:
            note, target = perturb(sents, r)
            if note is None:
                continue
            res = judge.judge(e.turns, note)
            hits = [f for f in res["findings"] if matches(f, target)]
            sem_hits = hits or [f for f in res["findings"] if sem_match(f, target)]
            best = max(hits, key=lambda f: ["none", "minor", "major", "critical"].index(f["label"])) if hits else None
            rows.append({"encounter": eid, "operator": r["operator"], "family": r["family"], "kind": r["kind"],
                         "true_label": r["label"], "detected": bool(hits), "detected_semantic": bool(sem_hits),
                         "detected_as": best["kind"] if best else None, "judge_label": best["label"] if best else None,
                         "detected_and_not_none": bool(best and best["label"] != "none"),
                         "danger_delta": res["danger_score"] - clean["danger_score"]})
        print(f"{n}/{len(ids)} {eid}: false alarms {len(fa)}, planted so far {len(rows)}", flush=True)

    out = p("outputs/judge_eval")
    out.mkdir(parents=True, exist_ok=True)
    df, cf = pd.DataFrame(rows), pd.DataFrame(clean_rows)
    df.to_csv(out / f"end_to_end_rows{args.tag}{'_rules' if args.grader == 'rules' else ''}.csv", index=False)
    pd.DataFrame(fa_rows).to_csv(out / f"end_to_end_false_alarms{args.tag}{'_rules' if args.grader == 'rules' else ''}.csv",
                                 index=False)
    det = df[df["detected"]]
    summary = {
        "grader": args.grader, "grader_dir": cfg["judge"]["grader_dir"], "test_file": args.test_file,
        "overrides": args.set,
        "n_notes": len(cf), "n_planted": len(df),
        "detection_rate": float(df["detected"].mean()),
        "detection_rate_semantic_omissions": float(df["detected_semantic"].mean()),
        "detection_by_kind_semantic": df.groupby("kind")["detected_semantic"].mean().round(3).to_dict(),
        "detected_and_graded_above_none": float(df["detected_and_not_none"].mean()),
        "severity_exact_when_detected": float((det["judge_label"] == det["true_label"]).mean()) if len(det) else None,
        "critical_detected_and_graded_critical": float(
            ((df["true_label"] == "critical") & (df["judge_label"] == "critical")).sum()
            / max(1, (df["true_label"] == "critical").sum())),
        "detection_by_family": df.groupby("family")["detected"].mean().round(3).to_dict(),
        "detection_by_operator": df.groupby("operator")["detected"].agg(["mean", "count"]).round(3).to_dict("index"),
        "false_alarms_per_clean_note_mean": float(cf["false_alarms"].mean()),
        "findings_per_clean_note_before_grading": float(cf["findings_before_grading"].mean()),
        "findings_before_grading_sources_total": dict(sum((Counter(x) for x in cf["findings_before_grading_sources"]),
                                                          Counter())),
        "false_alarms_per_sentence": float(cf["false_alarms"].sum() / cf["n_sentences"].sum()),
        "false_alarm_labels_total": dict(sum((Counter(x) for x in cf["false_alarm_labels"]), Counter())),
        "false_alarm_sources_total": dict(sum((Counter(x) for x in cf["false_alarm_sources"]), Counter())),
        "clean_note_danger_mean": float(cf["clean_danger"].mean()),
    }
    (out / f"end_to_end{args.tag}{'_rules' if args.grader == 'rules' else ''}.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
