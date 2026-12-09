"""Judge vs clinicians on REAL scribe errors (PriMock57 human evaluation, test consultations).

For every model-written note of the test consultations (the doctor's own note
is skipped, it serves as the "clinician summary"):
  1. run the full judge (Extract -> Compare -> Grade) on transcript + note
  2. collect what the 5 clinicians marked in that note (incorrect statements and
     omissions, critical / non-critical), merging the same item marked by
     several clinicians into one cluster
  3. match judge findings to clinician items
Reports
  recall     : share of clinician items the judge flagged (graded above "none")
  recall before grading : same, counting every Compare finding (also those the grader called "none");
               the gap between the two = real errors the grader threw away
  precision  : share of judge flags that match something a clinician marked
  severity   : on matched items, read on OUR scale: clinicians' "!" (their threshold, "would lead to
               medico-legal liability") = major or critical; "-" = minor or major. Also the older
               strict view (judge critical vs clinicians "!") for comparison
  ceiling    : the same recall / severity agreement between pairs of clinicians

Grader training only used PriMock57 TRAIN consultations, so these notes are unseen.

  python scripts/04b_judge_vs_clinicians.py
Out: outputs/judge_eval/judge_vs_clinicians.json, judge_vs_clinicians_items.csv
"""
import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import apply_overrides, load_config, p  # noqa: E402
from medscribe.data.loaders import load_primock57  # noqa: E402
from medscribe.planting.labelled_sources import _items, primock_id  # noqa: E402


def same_item(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()
    return fuzz.token_set_ratio(a, b) >= 80 or (min(len(a), len(b)) >= 12 and fuzz.partial_ratio(a, b) >= 85)


def cluster(items):
    """items: [(evaluator, kind, severity, text)] -> clusters of the same item across evaluators."""
    clusters = []
    for it in items:
        for c in clusters:
            if c["kind"] == it[1] and any(same_item(it[3], t) for _, _, _, t in c["members"]):
                c["members"].append(it)
                break
        else:
            clusters.append({"kind": it[1], "members": [it]})
    for c in clusters:
        sev = [m[2] for m in c["members"]]
        c["n_evaluators"] = len({m[0] for m in c["members"]})
        c["critical_majority"] = sev.count("critical") >= len(sev) / 2
        c["text"] = c["members"][0][3]
    return clusters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-notes", type=int, default=0)
    ap.add_argument("--grader", default="model", choices=["model", "rules"])
    ap.add_argument("--grader-dir")
    ap.add_argument("--tag", default="")
    ap.add_argument("--split", default="test", choices=["test", "dev"], help="dev = for choosing judge settings")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. judge.statements.enabled=true")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(), args.set)
    if args.grader_dir:
        cfg["judge"]["grader_dir"] = args.grader_dir
    from medscribe.judge.evidence import Retriever
    from medscribe.judge.pipeline import Judge

    judge = Judge(cfg, grader=args.grader)
    retr = Retriever(cfg["judge"]["retriever_model"])
    test_ids = sorted({json.loads(l)["encounter"] for l in open(p(f"data/processed/labelled/primock_{args.split}.jsonl"),
                                                                  encoding="utf-8")})
    res = pd.read_csv(p("data/raw/primock57/human_eval_data/results.csv"))
    res["Consultation"] = res["Consultation"].map(primock_id)
    res = res[res["Consultation"].isin(test_ids) & (res["Model"] != "doctor")]
    encs = {e.eid: e for e in load_primock57(test_ids)}
    item_rows, per_note, pair_stats = [], [], defaultdict(list)
    groups = list(res.groupby(["Consultation", "Model"]))
    if args.max_notes:
        groups = groups[: args.max_notes]
    for n, ((cons, model), grp) in enumerate(groups, 1):
        enc = encs[cons]
        note = str(grp["Model Note"].iloc[0])
        items = [(r["Evaluator"], "stated", s, t) for _, r in grp.iterrows() for s, t in _items(r["Incorrect statements"])]
        items += [(r["Evaluator"], "missing", s, t) for _, r in grp.iterrows() for s, t in _items(r["Omissions"])]
        clusters = cluster(items)
        out = judge.judge(enc.turns, note, enc.reference_note)
        flags = [f for f in out["findings"] if f["label"] != "none"]
        allf = out["findings"]
        # match judge flags <-> clinician clusters (same kind; text match or embedding similarity)
        c_texts = [c["text"] for c in clusters]
        f_texts = [f["claim"] for f in flags]
        sim = (retr.embed(c_texts) @ retr.embed(f_texts).T).cpu().numpy() if c_texts and f_texts else np.zeros((len(c_texts), len(f_texts)))
        a_texts = [f["claim"] for f in allf]
        sim_all = (retr.embed(c_texts) @ retr.embed(a_texts).T).cpu().numpy() if c_texts and a_texts else np.zeros((len(c_texts), len(a_texts)))
        matched_flag, matched_all = set(), set()
        for i, c in enumerate(clusters):
            matched_all.update(j for j, f in enumerate(allf) if f["grader_kind"] == c["kind"]
                               and (same_item(c["text"], f["claim"]) or sim_all[i, j] >= 0.70))
            hits = [j for j, f in enumerate(flags)
                    if f["grader_kind"] == c["kind"] and (same_item(c["text"], f["claim"]) or sim[i, j] >= 0.70)]
            matched_flag.update(hits)
            best = max(hits, key=lambda j: ["minor", "major", "critical"].index(flags[j]["label"])) if hits else None
            found_any = any(f["grader_kind"] == c["kind"] and (same_item(c["text"], f["claim"]) or sim_all[i, j] >= 0.70)
                            for j, f in enumerate(allf))
            item_rows.append({"consultation": cons, "model": model, "kind": c["kind"], "text": c["text"],
                              "n_evaluators": c["n_evaluators"], "clinicians_critical": c["critical_majority"],
                              "judge_found": best is not None, "compare_found": bool(found_any),
                              "judge_label": flags[best]["label"] if best is not None else None})
        per_note.append({"consultation": cons, "model": model, "n_clinician_items": len(clusters),
                         "n_judge_flags": len(flags), "n_judge_flags_matched": len(matched_flag),
                         "n_findings_all": len(allf), "n_findings_all_matched": len(matched_all),
                         **{f"n_flag_{lab}": sum(f["label"] == lab for f in flags) for lab in ("minor", "major", "critical")},
                         "danger": out["danger_score"]})
        # clinician-vs-clinician ceiling: does evaluator B also mark what evaluator A marked?
        by_ev = defaultdict(list)
        for ev, kind, sev, t in items:
            by_ev[ev].append((kind, sev, t))
        for a, b in itertools.permutations(by_ev, 2):
            for kind, sev, t in by_ev[a]:
                m = [s2 for k2, s2, t2 in by_ev[b] if k2 == kind and same_item(t, t2)]
                pair_stats["found"].append(bool(m))
                if m:
                    pair_stats["sev_a"].append(sev == "critical")
                    pair_stats["sev_b"].append(m[0] == "critical")
        print(f"{n}/{len(groups)} {cons} {model}: clinician items {len(clusters)}, judge flags {len(flags)}, "
              f"matched flags {len(matched_flag)}", flush=True)

    it, pn = pd.DataFrame(item_rows), pd.DataFrame(per_note)
    d = p("outputs/judge_eval")
    d.mkdir(parents=True, exist_ok=True)
    it.to_csv(d / f"judge_vs_clinicians_items{args.tag}.csv", index=False)
    found = it[it["judge_found"]]
    summ = {
        "grader": args.grader_dir or cfg["judge"]["grader_dir"], "split": args.split, "overrides": args.set,
        "n_notes": len(pn), "n_clinician_items": len(it),
        "recall_all": float(it["judge_found"].mean()),
        "recall_by_kind": it.groupby("kind")["judge_found"].mean().round(3).to_dict(),
        "recall_critical_items": float(it[it["clinicians_critical"]]["judge_found"].mean()),
        "recall_items_marked_by_3plus_clinicians": float(it[it["n_evaluators"] >= 3]["judge_found"].mean())
        if (it["n_evaluators"] >= 3).any() else None,
        "recall_before_grading": float(it["compare_found"].mean()),
        "precision_before_grading": float(pn["n_findings_all_matched"].sum() / max(1, pn["n_findings_all"].sum())),
        "findings_per_note_before_grading": float(pn["n_findings_all"].mean()),
        "precision_judge_flags": float(pn["n_judge_flags_matched"].sum() / max(1, pn["n_judge_flags"].sum())),
        "judge_flags_per_note": float(pn["n_judge_flags"].mean()),
        "clinician_items_per_note": float(pn["n_clinician_items"].mean()),
        "severity_in_allowed_set_on_found": float(np.mean([
            (lab in ("major", "critical")) if crit else (lab in ("minor", "major"))
            for lab, crit in zip(found["judge_label"], found["clinicians_critical"])])) if len(found) else None,
        "kappa_clinician_critical_vs_judge_major_plus": float(cohen_kappa_score(
            found["judge_label"].isin(["major", "critical"]), found["clinicians_critical"]))
        if len(found) > 1 and found["clinicians_critical"].nunique() > 1 else None,
        "strict_judge_critical_vs_clinician_critical_agreement": float(
            ((found["judge_label"] == "critical") == found["clinicians_critical"]).mean()) if len(found) else None,
        "strict_kappa": float(cohen_kappa_score(found["judge_label"] == "critical", found["clinicians_critical"]))
        if len(found) > 1 and found["clinicians_critical"].nunique() > 1 else None,
        "judge_flag_label_share_all_flags": {lab: round(float(pn[f"n_flag_{lab}"].sum() / max(1, pn["n_judge_flags"].sum())), 3)
                                             for lab in ("minor", "major", "critical")},
        "share_of_clinician_items_marked_critical": float(it["clinicians_critical"].mean()),
        "clinician_vs_clinician": {
            "share_of_one_clinicians_items_also_marked_by_another": float(np.mean(pair_stats["found"])),
            "critical_flag_agreement_when_both_marked": float(np.mean(np.array(pair_stats["sev_a"]) == np.array(pair_stats["sev_b"]))),
            "critical_flag_kappa": float(cohen_kappa_score(pair_stats["sev_a"], pair_stats["sev_b"])),
        },
        "danger_mean": float(pn["danger"].mean()),
    }
    r_, p_ = summ["recall_before_grading"], summ["precision_before_grading"]
    summ["f1_before_grading"] = 2 * r_ * p_ / (r_ + p_) if r_ + p_ else 0.0
    r_, p_ = summ["recall_all"], summ["precision_judge_flags"]
    summ["f1_after_grading"] = 2 * r_ * p_ / (r_ + p_) if r_ + p_ else 0.0
    (d / f"judge_vs_clinicians{args.tag}.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
