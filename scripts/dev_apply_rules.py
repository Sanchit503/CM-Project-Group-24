"""Apply the decision rules of docs/DECISIONS.md to saved DEV results, by code (no hand-picking).

  python scripts/dev_apply_rules.py mapping   # D1b: PriMock reading for training (reads outputs/logs/F_dev_evals.log)
  python scripts/dev_apply_rules.py judge     # D11: judge statement variant (reads outputs/judge_eval/*_dev_V*.json)
  python scripts/dev_apply_rules.py sources   # D10: grader training sources (reads outputs/grader/<run>/metrics.json)
  python scripts/dev_apply_rules.py detect --grader all_sources   # D14: detection mode, per judge
  python scripts/dev_apply_rules.py omit --grader all_sources     # D15: omission examples + modes, per judge
  python scripts/dev_apply_rules.py aci --grader all_sources      # D17: correct doctor sentences, per judge
Each prints the table and the winner and writes outputs/decisions/<rule>.json.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import p  # noqa: E402


def save(name: str, obj: dict):
    d = p("outputs/decisions")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(obj, indent=1), encoding="utf-8")
    print(json.dumps(obj, indent=1))


def rule_mapping():
    """D1b. Out if >85% of PriMock-dev real errors get one severity; else highest mean dev accuracy (4 sets)."""
    graders = {"grader_v2": "as_given", "grader_v3_overlap": "overlap",
               "grader_map_binary": "binary", "grader_map_disjoint": "disjoint"}
    res, cur = {}, None
    for line in p("outputs/logs/F_dev_evals.log").read_text(encoding="utf-8").splitlines():
        m = re.match(r"## (\S+) on (\S+)", line)
        if m:
            cur = (m.group(1), Path(m.group(2)).stem)
            continue
        if cur and line.startswith("{"):
            res.setdefault(cur[0], {})[cur[1]] = json.loads(line)
            cur = None
    table = {}
    for g, reading in graders.items():
        r = res.get(g, {})
        need = ["primock_dev", "medval_dev", "dev", "medec_dev"]
        if not all(k in r for k in need):
            table[reading] = {"error": f"missing dev results: {[k for k in need if k not in r]}"}
            continue
        share = r["primock_dev"].get("real_error_predicted_share") or {}
        top = max(share.values()) if share else 1.0
        table[reading] = {"grader": g, "mean_dev_accuracy": round(float(np.mean([r[k]["accuracy"] for k in need])), 4),
                          "dev_accuracy": {k: round(r[k]["accuracy"], 4) for k in need},
                          "primock_dev_real_error_share": share, "largest_share": top, "collapsed": top > 0.85,
                          "primock_dev_separation": r["primock_dev"].get("clinician_critical_minus_noncritical_mean_level")}
    ok = {k: v for k, v in table.items() if "error" not in v and not v["collapsed"]}
    winner = max(ok, key=lambda k: ok[k]["mean_dev_accuracy"]) if ok else "overlap"
    save("D1b_primock_mapping", {"rule": "docs/DECISIONS.md D1b", "table": table, "winner": winner,
                                 "all_collapsed": not ok})


def rule_judge(round_: int = 1):
    """D11 (round 1: V0-V4; round 2 adds V5-V6, chosen after round 1, see DECISIONS.md). Main: PriMock-dev F1 before grading. Guards vs V0 on planted dev: detection -0.02, findings/correct note +10%.
    Winner must beat V0 by >= 0.02."""
    d = p("outputs/judge_eval")
    table = {}
    for v in ["V0", "V1", "V2", "V3", "V4"] + (["V5", "V6"] if round_ >= 2 else []):
        a, b = d / f"judge_vs_clinicians_dev_{v}.json", d / f"end_to_end_dev_{v}.json"
        if not (a.exists() and b.exists()):
            table[v] = {"error": "missing"}
            continue
        ja, jb = json.loads(a.read_text(encoding="utf-8")), json.loads(b.read_text(encoding="utf-8"))
        table[v] = {"f1_before_grading": round(ja["f1_before_grading"], 4),
                    "recall_before_grading": round(ja["recall_before_grading"], 4),
                    "precision_before_grading": round(ja["precision_before_grading"], 4),
                    "planted_detection": round(jb["detection_rate_semantic_omissions"], 4),
                    "planted_detection_string_match": round(jb["detection_rate"], 4),
                    "findings_per_correct_note": round(jb["findings_per_clean_note_before_grading"], 3),
                    "overrides": ja.get("overrides")}
    name = "D11_judge_variant" + ("" if round_ == 1 else f"_round{round_}")
    base = table.get("V0", {})
    if "error" in base or not base:
        save(name, {"rule": "docs/DECISIONS.md D11", "table": table, "winner": None,
                                   "note": "V0 missing"})
        return
    for v, t in table.items():
        if "error" in t:
            continue
        t["passes_guards"] = (t["planted_detection"] >= base["planted_detection"] - 0.02
                              and t["findings_per_correct_note"] <= base["findings_per_correct_note"] * 1.10)
    ok = {v: t for v, t in table.items() if "error" not in t and t["passes_guards"] and v != "V0"}
    best = max(ok, key=lambda v: ok[v]["f1_before_grading"]) if ok else None
    winner = best if best and ok[best]["f1_before_grading"] >= base["f1_before_grading"] + 0.02 else "V0"
    save(name, {"rule": "docs/DECISIONS.md D11", "round": round_, "table": table, "winner": winner,
                               "winner_overrides": table[winner].get("overrides")})


DETECT_VARIANTS = {   # D14: detection modes, each run with BOTH judges (graders)
    "V0": [],
    "V0m70": ["judge.min_error_prob=0.7"],
    "S1": ["judge.grade_all_sentences=true"],
    "S1m70": ["judge.grade_all_sentences=true", "judge.min_error_prob=0.7"],
    "S1m85": ["judge.grade_all_sentences=true", "judge.min_error_prob=0.85"],
    "S3": ["judge.grade_all_sentences=true", "judge.grade_all_skip_entailed=0.9"],
}


def rule_detect(grader: str):
    """D14, per judge. Main: PriMock-dev F1 AFTER grading. Guards vs the same judge's V0 on planted dev:
    detected-and-graded-above-none -0.02; false alarms per correct note (graded above none) +10%.
    Winner must beat V0 by >= 0.02."""
    d = p("outputs/judge_eval")
    table = {}
    for v, ov in DETECT_VARIANTS.items():
        a, b = d / f"judge_vs_clinicians_dev_{grader}_{v}.json", d / f"end_to_end_dev_{grader}_{v}.json"
        if not (a.exists() and b.exists()):
            table[v] = {"error": "missing"}
            continue
        ja, jb = json.loads(a.read_text(encoding="utf-8")), json.loads(b.read_text(encoding="utf-8"))
        table[v] = {"f1_after_grading": round(ja["f1_after_grading"], 4), "recall": round(ja["recall_all"], 4),
                    "precision": round(ja["precision_judge_flags"], 4),
                    "flags_per_note": round(ja["judge_flags_per_note"], 2),
                    "planted_found_and_graded": round(jb["detected_and_graded_above_none"], 4),
                    "planted_critical_found_graded_critical": round(jb["critical_detected_and_graded_critical"], 4),
                    "false_alarms_per_correct_note": round(jb["false_alarms_per_clean_note_mean"], 3),
                    "correct_note_danger": round(jb["clean_note_danger_mean"], 2), "overrides": ov}
    base = table.get("V0", {})
    name = f"D14_detection_{grader}"
    if not base or "error" in base:
        save(name, {"rule": "docs/DECISIONS.md D14", "grader": grader, "table": table, "winner": None})
        return
    for v, t in table.items():
        if "error" not in t:
            t["passes_guards"] = (t["planted_found_and_graded"] >= base["planted_found_and_graded"] - 0.02
                                  and t["false_alarms_per_correct_note"] <= base["false_alarms_per_correct_note"] * 1.10)
    ok = {v: t for v, t in table.items() if "error" not in t and t["passes_guards"] and v != "V0"}
    best = max(ok, key=lambda v: ok[v]["f1_after_grading"]) if ok else None
    winner = best if best and ok[best]["f1_after_grading"] >= base["f1_after_grading"] + 0.02 else "V0"
    save(name, {"rule": "docs/DECISIONS.md D14", "grader": grader, "table": table, "winner": winner,
                "winner_overrides": table[winner]["overrides"]})


OMIT_VARIANTS = {   # D15: (grader suffix, overrides added to the judge's D14 winner settings)
    "B": ("", []),                       # baseline: the judge as D14 left it (+ the summary-splitting fix)
    "O0": ("_omit", []),                 # grader retrained with the primock_omit examples, omission checks as before
    "O1": ("_omit", ["judge.omission_grade_all_summary=true"]),
    "O2": ("_omit", ["judge.omission_unit_mode=graded"]),
    "O3": ("_omit", ["judge.omission_grade_all_summary=true", "judge.omission_unit_mode=graded"]),
}


def rule_omit(grader: str):
    """D15, per judge: same measures, guards and +0.02 bar as D14, against baseline B."""
    d = p("outputs/judge_eval")
    table = {}
    for v, (suffix, ov) in OMIT_VARIANTS.items():
        a, b = d / f"judge_vs_clinicians_dev_{grader}_D15_{v}.json", d / f"end_to_end_dev_{grader}_D15_{v}.json"
        if not (a.exists() and b.exists()):
            table[v] = {"error": "missing"}
            continue
        ja, jb = json.loads(a.read_text(encoding="utf-8")), json.loads(b.read_text(encoding="utf-8"))
        table[v] = {"grader_dir": f"models/grader_{grader}{suffix}", "f1_after_grading": round(ja["f1_after_grading"], 4),
                    "recall": round(ja["recall_all"], 4), "recall_missing": ja["recall_by_kind"].get("missing"),
                    "precision": round(ja["precision_judge_flags"], 4), "flags_per_note": round(ja["judge_flags_per_note"], 2),
                    "planted_found_and_graded": round(jb["detected_and_graded_above_none"], 4),
                    "false_alarms_per_correct_note": round(jb["false_alarms_per_clean_note_mean"], 3),
                    "correct_note_danger": round(jb["clean_note_danger_mean"], 2),
                    "overrides": ja.get("overrides")}
    base = table.get("B", {})
    name = f"D15_omissions_{grader}"
    if not base or "error" in base:
        save(name, {"rule": "docs/DECISIONS.md D15", "grader": grader, "table": table, "winner": None})
        return
    for v, t in table.items():
        if "error" not in t:
            t["passes_guards"] = (t["planted_found_and_graded"] >= base["planted_found_and_graded"] - 0.02
                                  and t["false_alarms_per_correct_note"] <= base["false_alarms_per_correct_note"] * 1.10)
    ok = {v: t for v, t in table.items() if "error" not in t and t["passes_guards"] and v != "B"}
    best = max(ok, key=lambda v: ok[v]["f1_after_grading"]) if ok else None
    winner = best if best and ok[best]["f1_after_grading"] >= base["f1_after_grading"] + 0.02 else "B"
    save(name, {"rule": "docs/DECISIONS.md D15", "grader": grader, "table": table, "winner": winner,
                "winner_grader_dir": table[winner]["grader_dir"], "winner_overrides": table[winner]["overrides"]})


ACI_VARIANTS = {    # D17: (use the grader retrained with aci_correct?, overrides added to the judge's own settings)
    "B": (False, []),
    "A0": (True, []),
    "A1": (True, ["judge.grade_all_sentences=true"]),
}
ACI_GRADER = {"all_sources": "models/grader_all_sources_aci", "human_marked": "models/grader_human_marked_aci"}


def judge_settings(grader: str) -> tuple[str, list[str]]:
    """A judge's grader folder and its own overrides, from the `judges:` block of configs/default.yaml."""
    from medscribe.config import load_config

    j = load_config()["judges"][grader]
    return j["grader_dir"], list(j.get("set") or [])


# Each judge's settings when D17 ran (6 Dec), fixed here so re-running the rule later means the same thing
# even after configs/default.yaml moved on to the D17 winner. grade_all_sentences was false then.
D17_BASE = {
    "all_sources": ("models/grader_all_sources_omit",
                    ["judge.omission_grade_all_summary=true", "judge.grade_all_sentences=false"]),
    "human_marked": ("models/grader_human_marked",
                     ["judge.omission_grade_all_summary=false", "judge.grade_all_sentences=false"]),
}


def aci_variant(grader: str, v: str) -> tuple[str, list[str]]:
    new, extra = ACI_VARIANTS[v]
    gd, own = D17_BASE[grader]
    return (ACI_GRADER[grader] if new else gd), own + extra


def rule_aci(grader: str):
    """D17, per judge: same measures, guards and +0.02 bar as D14 / D15, against baseline B."""
    d = p("outputs/judge_eval")
    table = {}
    for v in ACI_VARIANTS:
        gd, ov = aci_variant(grader, v)
        a, b = d / f"judge_vs_clinicians_dev_{grader}_D17_{v}.json", d / f"end_to_end_dev_{grader}_D17_{v}.json"
        if not (a.exists() and b.exists()):
            table[v] = {"error": "missing"}
            continue
        ja, jb = json.loads(a.read_text(encoding="utf-8")), json.loads(b.read_text(encoding="utf-8"))
        table[v] = {"grader_dir": gd, "overrides": ov, "f1_after_grading": round(ja["f1_after_grading"], 4),
                    "recall": round(ja["recall_all"], 4), "precision": round(ja["precision_judge_flags"], 4),
                    "flags_per_note": round(ja["judge_flags_per_note"], 2),
                    "planted_found_and_graded": round(jb["detected_and_graded_above_none"], 4),
                    "planted_critical_found_graded_critical": round(jb["critical_detected_and_graded_critical"], 4),
                    "false_alarms_per_correct_note": round(jb["false_alarms_per_clean_note_mean"], 3),
                    "correct_note_danger": round(jb["clean_note_danger_mean"], 2)}
    base = table.get("B", {})
    name = f"D17_aci_correct_{grader}"
    if not base or "error" in base:
        save(name, {"rule": "docs/DECISIONS.md D17", "grader": grader, "table": table, "winner": None})
        return
    for v, t in table.items():
        if "error" not in t:
            t["passes_guards"] = (t["planted_found_and_graded"] >= base["planted_found_and_graded"] - 0.02
                                  and t["false_alarms_per_correct_note"] <= base["false_alarms_per_correct_note"] * 1.10)
    ok = {v: t for v, t in table.items() if "error" not in t and t["passes_guards"] and v != "B"}
    best = max(ok, key=lambda v: ok[v]["f1_after_grading"]) if ok else None
    winner = best if best and ok[best]["f1_after_grading"] >= base["f1_after_grading"] + 0.02 else "B"
    save(name, {"rule": "docs/DECISIONS.md D17", "grader": grader, "table": table, "winner": winner,
                "winner_grader_dir": table[winner]["grader_dir"], "winner_overrides": table[winner]["overrides"]})


def rule_sources():
    """D10. Mean accuracy over PriMock / MedVAL / MEDEC dev; ties (<0.01) -> fewer sources;
    out if MEDEC-dev critical called minor/none rises by >0.10 vs all sources."""
    runs = {"main": None, "planted_medec": None, "real_only": None, "no_medec": None, "no_planted_no_medec": None}
    table = {}
    for run in runs:
        f = p(f"outputs/grader/{run}/metrics.json")
        if not f.exists():
            table[run] = {"error": "missing"}
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        need = ["primock_dev", "medval_dev", "medec_dev"]
        if not all(m.get(k) for k in need):
            table[run] = {"error": f"missing dev sets {[k for k in need if not m.get(k)]}"}
            continue
        table[run] = {"sources": m["sources"], "n_sources": len(m["sources"]),
                      "primock_train_mapping": m.get("primock_train_mapping"),
                      "mean_real_dev_accuracy": round(float(np.mean([m[k]["accuracy"] for k in need])), 4),
                      "dev_accuracy": {k: round(m[k]["accuracy"], 4) for k in need},
                      "medec_dev_critical_called_minor_or_none": m["medec_dev"].get("critical_called_minor_or_none")}
    base = table.get("main", {})
    ok = {}
    for run, t in table.items():
        if "error" in t:
            continue
        guard = (base and "error" not in base and t["medec_dev_critical_called_minor_or_none"] is not None
                 and base["medec_dev_critical_called_minor_or_none"] is not None
                 and t["medec_dev_critical_called_minor_or_none"] > base["medec_dev_critical_called_minor_or_none"] + 0.10)
        t["out_by_safety_guard"] = bool(guard)
        if not guard:
            ok[run] = t
    winner = None
    if ok:
        top = max(t["mean_real_dev_accuracy"] for t in ok.values())
        near = [r for r, t in ok.items() if t["mean_real_dev_accuracy"] >= top - 0.01]
        winner = min(near, key=lambda r: (ok[r]["n_sources"], -ok[r]["mean_real_dev_accuracy"]))
    save("D10_grader_sources", {"rule": "docs/DECISIONS.md D10", "table": table, "winner": winner})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rule", choices=["mapping", "judge", "sources", "detect", "omit", "aci"])
    ap.add_argument("--round", type=int, default=1, help="judge rule only: 2 = include the round-2 variants")
    ap.add_argument("--grader", default="all_sources", help="detect rule only: all_sources | human_marked")
    ap.add_argument("--print-variants", action="store_true", help="detect: print 'name overrides...' lines for shell")
    a = ap.parse_args()
    if a.rule == "detect" and a.print_variants:
        for v, ov in DETECT_VARIANTS.items():
            print(v, " ".join(ov))
    elif a.rule == "omit" and a.print_variants:      # "name grader_suffix overrides..." ('-' = no suffix)
        for v, (suffix, ov) in OMIT_VARIANTS.items():
            print(v, suffix or "-", " ".join(ov))
    elif a.rule == "omit":
        rule_omit(a.grader)
    elif a.rule == "aci" and a.print_variants:       # "name grader_dir overrides..."
        for v in ACI_VARIANTS:
            gd, ov = aci_variant(a.grader, v)
            print(v, gd, " ".join(ov))
    elif a.rule == "aci":
        rule_aci(a.grader)
    elif a.rule == "detect":
        rule_detect(a.grader)
    elif a.rule == "judge":
        rule_judge(a.round)
    else:
        {"mapping": rule_mapping, "sources": rule_sources}[a.rule]()
