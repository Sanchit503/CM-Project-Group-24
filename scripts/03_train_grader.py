"""Train the severity grader.

  python scripts/03_train_grader.py                                   # main model (sources from config) -> models/grader
  python scripts/03_train_grader.py --sources primock medval medec --run real_only     # ablation, model not kept
  python scripts/03_train_grader.py --sources planted --run planted_only
  python scripts/03_train_grader.py --lofo --skip-main                # leave-one-family-out on planted families

Every run reports ALL test sets: planted ACI test, MEDEC test, PriMock57 test
(clinician labels), MedVAL test (physician labels).
Metrics: outputs/grader/<run>/metrics.json ; table: outputs/grader/summary.md
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import medscribe  # noqa: E402,F401
from medscribe.config import load_config, p  # noqa: E402
from medscribe.train.train_grader import TEST_SETS, train  # noqa: E402

LOFO_FAMILIES = ["polarity", "numeric", "entity", "attribution", "temporal", "insertion", "omission"]


def row(name: str, m: dict) -> str:
    cells = []
    for ts in TEST_SETS:
        t = m.get(ts) or {}
        if not t:
            cells.append("-")
            continue
        c = f"{t['accuracy']:.3f}"
        c += f" / {t['critical_recall']:.2f}" if "critical_recall" in t else " / -"
        c += f" / {t['real_error_called_none']:.2f}" if "real_error_called_none" in t else " / -"
        c += f" / {t['real_error_graded_critical']:.2f}" if "real_error_graded_critical" in t else " / -"
        cells.append(c)
    return f"| {name} | {m.get('n_train', '-')} | " + " | ".join(cells) + " |"


HEADER = ["| run | n train | " + " | ".join(TEST_SETS) + " |", "|---|---|" + "---|" * len(TEST_SETS),
          "", "Cells: accuracy / critical recall / share of real errors graded 'none' / share of real errors "
          "graded 'critical' (over-calling check). Accuracy on partial labels ('minor or major') counts a "
          "prediction inside the allowed set as correct. '-' = no item of that kind in the test set (PriMock has "
          "no exact-critical items since its '!' became 'major or critical').", ""]


def append_summary(lines: list[str]):
    out = p("outputs/grader/summary.md")
    old = out.read_text(encoding="utf-8").splitlines() if out.exists() else ["# Grader results", ""]
    out.write_text("\n".join(old + lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", help="override training.sources")
    ap.add_argument("--run", help="run name (non-main runs do not keep the model)")
    ap.add_argument("--exclude-family")
    ap.add_argument("--lofo", action="store_true")
    ap.add_argument("--skip-main", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lofo-epochs", type=int, default=2)
    ap.add_argument("--primock-mapping", choices=["overlap", "binary", "disjoint", "as_given"],
                    help="override training.primock_train_mapping (training labels only)")
    ap.add_argument("--keep-model", action="store_true", help="keep a non-main run's model in models/grader_<run>")
    ap.add_argument("--single", action="store_true",
                    help="train only this grader. Default for a main run: ALSO train the human-marked-only grader, "
                         "so there are always two (team rule, docs/DECISIONS.md D12)")
    args = ap.parse_args()
    cfg = load_config()
    if args.sources:
        cfg["training"]["sources"] = args.sources
    if args.primock_mapping:
        cfg["training"]["primock_train_mapping"] = args.primock_mapping
    lines = []
    if not args.skip_main:
        m = train(cfg, exclude_family=args.exclude_family, run_name=args.run, epochs=args.epochs,
                  keep_model=True if args.keep_model else None)
        lines += ["", f"## {m['run']} (sources: {', '.join(m['sources'])}; PriMock training mapping: "
                      f"{m['primock_train_mapping']})", ""] + HEADER + [row(m["run"], m)]
        if m["run"] == "main" and not args.single and not args.sources:
            # the pair: this main run IS the all-sources judge (saved at judge.grader_dir); the human-marked judge
            # is trained with the same settings on human-marked sources only -> models/grader_human_marked
            hcfg = json.loads(json.dumps(cfg))
            hcfg["training"]["sources"] = list(cfg["training"].get("human_marked_sources", ["primock", "medval", "medec"]))
            h = train(hcfg, run_name="human_marked", epochs=args.epochs, keep_model=True)
            lines += ["", f"## human_marked (sources: {', '.join(h['sources'])}; PriMock training mapping: "
                          f"{h['primock_train_mapping']})", ""] + HEADER + [row("human_marked", h)]
    if args.lofo:
        lines += ["", "## Leave-one-family-out (planted family never seen in training)", "",
                  f"{args.lofo_epochs} epochs per run; the main model may train longer, so this is a strict test.", "",
                  "| held-out family | n test | acc on that family | critical recall | main-model acc on same items |",
                  "|---|---|---|---|---|"]
        main_m = json.loads(p("outputs/grader/main/metrics.json").read_text())
        for fam in LOFO_FAMILIES:
            m = train(cfg, exclude_family=fam, epochs=args.lofo_epochs)
            h = m["held_out_family_test"]
            main_acc = main_m["aci_test"]["accuracy_by_family"].get(fam, {}).get("acc", float("nan"))
            lines.append(f"| {fam} | {h['n']} | {h['accuracy']:.3f} | {h.get('critical_recall', float('nan')):.3f} | "
                         f"{main_acc:.3f} |")
    append_summary(lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
