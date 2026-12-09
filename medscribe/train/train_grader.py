"""Fine-tune PubMedBERT (BiomedBERT) as the severity grader.

Input  : (claim with its kind, retrieved evidence [+ nearby note text])
Output : none / minor / major / critical

Training data comes from SOURCES, each switchable in configs/default.yaml
(training.sources):
  planted   scripted planted errors in ACI-Bench notes (data/processed/planted)
  medec     MEDEC-MS doctor-inserted errors (+ their corrections as "none")
  primock   PriMock57 human evaluation: real model-note errors, clinician-labelled
  medval    MedVAL-Bench: physician risk-graded errors
Human-labelled sources may give a PARTIAL label (e.g. PriMock "non-critical" =
{minor, major}). Training uses the partial-label loss -log(sum of the
probabilities of the allowed classes); with one allowed class this is ordinary
cross-entropy. A prediction on a partial-label item counts as correct if it is
one of the allowed classes.

Usage
  python scripts/03_train_grader.py                         # main model -> models/grader
  python scripts/03_train_grader.py --exclude-family attribution
  python scripts/03_train_grader.py --sources primock medval medec --run real_only
"""
from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from medscribe.config import load_config, p
from medscribe.judge.evidence import format_grader_input

ALL_SOURCES = ("planted", "medec", "primock", "medval", "primock_omit", "aci_correct")   # primock_omit: D15; aci_correct: D17


def label_list(cfg) -> list[str]:
    return (["none"] if cfg["planting"]["include_none_class"] else []) + ["minor", "major", "critical"]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def allowed(r: dict) -> list[str]:
    return list(r.get("label_set") or [r["label"]])


def active_sources(cfg) -> list[str]:
    src = cfg["training"].get("sources")
    if src is None:            # old configs: planted + optional MEDEC
        src = ["planted"] + (["medec"] if cfg["training"].get("medec_in_training", True) else [])
    return [s for s in ALL_SOURCES if s in src]


def load_source(name: str, split: str) -> list[dict]:
    if name == "planted":
        return read_jsonl(p(f"data/processed/planted/{split}.jsonl"))
    if name == "medec":
        return read_jsonl(p(f"data/processed/planted/medec_{split}.jsonl"))
    return read_jsonl(p(f"data/processed/labelled/{name}_{split}.jsonl"))


TEST_SETS = {"aci_test": "planted", "medec_test": "medec", "primock_test": "primock", "medval_test": "medval",
             "primock_omit_test": "primock_omit", "aci_correct_test": "aci_correct"}


def load_splits(cfg, exclude_family: str | None = None):
    labels = set(label_list(cfg))
    keep = lambda rows: [r for r in rows if set(allowed(r)) & labels]  # noqa: E731
    srcs = active_sources(cfg)
    train = keep([r for s in srcs for r in load_source(s, "train")])
    mapping = cfg["training"].get("primock_train_mapping", "overlap")
    if mapping != "overlap":      # training labels only; dev / test keep the "overlap" reading
        from medscribe.planting.labelled_sources import PRIMOCK_MAPPINGS

        m = PRIMOCK_MAPPINGS[mapping]
        for r in train:
            if r.get("primock_severity") in m:
                r["label_set"] = list(m[r["primock_severity"]])
                r["label"] = r["label_set"][0] if len(r["label_set"]) == 1 else None
    devs = {s: keep(load_source(s, "dev")) for s in srcs}
    tests = {name: keep(load_source(src, "test")) for name, src in TEST_SETS.items()}   # always all test sets
    if exclude_family:
        train = [r for r in train if r["family"] != exclude_family]
        devs = {s: [r for r in rows if r["family"] != exclude_family] for s, rows in devs.items()}
    return train, {s: v for s, v in devs.items() if v}, tests


class Collate:
    def __init__(self, tok, labels, max_len):
        self.tok, self.l2i, self.max_len = tok, {l: i for i, l in enumerate(labels)}, max_len

    def __call__(self, rows):
        pairs = [format_grader_input(r["kind"], r["claim"], r["evidence"], r.get("note_context")) for r in rows]
        enc = self.tok([a for a, _ in pairs], [b for _, b in pairs], truncation="longest_first",
                       max_length=self.max_len, padding=True, return_tensors="pt")
        mask = torch.zeros(len(rows), len(self.l2i))
        for i, r in enumerate(rows):
            for lab in allowed(r):
                if lab in self.l2i:
                    mask[i, self.l2i[lab]] = 1.0
        enc["label_mask"] = mask
        return enc


def partial_label_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits.float(), dim=-1)
    return -(torch.logsumexp(logp.masked_fill(mask == 0, -1e4), dim=-1)).mean()


@torch.no_grad()
def predict(model, rows, collate, batch_size=64, device="cuda"):
    model.eval()
    preds, probs = [], []
    for i in range(0, len(rows), batch_size):
        batch = collate(rows[i:i + batch_size])
        batch.pop("label_mask")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**batch).logits.float()
        pr = logits.softmax(-1)
        probs.extend(pr.cpu().tolist())
        preds.extend(pr.argmax(-1).cpu().tolist())
    return preds, probs


def evaluate(rows, preds, labels) -> dict:
    if not rows:
        return {}
    sets = [set(allowed(r)) for r in rows]
    hit = [labels[pr] in s for pr, s in zip(preds, sets)]
    out = {"n": len(rows), "accuracy": float(np.mean(hit)),
           "n_partial_label_items": int(sum(len(s) > 1 for s in sets))}
    exact = [(labels.index(next(iter(s))), pr) for s, pr in zip(sets, preds) if len(s) == 1]
    if exact:
        y, pe = zip(*exact)
        out.update({
            "exact_label_items": len(exact),
            "macro_f1_exact": float(f1_score(y, pe, average="macro", labels=list(range(len(labels))), zero_division=0)),
            "confusion_matrix_exact": {"labels": labels,
                                       "matrix": confusion_matrix(y, pe, labels=list(range(len(labels)))).tolist()},
            "per_class_exact": classification_report(y, pe, labels=list(range(len(labels))), target_names=labels,
                                                     output_dict=True, zero_division=0)})
        out["macro_f1"] = out["macro_f1_exact"]
    crit = labels.index("critical")
    is_crit = [i for i, s in enumerate(sets) if s == {"critical"}]
    if is_crit:
        out["critical_recall"] = float(np.mean([preds[i] == crit for i in is_crit]))
        low = {labels.index(x) for x in ("minor", "none") if x in labels}
        out["critical_called_minor_or_none"] = float(np.mean([preds[i] in low for i in is_crit]))
    non_none = [i for i, s in enumerate(sets) if "none" not in s]
    if non_none and "none" in labels:   # real errors graded "no error" = missed by the grader
        out["real_error_called_none"] = float(np.mean([labels[preds[i]] == "none" for i in non_none]))
    if non_none and "critical" in labels:   # over-calling check: how much of everything real is called critical
        out["real_error_graded_critical"] = float(np.mean([preds[i] == crit for i in non_none]))
    nones = [i for i, s in enumerate(sets) if s == {"none"}]
    if nones:
        out["none_correct"] = float(np.mean([labels[preds[i]] == "none" for i in nones]))
    out["predicted_share"] = {lab: round(float(np.mean([labels[x] == lab for x in preds])), 3) for lab in labels}
    if non_none:   # collapse check: one severity for (almost) every real error carries no severity information
        out["real_error_predicted_share"] = {lab: round(float(np.mean([labels[preds[i]] == lab for i in non_none])), 3)
                                             for lab in labels}
    pm = [i for i, r in enumerate(rows) if r.get("primock_severity") in ("critical", "non-critical")]
    if pm:   # PriMock clinicians' own marks, read on our scale
        c = [i for i in pm if rows[i]["primock_severity"] == "critical"]
        nc = [i for i in pm if rows[i]["primock_severity"] == "non-critical"]
        if c:
            out["clinician_critical_graded_major_or_critical"] = float(np.mean([labels[preds[i]] in ("major", "critical") for i in c]))
        if nc:
            out["clinician_noncritical_graded_critical"] = float(np.mean([preds[i] == crit for i in nc]))
            out["clinician_noncritical_graded_minor"] = float(np.mean([labels[preds[i]] == "minor" for i in nc]))
        if c and nc:   # does the grader separate the clinicians' two groups at all? (0 = not at all)
            hi = lambda ids: np.mean([["none", "minor", "major", "critical"].index(labels[preds[i]]) for i in ids])  # noqa: E731
            out["clinician_critical_minus_noncritical_mean_level"] = float(hi(c) - hi(nc))
    for key in ("operator", "family"):
        grp = defaultdict(list)
        for r, h in zip(rows, hit):
            grp[r.get(key, "?")].append(h)
        out[f"accuracy_by_{key}"] = {k: {"n": len(v), "acc": round(float(np.mean(v)), 3)}
                                     for k, v in sorted(grp.items())}
    return out


def _dev_score(dev_metrics: dict) -> float:
    """Model selection: mean accuracy over the dev sets of all active sources (each source counts equally)."""
    vals = [m["accuracy"] for m in dev_metrics.values() if m]
    return float(np.mean(vals)) if vals else 0.0


def train(cfg=None, exclude_family: str | None = None, out_dir: str | None = None, seed: int | None = None,
          epochs: int | None = None, run_name: str | None = None, keep_model: bool | None = None) -> dict:
    cfg = cfg or load_config()
    seed = cfg["planting"]["seed"] if seed is None else seed
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    labels = label_list(cfg)
    tr = cfg["training"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_rows, devs, tests = load_splits(cfg, exclude_family)
    run = run_name or (f"lofo_{exclude_family}" if exclude_family else "main")
    keep_model = (run == "main") if keep_model is None else keep_model
    out_dir = Path(out_dir or (p(cfg["judge"]["grader_dir"]) if run == "main" else p(f"models/grader_{run}")))
    metrics_dir = p(f"outputs/grader/{run}")
    metrics_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(cfg["judge"]["grader_base"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["judge"]["grader_base"], num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)}).to(device)
    collate = Collate(tok, labels, cfg["judge"]["max_len"])
    dl = DataLoader(train_rows, batch_size=tr["batch_size"], shuffle=True, collate_fn=collate)
    epochs = epochs or tr["epochs"]
    steps = epochs * math.ceil(len(train_rows) / tr["batch_size"])
    no_decay = ("bias", "LayerNorm.weight")
    params = [{"params": [p_ for n, p_ in model.named_parameters() if not any(x in n for x in no_decay)],
               "weight_decay": tr["weight_decay"]},
              {"params": [p_ for n, p_ in model.named_parameters() if any(x in n for x in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=tr["lr"])
    sched = get_linear_schedule_with_warmup(opt, int(tr["warmup_ratio"] * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=tr["fp16"] and device == "cuda")

    srcs = active_sources(cfg)
    print(f"[{run}] sources {srcs}  train {len(train_rows)}  dev {({k: len(v) for k, v in devs.items()})}")
    print(f"[{run}] train labels {dict(Counter('|'.join(allowed(r)) for r in train_rows))}")
    best, history, t0 = -1.0, [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for batch in dl:
            mask = batch.pop("label_mask").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=tr["fp16"] and device == "cuda"):
                logits = model(**batch).logits
            loss = partial_label_loss(logits, mask)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        dev_m = {s: evaluate(rows, predict(model, rows, collate, device=device)[0], labels) for s, rows in devs.items()}
        score = _dev_score(dev_m)
        history.append({"epoch": ep, "train_loss": tot / len(dl), "dev_score": score,
                        "dev_acc": {s: round(m["accuracy"], 4) for s, m in dev_m.items()}})
        print(f"[{run}] epoch {ep}: loss {tot / len(dl):.4f}  dev score {score:.3f}  "
              f"{ {s: round(m['accuracy'], 3) for s, m in dev_m.items()} }  ({time.time() - t0:.0f}s)", flush=True)
        if score > best:
            best = score
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)

    model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    results = {"run": run, "sources": srcs, "exclude_family": exclude_family, "labels": labels,
               "primock_train_mapping": cfg["training"].get("primock_train_mapping", "overlap"),
               "history": history, "n_train": len(train_rows), "seed": seed}
    # every dev set, also of sources this run did not train on (the source-choice rule D10 needs them)
    lab_set = set(labels)
    eval_devs = {s: [r for r in load_source(s, "dev") if set(allowed(r)) & lab_set] for s in ALL_SOURCES}
    evalsets = [(f"{s}_dev", rows) for s, rows in eval_devs.items()] + list(tests.items())
    for name, rows in evalsets:
        if not rows:
            continue
        pr, probs = predict(model, rows, collate, device=device)
        results[name] = evaluate(rows, pr, labels)
        with open(metrics_dir / f"pred_{name}.jsonl", "w", encoding="utf-8") as f:
            for r, y, pb in zip(rows, pr, probs):
                f.write(json.dumps({"id": r["id"], "operator": r.get("operator"), "family": r.get("family"),
                                    "allowed": allowed(r), "pred": labels[y],
                                    "probs": [round(x, 4) for x in pb]}) + "\n")
    if exclude_family:
        held = [r for r in tests["aci_test"] if r["family"] == exclude_family]
        pr, _ = predict(model, held, collate, device=device)
        results["held_out_family_test"] = evaluate(held, pr, labels)
    (metrics_dir / "metrics.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    if not keep_model:      # LOFO / ablation models are only for measurement; free the disk space
        import shutil

        del model
        shutil.rmtree(out_dir, ignore_errors=True)
    return results
