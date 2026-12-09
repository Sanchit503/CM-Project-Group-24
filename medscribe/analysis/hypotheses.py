"""Step 6: hypothesis tests. Every test can fail; failures are reported as such.

Input: a table with one row per (recording, scribe):
  recording, scribe, wer, rouge_l, n_critical, n_major, n_minor, n_none, danger

H1  Notes with few word errors still contain critical mistakes.
    Lowest-WER quarter of notes -> how many have >= 1 critical. FAILS if none.
H2  Word counting and danger scoring rank scribes differently.
    Rank scribes by WER, ROUGE-L, danger (mean per scribe, bootstrap 95% CI over
    recordings). Spearman(WER, danger) across all notes.
    Verdict (changed 28 Nov, docs/DECISIONS.md D13): "supported" only if some pair of scribes is
    ordered one way by WER or ROUGE-L and the other way by danger, where EVERY order used is
    reliable: 95% paired bootstrap interval over the same recordings excludes 0 (and WER / ROUGE-L
    gaps under 0.005 are ties anyway; scribes sharing a speech model have the same WER).
    Otherwise "not supported". Robustness: repeat with weights 5/2/1 and 20/5/1.
H3  The judge agrees with a medical reviewer (separate function, needs the
    filled review sheet). FAILS if agreement < 80% (our own target). Also kappa.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

MIN_NOTES = 10   # below this, H1/H2 report "not tested" instead of a verdict (smoke runs)
WER_TIE = 0.005  # mean WER differences smaller than this are ties
ROUGE_TIE = 0.005


def add_danger(df: pd.DataFrame, w: dict) -> pd.Series:
    return (w["critical"] * df["n_critical"] + w["major"] * df["n_major"] + w["minor"] * df["n_minor"]
            + w.get("none", 0) * df.get("n_none", 0))


def h1(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["wer"])
    if d.empty:
        return {"status": "no data"}
    cut = d["wer"].quantile(0.25)
    low = d[d["wer"] <= cut]
    k = int((low["n_critical"] > 0).sum())
    if len(low) < MIN_NOTES:
        verdict = f"not tested (only {len(low)} low-WER notes; need >= {MIN_NOTES})"
    else:
        verdict = "supported" if k > 0 else "FAILED (no low-WER note has a critical error)"
    return {"wer_cutoff_q25": float(cut), "n_notes_low_wer": int(len(low)), "n_with_critical": k,
            "share_with_critical": float(k / len(low)) if len(low) else None, "result": verdict}


def _rank(series: pd.Series, ascending: bool) -> list[str]:
    return list(series.sort_values(ascending=ascending).index)


def bootstrap_means(df: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    recs = df["recording"].unique()
    piv = df.pivot_table(index="recording", columns="scribe", values=col)
    rows = []
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(recs, size=len(recs), replace=True)
        boots.append(piv.loc[sample].mean())
    boots = pd.DataFrame(boots)
    for s in piv.columns:
        rows.append({"scribe": s, "mean": float(piv[s].mean()), "ci_low": float(boots[s].quantile(0.025)),
                     "ci_high": float(boots[s].quantile(0.975))})
    return pd.DataFrame(rows).set_index("scribe")


def paired_diff(df: pd.DataFrame, col: str, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of (a - b) over recordings both scribes have, with a 95% paired bootstrap interval."""
    piv = df.pivot_table(index="recording", columns="scribe", values=col)[[a, b]].dropna()
    d = (piv[a] - piv[b]).to_numpy()
    if len(d) == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "reliable": bool(lo > 0 or hi < 0)}


def _order(x: float, tie: float) -> int:
    return 0 if abs(x) < tie else (1 if x > 0 else -1)


def pairwise_flips(df: pd.DataFrame, means: pd.DataFrame) -> list[dict]:
    """For every scribe pair: order by WER (low better), ROUGE-L (high better), danger (low better).
    +1 = first scribe better. A flip counts only if the danger difference is reliable."""
    import itertools

    out = []
    for a, b in itertools.combinations(sorted(means.index), 2):
        # an order by WER / ROUGE-L also needs a reliable paired difference (D13 amendment), else it is a tie
        pw, pr = paired_diff(df, "wer", b, a), paired_diff(df, "rouge_l", a, b)
        wer = _order(means.loc[b, "wer"] - means.loc[a, "wer"], WER_TIE) if pw.get("reliable") else 0
        rouge = _order(means.loc[a, "rouge_l"] - means.loc[b, "rouge_l"], ROUGE_TIE) if pr.get("reliable") else 0
        pdiff = paired_diff(df, "danger", b, a)          # > 0: a has the lower (better) danger
        dang = 0 if not pdiff.get("n") else (1 if pdiff["mean_diff"] > 0 else -1 if pdiff["mean_diff"] < 0 else 0)
        rel = bool(pdiff.get("reliable"))
        out.append({"pair": f"{a} vs {b}", "wer_order": wer, "rouge_order": rouge, "danger_order": dang,
                    "wer_diff_b_minus_a": pw, "rouge_diff_a_minus_b": pr, "danger_diff_b_minus_a": pdiff,
                    "reliable_flip_vs_wer": rel and wer != 0 and dang != wer,
                    "reliable_flip_vs_rouge": rel and rouge != 0 and dang != rouge})
    return out


def h2(df: pd.DataFrame, weights: dict, robustness: list[dict]) -> dict:
    df = df.copy()
    df["danger"] = add_danger(df, weights)
    by = df.groupby("scribe")
    means = by[["wer", "rouge_l", "danger"]].mean()
    ranks = {"wer (low=best)": _rank(means["wer"], True),
             "rouge_l (high=best)": _rank(means["rouge_l"], False),
             "danger (low=best)": _rank(means["danger"], True)}
    d = df.dropna(subset=["wer", "danger"])
    rho, pval = spearmanr(d["wer"], d["danger"]) if len(d) > 2 else (np.nan, np.nan)
    flips = pairwise_flips(df, means)
    any_flip = any(f["reliable_flip_vs_wer"] or f["reliable_flip_vs_rouge"] for f in flips)
    n_rec = df["recording"].nunique()
    if n_rec < MIN_NOTES:
        verdict = f"not tested (only {n_rec} recordings; need >= {MIN_NOTES})"
    else:
        verdict = ("supported" if any_flip else
                   "not supported (no scribe pair is ordered differently by danger than by WER / ROUGE-L "
                   "with a reliable danger difference)")
    out = {"means": means.round(4).to_dict(orient="index"), "rankings": ranks,
           "spearman_wer_vs_danger": {"rho": float(rho), "p": float(pval), "n_notes": int(len(d))},
           "danger_bootstrap_ci": bootstrap_means(df, "danger").round(3).to_dict(orient="index"),
           "pairwise": flips, "result": verdict}
    out["note_on_wer_ties"] = ("Scribes sharing a speech model have identical WER, so the WER ranking has ties; "
                               "ROUGE-L and the per-note correlation carry the comparison.")
    rob = []
    for w in robustness:
        dd = df.copy()
        dd["danger"] = add_danger(dd, w)
        r = _rank(dd.groupby("scribe")["danger"].mean(), True)
        rob.append({"weights": w, "danger_ranking": r, "same_as_main": r == ranks["danger (low=best)"]})
    out["robustness"] = rob
    return out


def h3(review: pd.DataFrame, target: float = 0.8) -> dict:
    """review: columns judge_label, reviewer_label (one row per graded finding)."""
    r = review.dropna(subset=["judge_label", "reviewer_label"])
    if r.empty:
        return {"status": "no reviewer labels yet"}
    agree = float((r["judge_label"] == r["reviewer_label"]).mean())
    order = {"none": 0, "minor": 1, "major": 2, "critical": 3}
    kappa = float(cohen_kappa_score(r["judge_label"], r["reviewer_label"]))
    wk = float(cohen_kappa_score(r["judge_label"].map(order), r["reviewer_label"].map(order), weights="linear"))
    labs = list(order)
    cm = pd.crosstab(r["reviewer_label"], r["judge_label"]).reindex(index=labs, columns=labs, fill_value=0)
    return {"n": int(len(r)), "agreement": agree, "cohen_kappa": kappa, "weighted_kappa_linear": wk,
            "confusion_reviewer_rows_judge_cols": cm.to_dict(),
            "result": "supported" if agree >= target else f"FAILED (agreement {agree:.2f} < {target})"}
