"""Paired bootstrap interval of the F1 difference between two pickers.

Test records are resampled with replacement, the same resample for both models; the interval is the 2.5-97.5
percentile range of the F1 difference at 0.5 s tolerance. Thresholds stay at their development-split values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from timesfm_picker.evaluation import picks

NB, TOL = 1000, 50


def per_record(tr: pd.DataFrame, pk: pd.DataFrame, phase: str, thr: float, tol: int = TOL) -> pd.DataFrame:
    """Per test record (index tid): analyst onsets, picks above the threshold, correct picks."""
    t, p, pairs = picks.candidates(tr, pk, phase, thr, tol)
    m = picks.match(pairs, thr, tol)
    test = tr.loc[tr["split"] == "test", "tid"]
    out = pd.DataFrame({"tid": test.to_numpy()})
    out["n_true"] = out["tid"].map(t.groupby("tid").size()).fillna(0)
    out["n_pred"] = out["tid"].map(p.groupby("tid").size()).fillna(0)
    out["tp"] = out["tid"].map(m.groupby("tid").size()).fillna(0)
    return out.set_index("tid")


def _f1(x):
    return 2 * x[2] / (x[0] + x[1]) if x[0] + x[1] else 0.0


def paired_ci(a: pd.DataFrame, b: pd.DataFrame, rng, nb: int = NB) -> dict:
    """a, b: per_record tables of two models on the same records -> F1 of each, difference and 95% interval."""
    b = b.reindex(a.index)
    counts_a, counts_b = a[["n_true", "n_pred", "tp"]].to_numpy(), b[["n_true", "n_pred", "tp"]].to_numpy()
    n, diffs = len(counts_a), []
    for _ in range(nb):
        k = rng.integers(0, n, n)
        diffs.append(_f1(counts_a[k].sum(0)) - _f1(counts_b[k].sum(0)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    fa, fb = _f1(counts_a.sum(0)), _f1(counts_b.sum(0))
    return {"f1_a": fa, "f1_b": fb, "diff": fa - fb, "ci_low": lo, "ci_high": hi, "n_records": n}


def bootstrap(data: dict, summary: pd.DataFrame, a: str, b: str, datasets, seed: int = 0, nb: int = NB) -> pd.DataFrame:
    """data[ev] = (tr, pk) of evaluation dataset ev (pk 'model' = '<family>_<trained on>'); summary = scores of
    picks.summarize (dev-chosen thresholds). Families a and b compared for every training dataset and phase, in the
    order evaluation dataset, training dataset, phase, with one generator (the order of the article's intervals)."""
    s = summary[(summary["rule"] == "dev_best") & (summary["tol"] == "0.5s")]
    thr = {(r.model, r.trained_on, r.evaluated_on, r.phase): r.thr for r in s.itertuples()}
    rng, rows = np.random.default_rng(seed), []
    for ev in datasets:
        tr, pk = data[ev]
        model = pk["model"].astype(str)
        for w in datasets:
            for ph in ("P", "S"):
                ka, kb = (a, w, ev, ph), (b, w, ev, ph)
                if ka not in thr or kb not in thr:
                    continue
                ra = per_record(tr, pk[model == f"{a}_{w}"], ph, thr[ka])
                rb = per_record(tr, pk[model == f"{b}_{w}"], ph, thr[kb])
                rows.append(
                    {"model_a": a, "model_b": b, "trained_on": w, "evaluated_on": ev, "phase": ph}
                    | paired_ci(ra, rb, rng, nb)
                )
    return pd.DataFrame(rows)
