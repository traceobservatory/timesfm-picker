"""Recall and pick error by SNR, magnitude, epicentral distance and channel type, and the errors on the arrivals
found by two pickers.

Each analyst onset of the test split gets the pick the scorer matched to it (0.5 s tolerance, development-chosen
threshold), so recall here equals the scorer's recall. SNR, magnitude and distance come from the SeisBench metadata.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from timesfm_picker.evaluation import picks

BINS = {
    "snr_db": [-np.inf, 0, 10, 20, 30, 40, np.inf],
    "magnitude": [-np.inf, 1, 2, 3, 4, np.inf],
    "distance_km": [0, 25, 50, 100, 200, np.inf],
}


def residuals(tr: pd.DataFrame, pk: pd.DataFrame, ev: str, summary: pd.DataFrame, models) -> pd.DataFrame:
    """One row per (model family, training dataset, phase, test onset): tid, t, d (matched pick - onset in samples;
    NaN = no pick matched). models: model families to include."""
    s = summary[(summary["rule"] == "dev_best") & (summary["tol"] == "0.5s")]
    thr = {(r.model, r.trained_on, r.evaluated_on, r.phase): r.thr for r in s.itertuples()}
    tt = tr[tr["split"] == "test"]
    test = set(tt["tid"])
    out = []
    for model, g in pk.groupby(pk["model"].astype(str)):
        f, w = picks.trained_on(model)
        if f not in models:
            continue
        for ph in ("P", "S"):
            if (f, w, ev, ph) not in thr:
                continue
            x = picks.matched_onsets(tt, g[g["tid"].isin(test)], ph, thr[(f, w, ev, ph)], picks.TOLS["0.5s"])
            out.append(x.drop(columns="ti").assign(model=f, trained_on=w, evaluated_on=ev, phase=ph))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def by_strata(r: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """r: residuals with a trace_name column; meta: data.record_metadata rows. Recall and error per bin of SNR,
    magnitude and distance, and per channel type."""
    x = r.merge(meta, on="trace_name", how="left")
    x["ad"] = x["d"].abs() / picks.SR
    g = ["evaluated_on", "trained_on", "phase"]
    rows = []
    for var in list(BINS) + ["channel"]:
        if var not in x:
            continue
        x["bin"] = pd.cut(x[var], BINS[var], right=False) if var in BINS else x[var]
        for k, y in x.groupby(g + ["bin", "model"], observed=True):
            a = y["ad"].dropna()
            rows.append(
                dict(zip(g + ["bin", "model"], k))
                | {
                    "variable": var,
                    "bin": str(k[3]),
                    "n": len(y),
                    "recall": y["ad"].notna().mean(),
                    "mae_ms": 1000 * a.mean(),
                    "median_ms": 1000 * a.median(),
                    "within_0.1s": (a <= 0.1).mean(),
                    "mean_residual_ms": 1000 * y["d"].dropna().mean() / picks.SR,
                }
            )
    return pd.DataFrame(rows)


def paired(r: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Errors of two model families on the onsets that both found ('picked by both')."""
    w = r.pivot_table(index=["evaluated_on", "trained_on", "phase", "tid", "t"], columns="model", values="d")
    w = w[[a, b]].dropna().abs() / picks.SR
    return (
        w.groupby(level=["evaluated_on", "trained_on", "phase"])
        .agg(n=(a, "size"), mae_ms_a=(a, lambda v: 1000 * v.mean()), mae_ms_b=(b, lambda v: 1000 * v.mean()))
        .reset_index()
        .assign(model_a=a, model_b=b)
    )
