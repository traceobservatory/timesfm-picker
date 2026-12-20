"""Pick-based evaluation.

Picks are the peaks of a model's P and S probability traces above a threshold. They are matched one to one to the
analyst onsets of the same phase within a tolerance (`match`): a matched onset is a true positive, an unmatched onset
a false negative, an unmatched pick a false positive. Picks and onsets within EDGE samples of a record end are
ignored. The threshold of each model, combination, phase and tolerance is the F1-best one on the development split
(`summarize`).

  traces  one row per record: tid, split (dev | test), trace_type, n_real, p0, p1, ... s0, s1, ... (onsets, samples)
  picks   one row per peak: tid, model ('<family>_<training dataset>'), phase, sample, prob
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)
TOLS = {"0.1s": 10, "0.5s": 50}
FIXED = (0.3, 0.5)
MERGE = 50
SR = 100.0
# samples (1 s) at each end of a record where picks and analyst onsets are ignored for every model; PhaseNet run
# without SeisBench's blinding makes artificial picks where its input begins
EDGE = 100


def trained_on(model: str) -> tuple[str, str]:
    """Model name -> (family, training dataset): 'TimesFMPicker_n5000_stead' -> ('TimesFMPicker_n5000', 'stead')."""
    fam, w = model.rsplit("_", 1)
    return fam, w


def true_onsets(tr: pd.DataFrame, phase: str) -> pd.DataFrame:
    """One row per analyst onset of `phase` (trace id, sample), same-phase onsets within MERGE samples merged."""
    c = [k for k in tr.columns if k.startswith(phase.lower()) and k[1:].isdigit()]
    v = tr[c].to_numpy(float)
    tid = np.repeat(tr["tid"].to_numpy(), v.shape[1])
    smp = v.ravel()
    n_real = np.repeat(tr["n_real"].to_numpy(), v.shape[1])
    ok = np.isfinite(smp) & (smp >= EDGE) & (smp < n_real - EDGE)
    t = pd.DataFrame({"tid": tid[ok], "t": smp[ok]}).sort_values(["tid", "t"])
    # merge onsets closer than MERGE to the last kept onset of the same trace (a chain of close onsets is not
    # collapsed beyond MERGE)
    tids, ts = t["tid"].to_numpy(), t["t"].to_numpy()
    keep = np.zeros(len(t), bool)
    last_tid, last_t = None, -np.inf
    for k in range(len(t)):
        if tids[k] != last_tid or ts[k] - last_t >= MERGE:
            keep[k], last_tid, last_t = True, tids[k], ts[k]
    return t[keep].reset_index(drop=True)


def match(pairs: pd.DataFrame, thr: float, tol: int) -> pd.DataFrame:
    """Optimal one-to-one matching of picks to analyst onsets within tol, per record: the most matched pairs, then the
    smallest total |pick - onset|. Returns the matched rows of `pairs`."""
    x = pairs[(pairs["prob"] >= thr) & (pairs["ad"] <= tol)]
    if x.empty:
        return x
    n_t = x["ti"].map(x["ti"].value_counts())
    n_p = x["pi"].map(x["pi"].value_counts())
    single = (n_t == 1) & (n_p == 1)
    hard = x["tid"].isin(x.loc[~single, "tid"].unique())
    keep = [x[~hard]]
    y = x[hard].sort_values(["tid", "t", "sample"], kind="stable")
    for _, g in y.groupby("tid", sort=False):
        ti = np.unique(g["ti"].to_numpy())
        tval = g.groupby("ti")["t"].first().reindex(ti).to_numpy()
        pi = np.unique(g["pi"].to_numpy())
        pval = g.groupby("pi")["sample"].first().reindex(pi).to_numpy()
        ti = ti[np.argsort(tval, kind="stable")]  # ranks in time order (ties: the earlier onset / pick)
        pi = pi[np.argsort(pval, kind="stable")]
        r = {v: k for k, v in enumerate(ti)}
        c = {v: k for k, v in enumerate(pi)}
        ad = g["ad"].to_numpy(float)
        big = ad.sum() + 1.0
        cost = np.full((len(ti), len(pi)), big)
        rows = np.array([r[v] for v in g["ti"].to_numpy()])
        cols = np.array([c[v] for v in g["pi"].to_numpy()])
        cost[rows, cols] = ad + 1e-9 * (rows + cols)
        a, b = linear_sum_assignment(cost)
        ok = cost[a, b] < big
        chosen = set(zip(ti[a[ok]], pi[b[ok]]))
        keep.append(g[[(u, v) in chosen for u, v in zip(g["ti"].to_numpy(), g["pi"].to_numpy())]])
    return pd.concat(keep)


def candidates(tr: pd.DataFrame, pk: pd.DataFrame, phase: str, thr: float = 0.0, tol: int | None = None):
    """Analyst onsets t (with index ti), picks p of `phase` at or above thr (with index pi; edge mask and zero padding
    applied) and the candidate pairs within tol (default: the largest tolerance), as the scorer builds them."""
    t = true_onsets(tr, phase)
    t["ti"] = np.arange(len(t))
    p = pk[(pk["phase"] == phase) & (pk["prob"] >= thr)][["tid", "sample", "prob"]]
    nr = tr.set_index("tid")["n_real"].reindex(p["tid"]).to_numpy()
    p = p[(p["sample"].to_numpy() >= EDGE) & (p["sample"].to_numpy() < nr - EDGE)].reset_index(drop=True)
    p["pi"] = np.arange(len(p))
    pairs = t.merge(p, on="tid")
    pairs["ad"] = (pairs["sample"] - pairs["t"]).abs()
    return t, p, pairs[pairs["ad"] <= (max(TOLS.values()) if tol is None else tol)]


def matched_onsets(tr: pd.DataFrame, pk: pd.DataFrame, phase: str, thr: float, tol: int) -> pd.DataFrame:
    """One row per analyst onset of `phase` with d = matched pick - onset in samples (NaN: no pick matched), by `match`
    at threshold thr and tolerance tol."""
    t, _, pairs = candidates(tr, pk, phase, thr, tol)
    m = match(pairs, thr, tol)
    d = pd.Series((m["sample"] - m["t"]).to_numpy(float), index=m["ti"].to_numpy())
    return t.assign(d=t["ti"].map(d))


def score_model(tr: pd.DataFrame, pk: pd.DataFrame, phase: str) -> list[dict]:
    """All thresholds, tolerances and splits (dev, test) for one model, evaluation dataset and phase."""
    splits = ("dev", "test")
    t, p, pairs = candidates(tr, pk, phase)
    split = tr.set_index("tid")["split"]
    noise = tr.set_index("tid")["trace_type"] == "noise"
    t_split, p_split = split.reindex(t["tid"]).to_numpy(), split.reindex(p["tid"]).to_numpy()
    p_noise = noise.reindex(p["tid"]).fillna(False).to_numpy(bool)
    pr_split = split.reindex(pairs["tid"]).to_numpy()
    hours = {
        s: (tr.loc[(tr["split"] == s) & (tr["trace_type"] == "noise"), "n_real"] - 2 * EDGE).clip(lower=0).sum()
        / SR
        / 3600
        for s in splits
    }
    # highest pick probability on each noise record (records without picks: 0), for the record-level false-alarm rate
    p_max = p[p_noise].groupby("tid")["prob"].max()
    noise_max = {
        s: p_max.reindex(tr.loc[(tr["split"] == s) & (tr["trace_type"] == "noise"), "tid"]).fillna(0).to_numpy()
        for s in splits
    }
    rows = []
    for s in splits:
        n_true = int((t_split == s).sum())
        ps, pp, pn = pairs[pr_split == s], p["prob"].to_numpy()[p_split == s], p_noise[p_split == s]
        for tol_name, tol in TOLS.items():
            for thr in sorted(set(THRESHOLDS) | set(FIXED)):
                m = match(ps, thr, tol)
                tp, n_pred = len(m), int((pp >= thr).sum())
                fp, fn = n_pred - tp, n_true - tp
                prec = tp / n_pred if n_pred else np.nan
                rec = tp / n_true if n_true else np.nan
                res = (m["sample"] - m["t"]).to_numpy() / SR
                rows.append(
                    {
                        "split": s,
                        "phase": phase,
                        "tol": tol_name,
                        "thr": thr,
                        "n_true": n_true,
                        "n_pred": n_pred,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "precision": prec,
                        "recall": rec,
                        "f1": 2 * prec * rec / (prec + rec) if tp else 0.0,
                        "fp_noise": int((pn & (pp >= thr)).sum()),
                        "noise_hours": hours[s],
                        "fp_noise_rec": int((noise_max[s] >= thr).sum()),
                        "n_noise_rec": len(noise_max[s]),
                        "res_mean_s": res.mean() if tp else np.nan,
                        "res_std_s": res.std() if tp else np.nan,
                        "res_mae_s": np.abs(res).mean() if tp else np.nan,
                    }
                )
    return rows


def score_eval(ev: str, tr: pd.DataFrame, pk: pd.DataFrame, models=None) -> pd.DataFrame:
    """tr: trace table with integer id 'tid'; pk: picks with 'tid', 'model', 'phase', 'sample', 'prob'. models: the
    models to score (default: those with picks); a model without any pick is scored too (recall 0), not dropped."""
    out = []
    models = sorted(set(models) if models is not None else set(pk["model"].astype(str)))
    pk = pk.assign(model=pk["model"].astype(str))
    groups = dict(tuple(pk.groupby("model")))
    for model in models:
        g = groups.get(model, pk.iloc[:0])
        fam, w = trained_on(str(model))
        for phase in ("P", "S"):
            out += [r | {"model": fam, "trained_on": w, "evaluated_on": ev} for r in score_model(tr, g, phase)]
    return pd.DataFrame(out)


def summarize(full: pd.DataFrame) -> pd.DataFrame:
    """Test-split scores at the dev-chosen (F1-best) threshold and at the fixed thresholds."""
    key = ["model", "trained_on", "evaluated_on", "phase", "tol"]
    dev = full[full["split"] == "dev"]
    best = dev.loc[dev.groupby(key)["f1"].idxmax(), key + ["thr"]].assign(rule="dev_best")
    fixed = pd.concat([full[key].drop_duplicates().assign(thr=t, rule=f"fixed_{t}") for t in FIXED])
    test = full[full["split"] == "test"]
    s = pd.concat([best, fixed]).merge(test, on=key + ["thr"])
    s["fp_noise_per_h"] = s["fp_noise"] / s["noise_hours"].replace(0, np.nan)
    s["fp_noise_rate"] = s["fp_noise_rec"] / s["n_noise_rec"].replace(0, np.nan)  # share of noise records with a pick
    s["domain"] = np.where(s["trained_on"] == s["evaluated_on"], "in", "cross")
    return s


def report(s: pd.DataFrame) -> str:
    """Markdown: means over the combinations within (domain 'in') and across datasets ('cross'), dev-chosen
    thresholds; then every combination."""
    cols = ["precision", "recall", "f1", "res_mae_s", "fp_noise_rate"]
    x = s[s["rule"] == "dev_best"]
    agg = x.groupby(["tol", "phase", "domain", "model"])[cols + ["thr"]].mean().round(3)
    out = [
        "# Pick-based evaluation",
        "",
        "Test split; threshold chosen on dev (F1-best) per model, eval set, phase and tolerance. Means over the "
        "train/test combinations of each domain.",
        "",
        markdown(agg.reset_index()),
        "",
        "## Fixed thresholds",
        "",
    ]
    for t in FIXED:
        y = s[s["rule"] == f"fixed_{t}"].groupby(["tol", "phase", "domain", "model"])[cols].mean().round(3)
        out += [f"### threshold {t}", "", markdown(y.reset_index()), ""]
    out += [
        "## Every combination (dev-chosen threshold)",
        "",
        markdown(
            x[["tol", "phase", "model", "trained_on", "evaluated_on", "thr"] + cols]
            .round(3)
            .sort_values(["tol", "phase", "evaluated_on", "trained_on", "model"])
        ),
    ]
    return "\n".join(out)


def markdown(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)
