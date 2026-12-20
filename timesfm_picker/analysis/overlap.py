"""F1 differences under dependence between test records and overlap with the training data.

clustered_bootstrap resamples records, events (source_id) or stations (network.station) instead of single records.
overlap_subsets scores the test records without station or event overlap with the training data, with thresholds
chosen on the same subset of the development split:

  STEAD -> INSTANCE   INSTANCE records at stations not in STEAD (and, for contrast, at stations also in STEAD)
  STEAD -> STEAD      records whose event is not in the STEAD training split
  INSTANCE -> STEAD   STEAD records at stations not in INSTANCE
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from timesfm_picker.analysis import bootstrap
from timesfm_picker.evaluation import picks


def station_table(md: pd.DataFrame) -> pd.DataFrame:
    """SeisBench metadata -> one row per trace name (index) with split, source_id and station (network.station)."""
    md = md.copy()
    md["station"] = md["station_network_code"].astype(str) + "." + md["station_code"].astype(str)
    md = md.drop_duplicates("trace_name")
    return md.set_index(md["trace_name"].astype(str))


def clusters(tr: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    """tid -> event and station cluster ('rec:<name>' for records without an identifier)."""
    name = tr["trace_name"].astype(str)
    ev = name.map(st["source_id"].astype(str).where(st["source_id"].notna()))
    sta = name.map(st["station"])
    return pd.DataFrame(
        {
            "event": ev.where(ev.notna(), "rec:" + name).to_numpy(),
            "station": sta.where(sta.notna(), "rec:" + name).to_numpy(),
        },
        index=tr["tid"].to_numpy(),
    )


def _paired(ra, rb, groups, by):
    if by == "record":
        counts_a, counts_b = ra, rb
    else:
        g = groups.loc[ra.index, by].to_numpy()
        counts_a, counts_b = ra.groupby(g).sum(), rb.groupby(g).sum()
    return {"resample": by, "n_units": len(counts_a)} | bootstrap.paired_ci(
        counts_a, counts_b, np.random.default_rng(0)
    )


def clustered_bootstrap(data: dict, meta: dict, summary: pd.DataFrame, a: str, baselines, datasets) -> pd.DataFrame:
    """data[ev] = (tr, pk); meta[ev] = station_table of ev. F1 difference a - each baseline, by record, event and
    station, for every training dataset and phase."""
    s = summary[(summary["rule"] == "dev_best") & (summary["tol"] == "0.5s")]
    thr = {(r.model, r.trained_on, r.evaluated_on, r.phase): r.thr for r in s.itertuples()}
    rows = []
    for ev in datasets:
        tr, pk = data[ev]
        cl = clusters(tr, meta[ev])
        model = pk["model"].astype(str)
        for w in datasets:
            for ph in ("P", "S"):
                ra = bootstrap.per_record(tr, pk[model == f"{a}_{w}"], ph, thr[(a, w, ev, ph)])
                for b in baselines:
                    rb = bootstrap.per_record(tr, pk[model == f"{b}_{w}"], ph, thr[(b, w, ev, ph)]).reindex(ra.index)
                    for by in ("record", "event", "station"):
                        rows.append(
                            {"baseline": b, "trained_on": w, "evaluated_on": ev, "phase": ph} | _paired(ra, rb, cl, by)
                        )
    return pd.DataFrame(rows)


def _subset(label, ev, w, tr, pk, keep, models, st, a, b):
    """Scores of `models` on the records `keep` (dev and test), thresholds re-chosen on the subset's dev records, and
    the paired bootstrap of a - b by record and station at both tolerances."""
    t = tr[keep].copy()
    p = pk[pk["tid"].isin(set(t["tid"]))]
    s = picks.summarize(picks.score_eval(ev, t, p, [f"{m}_{w}" for m in models]))
    s = s[s["rule"] == "dev_best"].assign(subset=label)
    test = t[t["split"] == "test"]
    first = s[s["model"] == models[0]]
    count = {
        "subset": label,
        "test_records": len(test),
        "test_event_records": int((test["trace_type"] != "noise").sum()),
        "test_noise_records": int((test["trace_type"] == "noise").sum()),
        "P_arrivals": int(first.loc[first["phase"] == "P", "n_true"].iloc[0]),
        "S_arrivals": int(first.loc[first["phase"] == "S", "n_true"].iloc[0]),
    }
    cl = clusters(t, st)
    thr = {(r.model, r.phase, r.tol): r.thr for r in s.itertuples()}
    model = p["model"].astype(str)
    boot = []
    for tol_name, tol in picks.TOLS.items():
        for ph in ("P", "S"):
            ra = bootstrap.per_record(t, p[model == f"{a}_{w}"], ph, thr[(a, ph, tol_name)], tol)
            rb = bootstrap.per_record(t, p[model == f"{b}_{w}"], ph, thr[(b, ph, tol_name)], tol).reindex(ra.index)
            for by in ("record", "station"):
                boot.append({"subset": label, "tol": tol_name, "phase": ph} | _paired(ra, rb, cl, by))
    return s, count, boot


def overlap_subsets(data: dict, meta: dict, train_names: list[str]) -> tuple:
    """data[ev] = (tr, pk) for 'stead' and 'instance'; meta[ev] = station_table; train_names: the STEAD training
    subset. Returns (scores, bootstrap of TimesFM-Picker minus PhaseNet, counts, name join of the training subset)."""
    a, b = "TimesFMPicker", "PhaseNet"
    models_instance = (a, b, "RawWaveformHead", "EQTransformerPretrained", "PhaseNetPretrained")
    sta = {ev: set(meta[ev]["station"]) for ev in meta}
    ms = meta["stead"]
    train_ev = set(ms.loc[(ms["split"] == "train") & ms["source_id"].notna(), "source_id"].astype(str))
    hit = pd.Index(train_names).isin(ms.index)
    sub = ms.loc[pd.Index(train_names)[hit]]
    join = {
        "names": len(train_names),
        "unique_names": len(set(train_names)),
        "matched_by_trace_name": int(hit.sum()),
        "matched_split_train": int((sub["split"] == "train").sum()),
    }
    join["reliable"] = bool(join["matched_by_trace_name"] == join["unique_names"] == join["matched_split_train"])
    train50_ev = set(sub.loc[sub["source_id"].notna(), "source_id"].astype(str))
    out = []
    tr, pk = data["instance"]
    st = tr["trace_name"].astype(str).map(meta["instance"]["station"])
    noise = (tr["trace_type"] == "noise").to_numpy()
    shared = st.isin(sta["stead"]).to_numpy()
    for label, keep, models in (
        ("STEAD->INSTANCE, all records (check)", np.ones(len(tr), bool), models_instance[:2]),
        ("STEAD->INSTANCE, stations not in STEAD", noise | (~shared & st.notna().to_numpy()), models_instance),
        ("STEAD->INSTANCE, stations also in STEAD", noise | shared, models_instance),
    ):
        out.append(_subset(label, "instance", "stead", tr, pk, keep, list(models), meta["instance"], a, b))
    tr, pk = data["stead"]
    mm = ms.reindex(tr["trace_name"].astype(str))
    src = pd.Series(mm["source_id"].astype(str).where(mm["source_id"].notna()).to_numpy())
    noise = (tr["trace_type"] == "noise").to_numpy()
    out.append(
        _subset(
            "STEAD->STEAD, events not in the training split",
            "stead",
            "stead",
            tr,
            pk,
            noise | ~src.isin(train_ev).to_numpy(),
            [a, b],
            ms,
            a,
            b,
        )
    )
    if join["reliable"]:
        out.append(
            _subset(
                "STEAD->STEAD, events not in the 50,000-record training subset",
                "stead",
                "stead",
                tr,
                pk,
                noise | ~src.isin(train50_ev).to_numpy(),
                [a, b],
                ms,
                a,
                b,
            )
        )
    out.append(
        _subset(
            "INSTANCE->STEAD, stations not in INSTANCE",
            "stead",
            "instance",
            tr,
            pk,
            ~pd.Series(mm["station"].to_numpy()).isin(sta["instance"]).to_numpy(),
            [a, b],
            ms,
            a,
            b,
        )
    )
    return (
        pd.concat([o[0] for o in out], ignore_index=True),
        pd.DataFrame([r for o in out for r in o[2]]),
        pd.DataFrame([o[1] for o in out]),
        join,
    )
