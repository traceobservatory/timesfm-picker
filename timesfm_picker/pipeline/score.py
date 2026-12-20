"""The steps on the predictions of the whole run: scores, the article's analyses, the dataset-overlap check and the
speed measurement."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import timesfm_picker
from timesfm_picker.analysis import bootstrap, overlap, speed, strata, thresholds
from timesfm_picker.baselines.seislm import FAMILY
from timesfm_picker.data.datasets import load_dataset, record_metadata
from timesfm_picker.evaluation import benchmark, picks
from timesfm_picker.pipeline.spec import (
    BASELINES,
    CONTROL_FAMILY,
    RunSpec,
    expected_models,
    model_files,
    model_name,
    shard_numbers,
    subset_names,
)
from timesfm_picker.pipeline.steps import load_projection

logger = logging.getLogger(__name__)


def load_predictions(run_dir: Path, ev: str):
    """All prediction shards of one evaluation dataset -> (record table with integer 'tid', picks, benchmark
    windows, shard numbers found)."""
    trs, pks, wins, found, n0 = [], [], [], [], 0
    for f in sorted((run_dir / "predictions" / ev).glob("*.traces.parquet")):
        stem = f.name[: -len(".traces.parquet")]
        tr = pd.read_parquet(f)
        pk = pd.read_parquet(f.with_name(stem + ".picks.parquet"))
        tr["tid"] = np.arange(n0, n0 + len(tr), dtype=np.int64)
        pk["tid"] = pk.pop("trace_name").astype(str).map(dict(zip(tr["trace_name"].astype(str), tr["tid"])))
        pk["tid"] = pk["tid"].astype(np.int64)
        try:
            wins.append(pd.read_csv(f.with_name(stem + ".windows.csv")))
        except pd.errors.EmptyDataError:  # no benchmark windows in this shard
            wins.append(pd.DataFrame({"model": []}))
        trs.append(tr)
        pks.append(pk)
        found.append(int(stem.split("_")[1]))
        n0 += len(tr)
    return pd.concat(trs, ignore_index=True), pd.concat(pks, ignore_index=True), pd.concat(wins), sorted(found)


def _coverage(run_dir: Path, ev: str, tr, win, found, models) -> dict:
    """Check that the scores cover what they should: every evaluation shard predicted, unique record names, every
    published target found in the dataset and predicted, and every model with one benchmark prediction per target."""
    data = run_dir / "data" / ev
    info = json.loads((data / "PREPARED.json").read_text())
    tg = pd.concat(
        [pd.read_csv(data / "targets" / f"task{t}.csv").assign(task=t) for t in ("1", "23")],
        ignore_index=True,
    )
    names = set(tr["trace_name"].astype(str))
    n_rows = int(tg["trace_name"].astype(str).isin(names).sum())
    # the random-weights control and the fine-tuned SeisLM have picks only, no benchmark windows
    models = [m for m in models if not m.startswith(CONTROL_FAMILY["random"] + "_")]
    if model_files(run_dir, "seislmft"):
        models = [m for m in models if not m.startswith(tuple(f + "_" for f in FAMILY.values()))]
    per_model = win.groupby("model").size().reindex(models).fillna(0).astype(int)
    c = {
        "eval_shards": len(shard_numbers(run_dir, ev, "eval")),
        "eval_shards_predicted": len(found),
        "records": len(tr),
        "duplicate_records": int(tr["trace_name"].duplicated().sum()),
        "targets_not_in_dataset": int(info.get("targets_not_found", 0)),
        "target_records_not_predicted": int((~tg["trace_name"].astype(str).isin(names)).sum()),
        "target_rows": len(tg),
        "target_rows_predicted": n_rows,
        "models_with_wrong_window_count": {m: int(v) for m, v in per_model.items() if v != n_rows},
    }
    c["problems"] = (
        [k for k in ("duplicate_records", "targets_not_in_dataset", "target_records_not_predicted") if c[k]]
        + (["eval_shards_predicted"] if c["eval_shards_predicted"] != c["eval_shards"] else [])
        + (["models_with_wrong_window_count"] if c["models_with_wrong_window_count"] else [])
    )
    return c


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest(spec: RunSpec, run_dir: Path, records: dict) -> dict:
    """What the scores were computed from: the run spec, the evaluated records per dataset and split, the training
    subsets (names written next to the manifest) and every model file with its sha256."""
    m = {
        "timesfm_picker": timesfm_picker.__version__,
        "spec": json.loads(spec.to_json()),
        "records": {},
        "training": {},
        "models": {},
    }
    out = run_dir / "scores" / "manifest"
    out.mkdir(parents=True, exist_ok=True)
    for ev, tr in records.items():
        for split, g in tr.groupby("split"):
            names = sorted(g["trace_name"].astype(str))
            (out / f"{ev}_{split}.txt").write_text("\n".join(names) + "\n")
            m["records"][f"{ev}_{split}"] = {
                "n": len(names),
                "sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
            }
    for ds in spec.datasets:
        names = (run_dir / "data" / ds / "train_trace_names.txt").read_text().split()
        for n in [None] + list(spec.data_sizes):
            sub = subset_names(names, n) if n else names
            (out / f"{ds}_train{f'_n{n}' if n else ''}.txt").write_text("\n".join(sub) + "\n")
            m["training"][f"{ds}{f'_n{n}' if n else ''}"] = {
                "n": len(sub),
                "sha256": hashlib.sha256("\n".join(sub).encode()).hexdigest(),
            }
    for f in sorted((run_dir / "model").iterdir()):
        if f.suffix in (".pt", ".npz"):
            m["models"][f"model/{f.name}"] = _sha256(f)
    return m


def step_score(spec: RunSpec, run_dir: Path):
    """Coverage checks (the step fails on missing shards, records, targets or model predictions unless
    RunSpec.allow_missing_targets), pick-based scores (thresholds chosen on the development split), benchmark scores,
    the decision thresholds of every head written into its file, a manifest and a markdown report."""
    models = expected_models(spec, run_dir)
    out = run_dir / "scores"
    out.mkdir(parents=True, exist_ok=True)
    full, bench_rows, coverage, records = [], [], {}, {}
    for ev in spec.datasets:
        tr, pk, win, found = load_predictions(run_dir, ev)
        coverage[ev] = _coverage(run_dir, ev, tr, win, found, models)
        records[ev] = tr[["trace_name", "split"]]
        full.append(picks.score_eval(ev, tr, pk, models))
        # the benchmark tasks need both splits (thresholds from dev, scores on test)
        for model, g in win.groupby("model"):
            fam, w = picks.trained_on(model)
            frames = {
                (s, t): g[(g["trace_split"] == s) & (g["task"].astype(str) == t)]
                for s in ("dev", "test")
                for t in ("1", "23")
            }
            bench_rows.append({"model": fam, "trained_on": w, "evaluated_on": ev} | benchmark.score(frames))
        logger.info("scored %s coverage problems: %s", ev, coverage[ev]["problems"] or "none")
    (out / "coverage.json").write_text(json.dumps(coverage, indent=1))
    bad = {ev: c["problems"] for ev, c in coverage.items() if c["problems"]}
    if bad and not spec.allow_missing_targets:
        raise RuntimeError(
            f"incomplete evaluation (scores/coverage.json): {bad}; set RunSpec.allow_missing_targets to score anyway"
        )
    full = pd.concat(full, ignore_index=True)
    summ = picks.summarize(full)
    bench = pd.DataFrame(bench_rows)
    for name, df in (("picks_full.csv", full), ("picks_summary.csv", summ), ("benchmark.csv", bench)):
        df.to_csv(out / name, index=False)
    # thresholds of each head: chosen on the development split of its own training dataset, 0.5 s tolerance
    if len(summ):
        sel = summ[
            (summ["rule"] == "dev_best") & (summ["tol"] == "0.5s") & (summ["trained_on"] == summ["evaluated_on"])
        ]
    else:
        dev_in = full[(full["split"] == "dev") & (full["tol"] == "0.5s") & (full["trained_on"] == full["evaluated_on"])]
        sel = (
            dev_in.loc[dev_in.groupby(["model", "trained_on", "evaluated_on", "phase"])["f1"].idxmax()]
            if len(dev_in)
            else dev_in
        )
    for f in model_files(run_dir, "head"):
        fam, ds = picks.trained_on(model_name(f.stem[len("head_") :]))
        thr = {r.phase: float(r.thr) for r in sel[(sel["model"] == fam) & (sel["trained_on"] == ds)].itertuples()}
        if thr:
            ck = torch.load(f, map_location="cpu", weights_only=False)
            ck["meta"]["thresholds"] = thr
            torch.save(ck, f)
    (out / "manifest.json").write_text(json.dumps(_manifest(spec, run_dir, records), indent=1))
    (out / "report.md").write_text(
        (picks.report(summ) if len(summ) else "# No test records scored\n")
        + ("\n\n## SeisBench benchmark (steered windows)\n\n" + picks.markdown(bench.round(3)) if len(bench) else ""),
    )
    logger.info("score: done")


def step_analyze(spec: RunSpec, run_dir: Path):
    """The analyses of the article on the scored predictions (timesfm_picker.analysis): threshold transfer, paired
    bootstrap, recall and error by SNR / magnitude / distance / channel, and errors on the arrivals found by both
    pickers."""
    out = run_dir / "scores"
    full = pd.read_csv(out / "picks_full.csv")
    summ = pd.read_csv(out / "picks_summary.csv")
    tt = thresholds.source_thresholds(full)
    base = [b for b in BASELINES if b in set(summ["model"])]  # a spec may leave some baselines out
    data, res = {}, []
    for ev in spec.datasets:
        tr, pk, _, _ = load_predictions(run_dir, ev)
        data[ev] = (tr, pk)
        r = strata.residuals(tr, pk, ev, summ, {"TimesFMPicker", *base})
        r["trace_name"] = tr.set_index("tid")["trace_name"].astype(str).reindex(r["tid"]).to_numpy()
        res.append(r)
    bs = pd.concat(
        [bootstrap.bootstrap(data, summ, "TimesFMPicker", b, spec.datasets) for b in base], ignore_index=True
    )
    r = pd.concat(res, ignore_index=True)
    meta = []
    for ev in spec.datasets:
        f = run_dir / "data" / ev / "eval_metadata.csv"
        meta.append(pd.read_csv(f) if f.exists() else record_metadata(ev, load_dataset(ev).metadata))
    st = strata.by_strata(r, pd.concat(meta, ignore_index=True).drop_duplicates("trace_name"))
    pa = pd.concat([strata.paired(r, "TimesFMPicker", b) for b in base], ignore_index=True)
    for name, df in (("threshold_transfer.csv", tt), ("bootstrap.csv", bs), ("strata.csv", st), ("paired.csv", pa)):
        df.to_csv(out / name, index=False)
    r.to_parquet(out / "residuals.parquet", index=False)
    (out / "analysis.md").write_text(
        "\n\n".join(
            [
                thresholds.report(tt),
                "## Paired bootstrap, F1 difference (95% interval)\n\n" + picks.markdown(bs.round(4)),
                "## Arrivals found by both pickers\n\n" + picks.markdown(pa.round(1)),
            ]
        ),
    )
    logger.info("analyze: done")


def step_overlap(spec: RunSpec, run_dir: Path):
    """The F1 differences resampled by event and station, and scored on test records without
    station or event overlap with the training data (timesfm_picker.analysis.overlap). Needs both STEAD and
    INSTANCE in the run."""
    cols = ["trace_name", "split", "source_id", "station_network_code", "station_code"]
    out = run_dir / "scores"
    summ = pd.read_csv(out / "picks_summary.csv")
    base = [b for b in BASELINES if b in set(summ["model"])]
    meta = {ev: overlap.station_table(load_dataset(ev).metadata[cols]) for ev in spec.datasets}
    keep = {
        f"{m}_{w}"
        for m in ("TimesFMPicker", "RawWaveformHead", *base, "EQTransformerPretrained", "PhaseNetPretrained")
        for w in spec.datasets
    }
    data = {}
    for ev in spec.datasets:
        tr, pk, _, _ = load_predictions(run_dir, ev)
        data[ev] = (tr, pk[pk["model"].astype(str).isin(keep)])
    cb = overlap.clustered_bootstrap(data, meta, summ, "TimesFMPicker", base, spec.datasets)
    names = (run_dir / "data" / "stead" / "train_trace_names.txt").read_text().split()
    sc, bs, counts, join = overlap.overlap_subsets(data, meta, names)
    for name, df in (
        ("bootstrap_clustered.csv", cb),
        ("subsets_scores.csv", sc),
        ("subsets_bootstrap.csv", bs),
        ("subsets_counts.csv", counts),
    ):
        df.to_csv(out / name, index=False)
    (out / "subsets_join.json").write_text(json.dumps(join, indent=1))
    logger.info("overlap: done")


def step_speed(spec: RunSpec, run_dir: Path):
    """Model size and inference speed on this GPU (timesfm_picker.analysis.speed)."""
    res = speed.run(load_projection(run_dir, spec.datasets[0]), spec.picker_config)
    out = run_dir / "scores"
    out.mkdir(parents=True, exist_ok=True)
    (out / "speed.json").write_text(json.dumps(res, indent=1))
    logger.info("speed: %s", res["timing"])
