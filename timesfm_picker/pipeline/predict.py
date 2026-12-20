"""The predict step: every model on one evaluation shard, as picks on the complete records and as benchmark
predictions on windows around each published target."""

from __future__ import annotations

import dataclasses
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from timesfm_picker.baselines.phasenet import annotate_proba, load_phasenet, load_pretrained, steered_proba
from timesfm_picker.baselines.seislm import FinetuneConfig, annotate, load
from timesfm_picker.config import PickerConfig, default_batch
from timesfm_picker.evaluation.benchmark import STEER_LEN, centered_start, steered_windows, window_scores
from timesfm_picker.model.features import Projection, extract, hidden_states
from timesfm_picker.model.peaks import find_picks
from timesfm_picker.model.picker import load_head
from timesfm_picker.model.preprocess import average_shifted, prepare, shifted_span
from timesfm_picker.pipeline.spec import PRETRAINED, RunSpec, model_files, model_name, pca_path

logger = logging.getLogger(__name__)


def load_seislm_models(spec: RunSpec, run_dir: Path) -> dict:
    """{model name: fine-tuned SeisLM in evaluation mode} of every model/seislmft_*.pt of the run."""
    device = FinetuneConfig.from_dict(spec.seislm_finetune_config).device
    return {
        model_name(f.stem[len("seislmft_") :], "seislmft"): load(f, device) for f in model_files(run_dir, "seislmft")
    }


def load_heads(run_dir: Path, device="cuda") -> dict:
    """{model name: (head, config, projection file)} of every trained head of the run; a head reads the projection
    of its own training dataset and pass; the raw-waveform control needs none."""
    out = {}
    for f in model_files(run_dir, "head"):
        h, c, _ = load_head(f, device)
        stem = f.stem[len("head_") :]
        ds = stem.partition("-")[0]
        out[model_name(stem)] = (h, c, None if c.raw else pca_path(run_dir, ds, c.timesfm_weights))
    return out


def load_projections(heads: dict, device="cuda") -> dict:
    files = {f for _, _, f in heads.values() if f}
    return {f: Projection.load(f, device) for f in files}


def load_deep_models(spec: RunSpec, run_dir: Path) -> dict:
    out = {}
    for f in model_files(run_dir, "phasenet"):
        out[model_name(f.stem[len("phasenet_") :], "phasenet")] = load_phasenet(f)
    if spec.pretrained:
        for ds in spec.datasets:
            for kind in PRETRAINED:
                out[f"{kind}Pretrained_{ds}"] = load_pretrained(kind, ds)
    return out


def head_curves(records: np.ndarray, heads: dict, projs: dict, cfg: PickerConfig, shift_eval: int = 0) -> dict:
    """(B, 3, L) raw records -> {model: (B, L, 3) P, S, detection = 1 - noise}. One TimesFM pass per kind of weights
    serves every head; the first L % 32 samples are zero. With shift_eval > 0 the result is the average with the
    prediction on the records shifted by shift_eval samples."""
    if not heads:
        return {}
    n_samples = records.shape[-1]
    any_raw = any(c.raw for _, c, _ in heads.values())
    weights = sorted({c.timesfm_weights for _, c, _ in heads.values() if not c.raw})
    layers = {"f": cfg.layers("f"), "r": cfg.layers("r")}

    def predict(part: np.ndarray):
        """-> ({model: (B, L', 3)}, samples dropped at the start) of records already cut to this pass"""
        prep = [prepare(w) for w in part]
        x = np.stack([p[0] for p in prep])
        amp = torch.from_numpy(np.stack([p[1] for p in prep])).cuda()
        states = {w: hidden_states(x, layers, weights=w) for w in weights}
        raw = extract(x, None, dataclasses.replace(cfg, input="raw")) if any_raw else None
        out = {}
        with torch.inference_mode():
            for name, (h, c, key) in heads.items():
                f = raw if c.raw else projs[key](states[c.timesfm_weights], c.feature_sets)
                p = torch.softmax(h(f, amp).float(), -1).cpu().numpy()
                out[name] = np.concatenate([p[..., :2], 1 - p[..., 2:]], -1)
        return out, prep[0][2]

    pred, r = predict(records)
    curves = {}
    for name, p in pred.items():
        curves[name] = np.zeros((len(records), n_samples, 3), np.float32)
        curves[name][:, r:] = p
    if shift_eval > 0:
        s1, e1 = shifted_span(r, n_samples, shift_eval)
        for name, p in predict(records[:, :, s1:e1])[0].items():
            average_shifted(curves[name], p, r, s1)
    return curves


def _steered(
    records: np.ndarray,
    names,
    by: dict,
    heads: dict,
    projs: dict,
    cfg: PickerConfig,
    dl: dict,
    whole: dict | None = None,
    shift_eval: int = 0,
) -> list[dict]:
    """Benchmark predictions of every model for the targets of these records, each on windows of its own length around
    each target. The control with random TimesFM weights is not scored on the benchmark."""

    heads = {k: v for k, v in heads.items() if v[1].timesfm_weights != "random"}
    n_samples = records.shape[-1]
    rows, uniq, users = [], {}, []  # uniq: (record, start) -> index; users[index] = its target rows
    for k, n in enumerate(names):
        for r in by.get(n, []):
            rows.append(r)
            u = uniq.setdefault(
                (k, centered_start(int(r["start_sample"]), int(r["end_sample"]), n_samples, STEER_LEN)), len(uniq)
            )
            if u == len(users):
                users.append([])
            users[u].append(r)
    if not rows:
        return []
    out = []
    if heads:
        keys = list(uniq)
        for a in range(0, len(keys), 32):
            part = keys[a : a + 32]
            if n_samples == STEER_LEN and whole is not None:
                cur = {name: whole[name][[k for k, _ in part]] for name in heads}
            else:
                x = np.zeros((len(part), records.shape[1], STEER_LEN), np.float32)
                for b, (k, st) in enumerate(part):
                    seg = records[k, :, st : st + STEER_LEN]
                    x[b, :, : seg.shape[-1]] = seg
                cur = head_curves(x, heads, projs, cfg, shift_eval=shift_eval)
            for name, c in cur.items():
                for b, (_, st) in enumerate(part):
                    out += [window_scores(c[b], r, st) | {"model": name} for r in users[a + b]]
    for name, m in dl.items():
        win_len, xs, st = m.in_samples, [], []
        for w, n in zip(records, names):
            if by.get(n):
                x, s = steered_windows(w, by[n], win_len)
                xs.append(x)
                st += s
        c = steered_proba(m, np.concatenate(xs))
        out += [window_scores(c[b], rows[b], st[b]) | {"model": name} for b in range(len(c))]
    return out


def step_predict(spec: RunSpec, run_dir: Path, ds: str, i: int):
    """Every model on evaluation shard i: picks on the complete records (all peaks >= peak_floor, so that any
    threshold can be applied when scoring), benchmark predictions on steered windows around every published target,
    and a record table."""
    cfg = spec.picker_config
    data = run_dir / "data" / ds
    z = np.load(data / "eval" / f"eval_{i:03d}.npz")
    waves, names = np.asarray(z["waves"]), np.asarray(z["trace_name"]).astype(str)
    p_onsets, s_onsets = np.asarray(z["p"]), np.asarray(z["s"])
    z.close()
    tg = pd.concat(
        [pd.read_csv(data / "targets" / f"task{t}.csv").assign(task=t) for t in ("1", "23")],
        ignore_index=True,
    )
    if spec.eval_records:  # small test runs: the first records only
        waves, names, p_onsets, s_onsets = (a[: spec.eval_records] for a in (waves, names, p_onsets, s_onsets))
    rows = tg[tg["trace_name"].isin(set(names))]
    by = {tn: g.to_dict("records") for tn, g in rows.groupby("trace_name")}
    n_samples = waves.shape[-1]
    bs = default_batch(n_samples)
    heads = load_heads(run_dir)
    dl = load_deep_models(spec, run_dir)
    projs = load_projections(heads)
    ftm = load_seislm_models(spec, run_dir)
    pk_tn, pk_mod, pk_ph, pk_smp, pk_pr = [], [], [], [], []
    windows, t0 = [], time.time()
    for a in range(0, len(names), bs):
        wb, nb = waves[a : a + bs], names[a : a + bs]
        curves = head_curves(wb, heads, projs, cfg, cfg.shift_eval)
        curves |= {name: annotate_proba(m, wb) for name, m in dl.items()}
        if ftm:  # fine-tuned SeisLM: complete records only, no benchmark windows
            curves |= {name: annotate(m, wb, seed=(i, a)) for name, m in ftm.items()}
        for name, c in curves.items():
            for b in range(len(wb)):
                tn = nb[b]
                for k, ph in ((0, "P"), (1, "S")):
                    smp, h, _ = find_picks(c[b, :, k], cfg.peak_floor, cfg.peak_distance)
                    n_pk = len(smp)
                    if n_pk:
                        pk_tn.extend([tn] * n_pk)
                        pk_mod.extend([name] * n_pk)
                        pk_ph.extend([ph] * n_pk)
                        pk_smp.append(smp.astype("int32"))
                        pk_pr.append(h)
        windows += _steered(wb, nb, by, heads, projs, cfg, dl, curves, cfg.shift_eval)
    pk = pd.DataFrame(
        {
            "trace_name": pk_tn,
            "model": pk_mod,
            "phase": pk_ph,
            "sample": np.concatenate(pk_smp) if pk_smp else np.zeros(0, "int32"),
            "prob": np.concatenate(pk_pr) if pk_pr else np.zeros(0, "float32"),
        }
    )
    windows = pd.DataFrame(windows)
    pk = pk.astype({"model": "category", "phase": "category", "trace_name": "category"})
    first = rows.groupby("trace_name").first()
    nz = np.abs(waves).max(1) > 0
    tr = pd.DataFrame({"trace_name": names, "n_real": np.where(nz.any(1), n_samples - np.argmax(nz[:, ::-1], 1), 0)})
    tr["split"] = first["trace_split"].reindex(names).to_numpy()
    tt = first["trace_type"].reindex(names) if "trace_type" in first else pd.Series(index=names, dtype=object)
    tr["trace_type"] = tt.fillna("earthquake").to_numpy()
    for k in range(p_onsets.shape[1]):
        tr[f"p{k}"], tr[f"s{k}"] = p_onsets[:, k], s_onsets[:, k]
    out = run_dir / "predictions" / ds
    out.mkdir(parents=True, exist_ok=True)
    pk.to_parquet(out / f"eval_{i:03d}.picks.parquet", index=False)
    tr.to_parquet(out / f"eval_{i:03d}.traces.parquet", index=False)
    windows.to_csv(out / f"eval_{i:03d}.windows.csv", index=False)
    logger.info(
        "predicted %s %s: %s records, %s peaks, %s benchmark windows, %.0f s",
        ds,
        i,
        len(names),
        len(pk),
        len(windows),
        time.time() - t0,
    )
