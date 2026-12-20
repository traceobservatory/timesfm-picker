"""The steps that build the models: data preparation, PCA, TimesFM features, the heads and the baselines."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import shutil
from pathlib import Path

import numpy as np
import torch

from timesfm_picker.baselines import seislm as ft
from timesfm_picker.baselines.phasenet import train_phasenet
from timesfm_picker.data.datasets import CROP_SEED, prepare, random_crop
from timesfm_picker.model.features import Projection, fit_pca, hidden_states
from timesfm_picker.model.preprocess import scale, trim
from timesfm_picker.pipeline.spec import RunSpec, n_train_shards, pca_path, shard_numbers, subset_names
from timesfm_picker.training.train import FeatureShard, extract_shard, raw_shard, save_head, train_head

logger = logging.getLogger(__name__)


def step_prepare(spec: RunSpec, run_dir: Path, ds: str):
    info = prepare(ds, run_dir, spec.n_train)
    logger.info("prepared %s %s", ds, info)


def step_pca(spec: RunSpec, run_dir: Path, ds: str, weights: str = "pretrained"):
    """PCA of TimesFM hidden states of one training dataset, on the first pca_records records of training shard
    pca_shard; with pca_from, the given file is copied instead."""
    cfg = dataclasses.replace(spec.picker_config, timesfm_weights=weights)
    fsets = cfg.feature_sets
    k_dim = cfg.pca_dim
    out = pca_path(run_dir, ds, weights)
    out.parent.mkdir(parents=True, exist_ok=True)
    if spec.pca_from and weights == "pretrained":
        src = Path(spec.pca_from).expanduser() / f"pca_{ds}.npz"
        sets = [str(x) for x in np.load(src)["sets"]]
        if not set(fsets).issubset(sets):
            raise ValueError(f"{src} has feature sets {sets}, need {fsets}")
        shutil.copyfile(src, out)
        logger.info("pca: copied %s", src)
        return
    avail = shard_numbers(run_dir, ds, "train")
    i = spec.pca_shard if spec.pca_shard in avail else avail[0]
    z = np.load(run_dir / "data" / ds / "train" / f"train_{i:03d}.npz")
    if np.asarray(z["is_val"])[: spec.pca_records].any():
        raise RuntimeError("PCA records must not be validation records")
    x = np.stack([scale(trim(w)[0]) for w in np.asarray(z["waves"][: spec.pca_records])]).astype(np.float32)
    logger.info("pca: %s %s training shard %s %s records", ds, weights, i, len(x))
    rng = np.random.default_rng(0)
    acc = {s: [] for s in fsets}
    n_batches = math.ceil(len(x) / 16)
    layers = {"f": cfg.layers("f"), "r": cfg.layers("r")}
    for a in range(0, len(x), 16):
        h = hidden_states(x[a : a + 16], layers, weights=cfg.timesfm_weights)
        for s in fsets:
            v = h[s].float().reshape(-1, h[s].shape[-1])
            idx = torch.from_numpy(rng.choice(len(v), min(len(v), spec.pca_vectors // n_batches + 1), replace=False))
            acc[s].append(v[idx.to(v.device)].cpu().numpy())
    mean, comps, evr = fit_pca({s: np.concatenate(acc[s]) for s in fsets}, k_dim)
    Projection(list(fsets), mean, comps, "cpu").save(
        out, explained_variance=evr, records=np.asarray(z["trace_name"][: spec.pca_records]).astype(str)
    )
    logger.info("pca: %s %s explained variance %s", ds, weights, dict(zip(fsets, evr.round(3))))


def load_projection(run_dir: Path, ds: str, weights: str = "pretrained", device="cuda"):
    return Projection.load(pca_path(run_dir, ds, weights), device)


def _fdir(run_dir: Path, ds: str, weights: str = "pretrained", crop: bool = False, sub_shift: int = 0) -> Path:
    return run_dir / (
        f"features/{ds}{'' if weights == 'pretrained' else '-' + weights}{'-crop' if crop else ''}"
        f"{f'-sh{sub_shift}' if sub_shift else ''}"
    )


def apply_sub_shift(waves: np.ndarray, p: np.ndarray, s: np.ndarray, shift: int):
    """Shift each record forward by up to `shift` samples (trim start, zero-pad end) while keeping >= 2 s before the
    first arrival so the first-2 s scaling window stays arrival-free."""
    out_w, out_p, out_s = waves.copy(), p.copy(), s.copy()
    for i in range(len(waves)):
        both = np.concatenate([p[i], s[i]])
        both = both[np.isfinite(both)]
        k = min(shift, max(0, int(both.min()) - 200)) if len(both) else shift
        if k > 0:
            out_w[i, :, :-k] = waves[i, :, k:]
            out_w[i, :, -k:] = 0.0
            out_p[i] = np.where(np.isfinite(p[i]) & (p[i] - k >= 0), p[i] - k, np.nan)
            out_s[i] = np.where(np.isfinite(s[i]) & (s[i] - k >= 0), s[i] - k, np.nan)
    return out_w, out_p, out_s


def _train_shard(run_dir: Path, ds: str, i: int, crop: bool = False):
    """Training shard i as (waves, p, s, is_val); with crop (RunSpec.train_crop), every record starts at a random sample
    (data.datasets.random_crop, one generator per shard with a fixed seed, so features and the raw-waveform
    control see the same records)."""
    z = np.load(run_dir / "data" / ds / "train" / f"train_{i:03d}.npz")
    waves = np.asarray(z["waves"])  # read once: every z["waves"] re-reads the whole array
    p, s = np.asarray(z["p"]), np.asarray(z["s"])
    if crop:
        rng = np.random.default_rng([CROP_SEED, i])
        waves, p, s = (np.stack(x) for x in zip(*[random_crop(w, a, b, rng) for w, a, b in zip(waves, p, s)]))
    return waves, p, s, np.asarray(z["is_val"])


def step_extract(
    spec: RunSpec, run_dir: Path, ds: str, i: int, weights: str = "pretrained", crop: bool = False, sub_shift: int = 0
):
    """TimesFM features of training shard i, projected with the dataset's PCA; sub_shift: of the records shifted by
    that many samples (training records only, the validation records are skipped)."""
    waves, p, s, is_val = _train_shard(run_dir, ds, i, crop)
    fdir = _fdir(run_dir, ds, weights, crop, sub_shift)
    fdir.mkdir(parents=True, exist_ok=True)
    if sub_shift > 0:
        keep = ~is_val
        if not keep.any():
            (fdir / f"train_{i:03d}.empty").write_text("val-only")
            logger.info("extract %s %s sh%s: validation records only, skipped", ds, i, sub_shift)
            return
        waves, p, s, is_val = waves[keep], p[keep], s[keep], is_val[keep]
        waves, p, s = apply_sub_shift(waves, p, s, sub_shift)
    cfg = dataclasses.replace(spec.picker_config, timesfm_weights=weights)
    proj = load_projection(run_dir, ds, weights)
    extract_shard(waves, p, s, is_val, proj, fdir / f"train_{i:03d}", cfg)
    logger.info("extracted %s %s %s records %s", ds, i, len(waves), f"sh{sub_shift}" if sub_shift else "")


def step_train(
    spec: RunSpec,
    run_dir: Path,
    ds: str,
    n: int | None = None,
    control: str | None = None,
    seed: int | None = None,
    crop: bool = False,
):
    """The head on the stored features of all (or the first n) training records, unshifted and at the sub-patch
    offsets of RunSpec.train_shifts. control: 'raw' or 'random'; seed: another training run."""

    cfg = spec.picker_config
    if seed is not None:
        cfg = dataclasses.replace(cfg, seed=seed)
    if control == "random":
        cfg = dataclasses.replace(cfg, timesfm_weights="random")
    name = ds + (f"-n{n}" if n else "") + (f"-s{seed}" if seed is not None else "") + (f"-{control}" if control else "")
    shards = []
    if control == "raw":  # the raw patches are cut from the record shards, no features are stored
        cfg = dataclasses.replace(cfg, input="raw")
        shifted: dict[int, list] = {k: [] for k in spec.train_shifts}
        for i in range(n_train_shards(spec)):
            waves, p, s, is_val = _train_shard(run_dir, ds, i, crop)
            shards.append(raw_shard(waves, p, s, is_val, shift=0))
            keep = ~is_val
            if keep.any():
                for k in spec.train_shifts:
                    sw, sp, ss = apply_sub_shift(waves[keep], p[keep], s[keep], k)
                    shifted[k].append(raw_shard(sw, sp, ss, is_val[keep], shift=k))
        for k in spec.train_shifts:
            shards.extend(shifted[k])
    else:
        for sh in (0, *spec.train_shifts):
            for i in range(n_train_shards(spec)):
                f = _fdir(run_dir, ds, cfg.timesfm_weights, crop, sh) / f"train_{i:03d}"
                if sh and f.with_suffix(".empty").exists():
                    continue
                shards.append(FeatureShard.load(f.with_suffix(".npy"), f.with_name(f.name + "_meta.npz"), shift=sh))
    # checkpoints belong to one run and one configuration: a fresh run never resumes another run's checkpoint
    fp = hashlib.sha256(
        json.dumps(
            {
                "run": str(run_dir.resolve()),
                "name": name,
                "config": cfg.to_dict(),
                "n": n,
                "crop": crop,
                "n_train": spec.n_train,
                "train_shifts": list(spec.train_shifts),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    ck = run_dir / "checkpoints" / f"{name}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    head, rec = train_head(
        shards,
        cfg,
        n_records=n,
        full_records=spec.n_train if n else None,
        checkpoint=ck,
        fingerprint=fp,
    )
    (run_dir / "model").mkdir(parents=True, exist_ok=True)
    save_head(
        head,
        cfg,
        run_dir / "model" / f"head_{name}.pt",
        trained_on=ds,
        n_records=n or spec.n_train,
        val_loss=rec["val_loss"],
    )
    _write_json(run_dir / "results" / f"train-{name}.json", rec)


def step_phasenet(
    spec: RunSpec,
    run_dir: Path,
    ds: str,
    n: int | None = None,
    seed: int | None = None,
    sigma: int = 20,
    batch: int = 1024,
    init: str | None = None,
):
    """PhaseNet on the same training records; on a subset, with the same number of optimizer steps. init: fine-tune
    SeisBench's pretrained weights of that name."""

    names = (run_dir / "data" / ds / "train_trace_names.txt").read_text().split()
    keep, epochs = names, spec.phasenet_epochs
    if n:
        keep = subset_names(names, n)
        epochs = math.ceil(spec.phasenet_epochs * (len(names) // batch) / max(1, len(keep) // batch))
    name = (
        ds
        + (f"-n{n}" if n else "")
        + (f"-s{seed}" if seed is not None else "")
        + (f"-g{sigma}b{batch}" if (sigma, batch) != (20, 1024) else "")
        + ("-ft" if init else "")
    )
    out = run_dir / "model" / f"phasenet_{name}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    best = train_phasenet(
        ds,
        keep,
        out,
        epochs=epochs,
        val_every=max(1, epochs // spec.phasenet_epochs),
        sigma=sigma,
        batch=batch,
        init=init,
        max_missing=spec.phasenet_max_missing.get(ds, 0),
        **({"seed": seed} if seed is not None else {}),
    )
    _write_json(
        run_dir / "results" / f"phasenet-{name}.json",
        {"best_dev_loss": best, "epochs": epochs, "sigma": sigma, "batch": batch, "init": init},
    )


def step_seislm(spec: RunSpec, run_dir: Path, ds: str, variant: str, n: int | None = None):
    """SeisLM-<variant> fine-tuned on the training records of ds (baselines.seislm.train); on a subset of n
    records, with the same number of optimizer steps."""
    folder = run_dir / "ftdata" / ds  # memory-mapped training and development arrays (ft.prepare_arrays)
    ft.prepare_arrays(run_dir, ds, folder)
    cfg = ft.FinetuneConfig.from_dict(spec.seislm_finetune_config)
    name = f"{ds}-{variant}" + (f"-n{n}" if n else "")
    records, val_every = None, 1
    if n:
        names = (run_dir / "data" / ds / "train_trace_names.txt").read_text().split()
        at = {x: i for i, x in enumerate(names)}  # the training array holds the records in this order
        records = [at[x] for x in subset_names(names, n)]
        if not (len(records) == len(set(records)) == n):
            raise RuntimeError(f"{ds}: the subset of {n} records has {len(set(records))}")
        step = cfg.batch_size * cfg.devices
        epochs = math.ceil(cfg.max_epochs * (len(names) // step) / (n // step))
        val_every = max(1, epochs // cfg.max_epochs)
        cfg = dataclasses.replace(cfg, max_epochs=epochs)
    ck = run_dir / "checkpoints" / f"seislmft_{name}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    out = run_dir / "model" / f"seislmft_{name}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = ft.train(variant, ds, folder, out, cfg, ck, records=records, val_every=val_every)
    _write_json(run_dir / "results" / f"seislmft-{name}.json", rec)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))
