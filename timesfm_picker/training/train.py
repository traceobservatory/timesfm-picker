"""Training of the picking head on stored TimesFM features.

TimesFM is frozen, so its features are computed once per training record (`extract_shard`); `train_head` fits the
head with AdamW and early stopping on the validation records.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from timesfm_picker.config import PATCH, PickerConfig, default_batch
from timesfm_picker.model.features import Projection, extract
from timesfm_picker.model.head import PickingHead
from timesfm_picker.model.preprocess import amplitude, scale, trim
from timesfm_picker.training.labels import soft_cross_entropy, soft_labels

logger = logging.getLogger(__name__)


def extract_shard(
    records: np.ndarray,
    p: np.ndarray,
    s: np.ndarray,
    is_val: np.ndarray,
    projection: Projection | None,
    out: str | Path,
    config: PickerConfig = PickerConfig(),
    device: str = "cuda",
) -> tuple[Path, Path]:
    """Records (N, 3, L) of one training shard -> <out>.npy (features, float16) and <out>_meta.npz."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    trimmed = [trim(w) for w in records]
    r, n_records = trimmed[0][1], len(trimmed)
    n_samples = trimmed[0][0].shape[-1]
    bs = default_batch(n_samples)
    npy_path = out.with_suffix(".npy")
    part_path = npy_path.with_name(npy_path.name + ".part")
    feats = None
    for a in range(0, n_records, bs):
        x = np.stack([scale(w) for w, _ in trimmed[a : a + bs]]).astype(np.float32)
        f = extract(x, projection, config, device).cpu().numpy()
        if feats is None:  # float16 TimesFM features; the raw control keeps float32 patches
            feats = np.lib.format.open_memmap(part_path, "w+", f.dtype, (n_records,) + f.shape[1:])
        feats[a : a + len(f)] = f
    feats.flush()
    del feats
    part_path.replace(npy_path)
    meta = out.with_name(out.name + "_meta.npz")
    meta_part = meta.with_name(meta.name + ".part.npz")
    np.savez(meta_part, p=p - r, s=s - r, is_val=is_val, L=n_samples, side=np.stack([amplitude(w) for w, _ in trimmed]))
    meta_part.replace(meta)
    return npy_path, meta


def raw_shard(records: np.ndarray, p: np.ndarray, s: np.ndarray, is_val: np.ndarray, shift: int = 0) -> FeatureShard:
    """The raw control's 'features' of one training shard, in memory: the scaled records cut into 32-sample patches
    (float32), with the same metadata as extract_shard."""
    trimmed = [trim(w) for w in records]
    r = trimmed[0][1]
    x = np.stack([scale(w) for w, _ in trimmed]).astype(np.float32)
    meta = {
        "p": p - r,
        "s": s - r,
        "is_val": is_val,
        "L": x.shape[-1],
        "side": np.stack([amplitude(w) for w, _ in trimmed]),
    }
    return FeatureShard(x.reshape(len(x), 3, -1, PATCH), meta, shift=shift)


@dataclass
class FeatureShard:
    """One shard of stored features: features (N, 3, n, D) (memory-mapped) and meta (p, s, is_val, L, side).
    `shift`: the sub-patch offset of the records (RunSpec.train_shifts)."""

    features: np.ndarray
    meta: dict
    shift: int = 0

    @classmethod
    def load(cls, npy: str | Path, meta: str | Path, shift: int = 0) -> FeatureShard:
        """A shard written by `extract_shard`: the features memory-mapped, the metadata in memory."""
        return cls(np.load(npy, mmap_mode="r"), dict(np.load(meta, allow_pickle=True)), shift=shift)

    def __len__(self):
        return len(self.features)


def _split(shards: list[FeatureShard], config: PickerConfig, n_records: int | None):
    """(training rows, validation rows) as (shard index, row) pairs. n_records: use only the first n_records of the
    subset (first n/10 validation and first 9n/10 training rows per shift group), as in the data-efficiency
    experiment."""
    rows, val = [], []
    n_val = n_tr = None
    if n_records:
        n_val, n_tr = n_records // 10, n_records - n_records // 10
    tr_counts: dict[int, int] = {}
    for j, sh in enumerate(shards):
        g = sh.shift
        for k in range(len(sh)):
            if sh.meta["is_val"][k]:
                if g == 0 and (n_val is None or len(val) < n_val):
                    val.append((j, k))
            elif n_tr is None or tr_counts.get(g, 0) < n_tr:
                rows.append((j, k))
                tr_counts[g] = tr_counts.get(g, 0) + 1
    rng = np.random.default_rng(7)
    val = [val[k] for k in sorted(rng.choice(len(val), min(len(val), config.max_val), replace=False))]
    return rows, val


def train_head(
    shards: list[FeatureShard],
    config: PickerConfig = PickerConfig(),
    device: str = "cuda",
    n_records: int | None = None,
    full_records: int | None = None,
    checkpoint: str | Path | None = None,
    fingerprint: str = "",
) -> tuple[PickingHead, dict]:
    """Fit a head on feature shards and return it with a training record. With n_records and full_records, epochs and
    patience are scaled to the same maximum number of optimizer steps. checkpoint: written after every epoch and
    resumed from if its fingerprint matches."""
    torch.manual_seed(config.seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    rows, val = _split(shards, config, n_records)
    if not rows or not val:
        raise ValueError(f"need training and validation records, got {len(rows)} and {len(val)} (is_val flags)")
    max_ep, pat = config.max_epochs, config.patience
    if n_records and full_records:
        n_groups = max(1, len({sh.shift for sh in shards}))
        f = ((full_records - full_records // 10) * n_groups) / len(rows)
        max_ep, pat = max(1, round(max_ep * f)), max(1, round(pat * f))
    n_samples = int(shards[0].meta["L"])
    logger.info(
        "training rows %s, validation rows %s, record length %s, at most %s epochs, patience %s",
        len(rows),
        len(val),
        n_samples,
        max_ep,
        pat,
    )

    def batch(ids, swap_rng=None):
        f = np.stack([shards[j].features[k] for j, k in ids])
        a = np.stack([shards[j].meta["side"][k] for j, k in ids]).astype(np.float32)
        y = np.stack(
            [soft_labels(shards[j].meta["p"][k], shards[j].meta["s"][k], n_samples, config.label_sigma) for j, k in ids]
        )
        if swap_rng is not None:
            m = swap_rng.random(len(ids)) < 0.5
            if m.any():
                f = f.copy()
                f[m] = f[m][:, [0, 2, 1]]
                a[m] = a[m][..., [0, 2, 1, 3]]
        return f, a, y

    def loader(ids, swap_rng=None):
        q = queue.Queue(maxsize=6)

        def produce():
            try:
                for a in range(0, len(ids), config.batch_size):
                    q.put(batch(ids[a : a + config.batch_size], swap_rng))
            except BaseException as e:  # hand the error to the consumer instead of leaving it waiting forever
                q.put(e)
            q.put(None)

        threading.Thread(target=produce, daemon=True).start()
        while (b := q.get()) is not None:
            if isinstance(b, BaseException):
                raise RuntimeError("loading a training batch failed") from b
            f, a, y = b
            yield (
                torch.from_numpy(f).to(device),
                torch.from_numpy(a).to(device),
                torch.from_numpy(y).permute(0, 2, 1).to(device),
            )

    head = PickingHead(config).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = max(1, max_ep * math.ceil(len(rows) / config.batch_size))
    warm_steps = max(0, round(config.warmup_epochs * math.ceil(len(rows) / config.batch_size)))

    def lr_mult(step: int) -> float:
        if warm_steps > 0 and step < warm_steps:
            return (step + 1) / warm_steps
        prog = min(1.0, (step - warm_steps) / max(1, total_steps - warm_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
    st = {"epoch": 0, "best": float("inf"), "bad": 0, "log": []}
    best_state = None
    c = (
        torch.load(checkpoint, map_location=device, weights_only=False)
        if checkpoint and Path(checkpoint).exists()
        else None
    )
    if c is not None and c.get("fingerprint", "") != fingerprint:
        logger.info("ignoring checkpoint %s: it belongs to another run or configuration", checkpoint)
        c = None
    if c is not None:
        head.load_state_dict(c["head"])
        opt.load_state_dict(c["opt"])
        st, best_state = c["st"], c["best_head"]
        sched.load_state_dict(c["sched"])
        if "rng" in c:  # dropout draws continue as without the interruption
            torch.set_rng_state(c["rng"]["cpu"].cpu())
            if c["rng"]["cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([t.cpu() for t in c["rng"]["cuda"]])
        logger.info("resumed after epoch %s", st["epoch"])
    t0 = time.time()
    while st["epoch"] < max_ep and st["bad"] < pat:
        e, te = st["epoch"], time.time()
        order = [rows[k] for k in np.random.default_rng(100 + e + 1000 * config.seed).permutation(len(rows))]
        swap_rng = np.random.default_rng(200 + e + 1000 * config.seed)
        head.train()
        tloss = []  # training loss of every step (dropout on), for the record only
        for f, a, y in loader(order, swap_rng):
            loss = soft_cross_entropy(head(f, a), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tloss.append(loss.detach())
        tloss = float(torch.stack(tloss).mean()) if tloss else float("nan")
        head.eval()
        with torch.no_grad():
            vloss = float(np.mean([soft_cross_entropy(head(f, a), y).item() for f, a, y in loader(val)]))
        st["log"].append({"epoch": e, "train": tloss, "val": vloss, "s": round(time.time() - te)})
        logger.info("epoch %s: training loss %.5f, validation loss %.5f (%.0f s)", e, tloss, vloss, time.time() - te)
        if vloss < st["best"] - 1e-5:
            st["best"], st["bad"] = vloss, 0
            best_state = {k: t.detach().cpu().clone() for k, t in head.state_dict().items()}
        else:
            st["bad"] += 1
        st["epoch"] = e + 1
        if checkpoint:
            rng = {
                "cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
            torch.save(
                {
                    "head": head.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "st": st,
                    "best_head": best_state,
                    "rng": rng,
                    "fingerprint": fingerprint,
                },
                tmp := Path(str(checkpoint) + ".part"),
            )
            tmp.replace(checkpoint)  # a stop while writing leaves the previous checkpoint intact
    head.load_state_dict(best_state)
    record = {
        "n_train": len(rows),
        "n_val": len(val),
        "val_loss": st["best"],
        "epochs": st["epoch"],
        "train_log": st["log"],
        "minutes": round((time.time() - t0) / 60, 1),
        "params": sum(p.numel() for p in head.parameters()),
    }
    return head.eval(), record


def save_head(head: PickingHead, config: PickerConfig, path: str | Path, **meta) -> None:
    """The release format read by TimesFMPicker: state_dict, config and metadata (e.g. thresholds, trained_on)."""
    torch.save(
        {"state_dict": {k: v.cpu() for k, v in head.state_dict().items()}, "config": config.to_dict(), "meta": meta},
        path,
    )
