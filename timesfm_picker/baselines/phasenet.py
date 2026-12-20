"""Baselines: PhaseNet retrained or fine-tuned with the recipe of the SeisBench pick benchmark, and the PhaseNet and
EQTransformer pretrained by SeisBench.

`annotate_proba` runs a model on complete records as SeisBench's annotate() does; `steered_proba` runs it on the
windows of the benchmark tasks.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import detrend
from torch.utils.data import DataLoader

from timesfm_picker.data.datasets import PHASE_DICT, fix_names, load_dataset
from timesfm_picker.training.labels import vector_cross_entropy

logger = logging.getLogger(__name__)

SAMPLE_BOUNDARIES = {"stead": (-1500, None), "instance": (-1000, None)}  # benchmark configs


def _augmentations(name: str, sigma: int = 20):
    import seisbench.generate as sbg

    lo, hi = SAMPLE_BOUNDARIES[name]
    return [
        sbg.OneOf(
            [
                sbg.WindowAroundSample(
                    list(PHASE_DICT), samples_before=3000, windowlen=6000, selection="random", strategy="variable"
                ),
                sbg.NullAugmentation(),
            ],
            probabilities=[2, 1],
        ),
        sbg.RandomWindow(low=lo, high=hi, windowlen=3001, strategy="pad"),
        sbg.ChangeDtype(np.float32),
        sbg.Normalize(demean_axis=-1, amp_norm_axis=-1, amp_norm_type="peak"),
        sbg.ProbabilisticLabeller(label_columns=PHASE_DICT, sigma=sigma, dim=0),
    ]


def train_phasenet(
    name: str,
    train_names: list[str],
    out: str | Path,
    epochs: int = 100,
    batch: int = 1024,
    lr: float = 1e-3,
    workers: int = 12,
    seed: int = 42,
    val_every: int = 1,
    sigma: int = 20,
    init: str | None = None,
    max_missing: int = 0,
) -> float:
    """PhaseNet trained on the named records of dataset `name` with the benchmark recipe; the best checkpoint goes to
    `out`. `init`: start from SeisBench's pretrained weights of that name. Returns the best development loss."""
    import seisbench.generate as sbg
    import seisbench.models as sbm
    from seisbench.util import worker_seeding

    torch.manual_seed(seed)
    ds = load_dataset(name)
    tr = fix_names(name, ds.train())
    tr.filter(tr.metadata["trace_name"].isin(set(train_names)).values, inplace=True)
    missing = len(set(train_names)) - tr.metadata["trace_name"].nunique()
    if missing > max_missing:
        raise RuntimeError(
            f"{name}: {missing} training records not found in the SeisBench training split; check the trace names"
        )
    if missing:
        logger.info(
            "%s: %s training records not found in the SeisBench training split (allowed: %s)",
            name,
            missing,
            max_missing,
        )
    dv = fix_names(name, ds.dev())
    logger.info("%s PhaseNet: train %s, dev %s, label sigma %s, batch %s", name, len(tr), len(dv), sigma, batch)
    tr.preload_waveforms(pbar=False)
    dv.preload_waveforms(pbar=False)
    gen_tr, gen_dv = sbg.GenericGenerator(tr), sbg.GenericGenerator(dv)
    aug = _augmentations(name, sigma)
    gen_tr.add_augmentations(aug)
    gen_dv.add_augmentations(_augmentations(name, sigma))  # random windows, as the benchmark recipe: dev loss is noisy
    _ = gen_tr[0]  # the labeller fixes its channel order on first use
    order = "".join(lab[0].upper() for lab in aug[-1].labels)
    model = sbm.PhaseNet(phases=order, norm="peak")
    if init:
        model.load_state_dict(_pretrained_state(init, order))
    model = model.cuda()
    dl_tr = DataLoader(
        gen_tr, batch_size=batch, shuffle=True, num_workers=workers, worker_init_fn=worker_seeding, drop_last=True
    )
    dl_dv = DataLoader(gen_dv, batch_size=batch, num_workers=workers, worker_init_fn=worker_seeding)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = np.inf
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        for b in dl_tr:
            loss = vector_cross_entropy(model(b["X"].cuda()), b["y"].cuda())
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (ep + 1) % val_every and ep != epochs - 1:
            continue
        model.eval()
        with torch.no_grad():
            v = float(np.mean([vector_cross_entropy(model(b["X"].cuda()), b["y"].cuda()).item() for b in dl_dv]))
        logger.info("%s PhaseNet epoch %s: development loss %.4f (%.0f s)", name, ep, v, time.time() - t0)
        if v < best:
            best = v
            torch.save({"state": model.state_dict(), "phases": order}, out)
    return best


def _pretrained_state(weights: str, order: str) -> dict:
    """State dict of SeisBench's pretrained PhaseNet `weights`, its output layer reordered to the phases `order`."""
    import seisbench.models as sbm

    pre = sbm.PhaseNet.from_pretrained(weights)
    labels = "".join(pre.labels)
    if sorted(labels) != sorted(order):
        raise RuntimeError(f"pretrained {weights}: phases {labels}, labeller {order}")
    perm = torch.tensor([labels.index(c) for c in order])
    st = {k: v.clone() for k, v in pre.state_dict().items()}
    out = [k for k in st if k.startswith("out.")]
    if not out:
        raise RuntimeError(f"pretrained {weights}: no output layer 'out.*' in {list(st)[-4:]}")
    for k in out:
        st[k] = st[k][perm]
    logger.info(
        "fine-tuning from pretrained PhaseNet '%s' (phases %s -> %s, norm %s)", weights, labels, order, pre.norm
    )
    return st


def load_phasenet(path: str | Path, device: str = "cuda"):
    """A retrained PhaseNet checkpoint ({"state", "phases"}) as a SeisBench model."""
    import seisbench.models as sbm

    st = torch.load(path, map_location="cpu", weights_only=False)
    m = sbm.PhaseNet(phases=st["phases"], norm="peak")
    m.load_state_dict(st["state"])
    return m.to(device).eval()


def load_pretrained(kind: str, weights: str, device: str = "cuda"):
    """SeisBench's pretrained PhaseNet or EQTransformer, e.g. ("PhaseNet", "stead")."""
    import seisbench
    import seisbench.models as sbm

    try:
        m = getattr(sbm, kind).from_pretrained(weights)
    except Exception:
        # an interrupted download leaves "<version>.partial" files that SeisBench cannot parse on later loads: remove
        # them and download again
        partial = list(Path(seisbench.cache_model_root).rglob("*.partial*"))
        if not partial:
            raise
        for f in partial:
            f.unlink(missing_ok=True)
        m = getattr(sbm, kind).from_pretrained(weights)
    return m.to(device).eval()


def annotate_proba(m, records: np.ndarray) -> np.ndarray:
    """(B, 3, L) records -> (B, L, 3) P, S and detection traces of a SeisBench model, as its annotate() computes
    them (its own normalization, window overlap and stacking), except that the window edges are blinded only where
    windows overlap, never at the record ends, so that early arrivals stay visible."""
    a = {k: v[1] for k, v in m._annotate_args.items()} | dict(getattr(m, "default_args", None) or {})
    win_len = m.in_samples
    ov = a.get("overlap", 0)
    ov = int(ov * win_len) if isinstance(ov, float) and ov < 1 else int(ov)
    b0, b1 = a.get("blinding", (0, 0))
    use_max = a.get("stacking", "avg") == "max"
    dev = next(m.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(records, dtype=np.float32)).to(dev)
    n_batch, n_chan, n_in = x.shape
    if n_in < win_len:
        x = torch.nn.functional.pad(x, (0, win_len - n_in))
    n_samples = x.shape[-1]
    starts = list(range(0, n_samples - win_len + 1, win_len - ov))
    if starts[-1] != n_samples - win_len:
        starts.append(n_samples - win_len)
    win = torch.stack([x[:, :, s : s + win_len] for s in starts], 1).reshape(-1, n_chan, win_len)
    outs = []
    with torch.inference_mode():
        for k in range(0, len(win), 512):
            pre = m.annotate_batch_pre(win[k : k + 512].clone(), {})
            pre, piggy = pre if isinstance(pre, tuple) else (pre, None)
            outs.append(m.annotate_batch_post(m(pre), piggy, {"blinding": (0, 0)}).float())
    y = torch.cat(outs).reshape(n_batch, len(starts), win_len, -1)
    acc = torch.full((n_batch, n_samples, y.shape[-1]), -torch.inf if use_max else 0.0, device=y.device)
    cnt = torch.zeros((n_batch, n_samples, 1), device=y.device)
    for j, s in enumerate(starts):
        lo, hi = (0 if s == 0 else b0), (win_len if s + win_len >= n_samples else win_len - b1)
        if use_max:
            acc[:, s + lo : s + hi] = torch.maximum(acc[:, s + lo : s + hi], y[:, j, lo:hi])
        else:
            acc[:, s + lo : s + hi] += y[:, j, lo:hi]
        cnt[:, s + lo : s + hi] += 1
    acc = torch.where(cnt > 0, acc / (1 if use_max else cnt.clamp(min=1)), torch.zeros_like(acc))
    acc = acc[:, :n_in].cpu().numpy()
    if type(m).__name__ == "PhaseNet":  # channels in label order, e.g. "PSN"
        lab = list(m.labels)
        return np.stack([acc[..., lab.index("P")], acc[..., lab.index("S")], 1 - acc[..., lab.index("N")]], -1)
    return np.stack([acc[..., 1], acc[..., 2], acc[..., 0]], -1)  # EQTransformer: detection, P, S


def steered_proba(m, windows: np.ndarray, batch: int = 512) -> np.ndarray:
    """(N, 3, in_samples) steered windows (evaluation.benchmark.steered_windows) -> (N, W, 3) P, S
    and detection of a SeisBench PhaseNet or EQTransformer, with the benchmark's evaluation normalization (PhaseNet:
    demean + peak; EQTransformer: linear detrend + peak, per component) and a plain forward pass, no blinding."""
    x = np.asarray(windows, np.float32)
    phasenet = type(m).__name__ == "PhaseNet"
    x = x - x.mean(-1, keepdims=True) if phasenet else detrend(x, axis=-1).astype(np.float32)
    x = x / (np.abs(x).max(-1, keepdims=True) + 1e-10)
    dev = next(m.parameters()).device
    out = []
    with torch.no_grad():
        for k in range(0, len(x), batch):
            y = m(torch.from_numpy(np.ascontiguousarray(x[k : k + batch])).to(dev))
            if phasenet:
                y = y.float().cpu().numpy()
                lab = list(m.labels)
                out.append(np.stack([y[:, lab.index("P")], y[:, lab.index("S")], 1 - y[:, lab.index("N")]], -1))
            else:
                det, p, s = (o.float().cpu().numpy() for o in y)
                out.append(np.stack([p, s, det], -1))
    return np.concatenate(out) if out else np.zeros((0, x.shape[-1], 3), np.float32)
