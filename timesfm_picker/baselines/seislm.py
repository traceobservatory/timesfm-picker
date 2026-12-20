"""SeisLM fine-tuned for phase picking with its authors' recipe (Liu et al., 2024, arXiv 2410.15765; code:
github.com/liutianlin0121/seisLM), on the training records of a run.

The pretrained encoder and a picking head are trained on 30 s windows with AdamW (learning rate 1e-3, weight decay
0.1, warm-up and cosine decay) for 30 epochs at an effective batch of 128; the checkpoint with the lowest
development loss is kept. On one GPU the authors' two replicas become two micro-batches per optimizer step.
INSTANCE uses the STEAD hyperparameters with the benchmark's INSTANCE window limits. Complete records are
predicted in overlapping windows (`annotate`), as for the retrained PhaseNet.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
import random
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from timesfm_picker.baselines.phasenet import SAMPLE_BOUNDARIES
from timesfm_picker.config import SHARD
from timesfm_picker.training.labels import vector_cross_entropy

logger = logging.getLogger(__name__)

WINDOW = 3001  # samples, as in the authors' augmentations and evaluation
# the pretrained SeisLM on Hugging Face (MIT license), at a pinned revision
CHECKPOINTS = {"base": ("ltlltl2006/seislm-base", "a9e9f79af940a3ea28a49ef9fa495ae89b48d576")}
FAMILY = {"base": "SeisLMBaseFT"}
# Stored onsets (up to 4 P and 4 S per record, timesfm_picker.data.datasets.MAX_PICKS) are handed to SeisBench's
# augmentations under column names of the authors' phase_dict; only the phase of a column matters to the window
# selection and labels.
P_COLUMNS = ("trace_P_arrival_sample", "trace_P1_arrival_sample", "trace_Pg_arrival_sample", "trace_Pn_arrival_sample")
S_COLUMNS = ("trace_S_arrival_sample", "trace_S1_arrival_sample", "trace_Sg_arrival_sample", "trace_Sn_arrival_sample")


@dataclass
class FinetuneConfig:
    """The authors' phase-picking configuration (stead_seisLM.json) and the settings needed to run it on one GPU. The
    defaults are the recipe; small test runs change max_steps, n_train, n_dev, batch_size, device and the loader
    settings."""

    max_epochs: int = 30
    batch_size: int = 64  # per micro-batch (per GPU in the authors' run)
    devices: int = 2  # GPUs of the authors' run: micro-batches per optimizer step
    learning_rate: float = 1e-3
    weight_decay: float = 0.1
    warmup_frac_step: float = 0.1
    sigma: int = 20  # label standard deviation in samples
    num_labels: int = 3
    apply_spec_augment: bool = True
    mask_time_prob: float = 0.0
    mask_feature_prob: float = 0.2
    mask_feature_length: int = 10
    layerdrop: float = 0.0
    wav2vec2_dropout_rate: float = 0.0  # set on the model config by the authors; the encoder does not read it
    head_dropout_rate: float = 0.2
    freeze_feature_encoder: bool = False
    freeze_base_model: bool = False
    use_weighted_layer_sum: bool = False
    seed: int = 42  # phasepick_run.py: config.get("seed", 42)
    num_workers: int = 8  # phasepick_run.py default
    prefetch_factor: int = 2
    val_batch_size: int = 128  # evaluation mode: the development loss does not depend on it
    # one GPU, float32 with TF32 matrix products (the authors' setting)
    device: str = "cuda"
    # recompute transformer activations in the backward pass (memory only, same gradients): "on", "off", or "auto"
    # = on when one training micro-batch would need more than 85 % of the GPU's memory (`memory_probe`)
    checkpoint_layers: str = "auto"
    # small test runs (0 = all)
    max_steps: int = 0
    n_train: int = 0
    n_dev: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> FinetuneConfig:
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown FinetuneConfig settings {sorted(unknown)}")
        return cls(**d)


def sample_boundaries(ds: str) -> tuple:
    """Limits of the random window start: the authors' STEAD value (-1500, None) is the pick benchmark's; for other
    datasets the pick benchmark's value that the retrained PhaseNet baseline uses."""
    return tuple(SAMPLE_BOUNDARIES[ds])


def model_args(cfg: FinetuneConfig, ds: str) -> dict:
    """The model_args of the authors' configuration, set on the pretrained model's config (phasepick_models.py)."""
    return {
        "sample_boundaries": list(sample_boundaries(ds)),
        "sigma": cfg.sigma,
        "num_labels": cfg.num_labels,
        "apply_spec_augment": cfg.apply_spec_augment,
        "mask_time_prob": cfg.mask_time_prob,
        "mask_feature_prob": cfg.mask_feature_prob,
        "mask_feature_length": cfg.mask_feature_length,
        "layerdrop": cfg.layerdrop,
        "wav2vec2_dropout_rate": cfg.wav2vec2_dropout_rate,
        "head_dropout_rate": cfg.head_dropout_rate,
        "freeze_feature_encoder": cfg.freeze_feature_encoder,
        "freeze_base_model": cfg.freeze_base_model,
        "use_weighted_layer_sum": cfg.use_weighted_layer_sum,
    }


class DoubleConvBlock(nn.Module):
    """seisLM.model.task_specific.shared_task_specific.DoubleConvBlock (the authors' module imports Lightning, which
    the environment does not need otherwise; the code is the same)."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dropout_rate: float,
        padding: str = "valid",
        strides: list[int] = (1, 2),
    ):
        super().__init__()
        kw = {"kernel_size": kernel_size, "out_channels": out_channels, "padding": padding, "bias": False}
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, stride=strides[0], **kw),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Conv1d(in_channels=out_channels, stride=strides[1], **kw),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )

    def forward(self, x):
        return self.double_conv(x)


class FrameClassifier(nn.Module):
    """seisLM.model.task_specific.phasepick_models.MultiDimWav2Vec2ForFrameClassification without the weighted layer
    sum (not used by the recipe): the same modules, created in the same order, with the same names and forward pass,
    so that its state dict is that of the authors' model."""

    def __init__(self, config):
        super().__init__()
        from seisLM.model.foundation import initialization
        from seisLM.model.foundation.multidim_wav2vec2 import Wav2Vec2Model

        if config.use_weighted_layer_sum:
            raise RuntimeError("the recipe reads the last hidden state")
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = nn.Linear(config.hidden_size + config.input_dim, config.num_labels)
        self.num_labels = config.num_labels
        self.apply(lambda module: initialization.init_wav2vec2_weights(config=config, module=module))
        self.hidden_dropout = nn.Dropout(config.head_dropout_rate)
        self.double_conv = DoubleConvBlock(
            in_channels=config.hidden_size + config.input_dim,
            out_channels=config.hidden_size + config.input_dim,
            kernel_size=3,
            dropout_rate=config.head_dropout_rate,
            padding="same",
            strides=[1, 1],
        )

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        """(B, 3, L) normalized windows -> (B, 3, L) probabilities of P, S and noise."""
        hidden = self.wav2vec2(
            input_values, attention_mask=None, output_attentions=False, output_hidden_states=False
        ).last_hidden_state
        n_samples = input_values.shape[-1]
        if hidden.shape[1] != n_samples:
            hidden = torch.nn.functional.interpolate(
                hidden.transpose(1, 2), size=n_samples, mode="linear", align_corners=False
            ).transpose(1, 2)
        hidden = torch.cat([hidden, input_values.transpose(1, 2)], dim=-1)
        hidden = self.double_conv(hidden.transpose(1, 2)).transpose(1, 2)
        hidden = self.hidden_dropout(hidden)
        logits = self.classifier(hidden).transpose(1, 2)
        return torch.nn.functional.softmax(logits, dim=1)


def _drop_masked_spec_embed(m: nn.Module) -> None:
    if hasattr(m.wav2vec2, "masked_spec_embed"):
        del m.wav2vec2.masked_spec_embed


def build_model(variant: str, cfg: FinetuneConfig, ds: str) -> FrameClassifier:
    """The pretrained SeisLM encoder with a new picking head, built as the authors' training module builds it."""
    from seisLM.pretrained import load_pretrained

    repo, revision = CHECKPOINTS[variant]
    pre = load_pretrained(repo, revision=revision, device="cpu")
    config = pre.config
    for k, v in model_args(cfg, ds).items():
        setattr(config, k, v)
    model = FrameClassifier(config)
    if not config.apply_spec_augment or config.mask_time_prob == 0.0:
        _drop_masked_spec_embed(pre)
        _drop_masked_spec_embed(model)
    model.wav2vec2.load_state_dict(pre.wav2vec2.state_dict())
    del pre
    if config.freeze_feature_encoder:
        model.wav2vec2.feature_extractor._freeze_parameters()
    if config.freeze_base_model:
        for p in model.wav2vec2.parameters():
            p.requires_grad = False
    return model


def _checkpoint_layers(model: FrameClassifier) -> None:
    """Recompute each transformer layer's activations in the backward pass instead of storing them. The encoder has
    no dropout and no layer drop in the recipe, and torch restores the random state, so the gradients are those of
    the plain forward pass."""
    for layer in model.wav2vec2.encoder.layers:
        f = layer.forward

        def fwd(hidden_states, attention_mask=None, output_attentions=False, _f=f):
            return checkpoint(
                _f,
                hidden_states,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                use_reentrant=False,
            )

        layer.forward = fwd


def lr_lambda_factory(max_train_steps: int, devices: int, warmup_frac_step: float):
    """The authors' schedule (configure_optimizers): max_train_steps = max_epochs * len(train_loader) at the
    per-GPU batch size, t_max and t_warmup divided by the number of GPUs; linear warm-up, then half-cycle cosine."""
    t_max = int(max_train_steps // devices)
    t_warmup = int((warmup_frac_step * max_train_steps) // devices)

    def lr_lambda(step: int):
        if step < t_warmup:
            return step / t_warmup
        return 0.5 * (1 + np.cos((step - t_warmup) * math.pi / (t_max - t_warmup)))

    return lr_lambda, t_max, t_warmup


def augmentations(cfg: FinetuneConfig, ds: str) -> list:
    """MultiDimWav2Vec2ForFrameClassificationLit.get_augmentations (training and development loss)."""
    import seisbench.generate as sbg
    from seisLM.data_pipeline.augmentations import FillMissingComponents
    from seisLM.utils.data_utils import phase_dict

    lo, hi = sample_boundaries(ds)
    return [
        sbg.OneOf(
            [
                sbg.WindowAroundSample(
                    list(phase_dict.keys()),
                    samples_before=3000,
                    windowlen=6000,
                    selection="random",
                    strategy="variable",
                ),
                sbg.NullAugmentation(),
            ],
            probabilities=[2, 1],
        ),
        sbg.RandomWindow(low=lo, high=hi, windowlen=WINDOW, strategy="pad"),
        sbg.ChangeDtype(np.float32),
        FillMissingComponents(),
        sbg.Normalize(demean_axis=-1, amp_norm_axis=-1, amp_norm_type="std"),
        sbg.ProbabilisticLabeller(label_columns=phase_dict, sigma=cfg.sigma, dim=0),
    ]


class ArrayRecords:
    """Records of a memory-mapped array behind the two methods seisbench.generate.GenericGenerator calls on a
    SeisBench dataset (len, get_sample). The array is opened in each process that reads it (DataLoader workers
    receive the paths, not the data)."""

    def __init__(self, folder: str | Path, part: str, n: int = 0, records=None):
        self.folder, self.part = str(folder), part
        meta = np.load(Path(folder) / f"{part}_meta.npz")
        # records: positions in the array of the records to use (a training subset); n: the first n (small test runs)
        self.records = None if records is None else np.asarray(records, dtype=np.int64)
        if not (self.records is None or (not n and 0 <= self.records.min() and self.records.max() < len(meta["p"]))):
            raise ValueError("records must be positions in the array and cannot be combined with n")
        if self.records is not None:
            self.n = len(self.records)
        elif n:
            self.n = min(n, len(meta["p"]))
        else:
            self.n = len(meta["p"])
        self._w = self._p = self._s = None

    def __len__(self):
        return self.n

    def __getstate__(self):
        return {
            "folder": self.folder,
            "part": self.part,
            "n": self.n,
            "records": self.records,
            "_w": None,
            "_p": None,
            "_s": None,
        }

    def _open(self):
        meta = np.load(Path(self.folder) / f"{self.part}_meta.npz")
        self._p, self._s = np.asarray(meta["p"], np.float64), np.asarray(meta["s"], np.float64)
        self._w = np.load(Path(self.folder) / f"{self.part}_waves.npy", mmap_mode="r")

    def get_sample(self, idx: int):
        if self._w is None:
            self._open()
        if idx < 0 or idx >= self.n:
            raise IndexError(idx)
        if self.records is not None:
            idx = int(self.records[idx])
        md = {"trace_sampling_rate_hz": 100.0}
        for cols, vals in ((P_COLUMNS, self._p[idx]), (S_COLUMNS, self._s[idx])):
            for c, v in zip(cols, vals):
                if np.isfinite(v):
                    md[c] = float(v)
        return np.array(self._w[idx], dtype=np.float32), md


def _worker_init(worker_id: int) -> None:
    from seisbench.util import worker_seeding

    torch.set_num_threads(1)
    worker_seeding(worker_id)


def loaders(folder: str | Path, cfg: FinetuneConfig, ds: str, records=None):
    """Training and development loaders with the authors' augmentations."""
    import seisbench.generate as sbg

    tr, dv = (
        sbg.GenericGenerator(ArrayRecords(folder, "train", cfg.n_train, records)),
        sbg.GenericGenerator(ArrayRecords(folder, "dev", cfg.n_dev)),
    )
    tr.add_augmentations(augmentations(cfg, ds))
    dv.add_augmentations(augmentations(cfg, ds))
    kw = {"num_workers": cfg.num_workers, "worker_init_fn": _worker_init, "pin_memory": cfg.device.startswith("cuda")}
    if cfg.num_workers:
        kw |= {"prefetch_factor": cfg.prefetch_factor, "persistent_workers": True}
    dl_tr = DataLoader(tr, batch_size=cfg.batch_size * cfg.devices, shuffle=True, drop_last=True, **kw)
    dl_dv = DataLoader(dv, batch_size=cfg.val_batch_size, **kw)
    return dl_tr, dl_dv


def _npz_shape(path: str | Path, member: str) -> tuple:
    """Shape of one array of an uncompressed .npz, read from its header only."""
    with zipfile.ZipFile(path) as zf, zf.open(member + ".npy") as f:
        version = np.lib.format.read_magic(f)
        shape, _, _ = (
            np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        )(f)
    return tuple(shape)


def prepare_arrays(run_dir: Path, ds: str, out: str | Path) -> dict:
    """Copy the training records and the development records of ds from the record shards of the run directory into
    memory-mapped arrays under `out`, once."""
    out = Path(out)
    ready = out / "READY.json"
    if ready.exists():
        return json.loads(ready.read_text())
    out.mkdir(parents=True, exist_ok=True)
    info = {"dataset": ds}
    data = run_dir / "data" / ds
    names = (data / "train_trace_names.txt").read_text().split()
    tg = pd.concat([pd.read_csv(data / "targets" / f"task{t}.csv") for t in ("1", "23")])
    dev_names = set(tg.loc[tg["trace_split"] == "dev", "trace_name"].astype(str))
    test_names = set(tg.loc[tg["trace_split"] == "test", "trace_name"].astype(str))

    def shard_keys(kind):
        return sorted((data / kind).glob("*.npz"))

    def write(part, keys, select):
        sel, total, n_samples = [], 0, None
        for k in keys:
            z = np.load(k)
            tn = np.asarray(z["trace_name"]).astype(str)
            z.close()
            m = select(tn)
            sel.append(m)
            total += int(m.sum())
            if m.any():
                shape = _npz_shape(k, "waves")
                if not (n_samples in (None, shape[-1]) and shape[1] == 3):
                    raise RuntimeError(f"{k}: waves {shape}, other shards {n_samples}")
                n_samples = shape[-1]
        tmp = out / f"{part}_waves.npy.part"
        w = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(total, 3, n_samples))
        p_onsets, s_onsets, trace_names, a = np.full((total, 4), np.nan), np.full((total, 4), np.nan), [], 0
        for k, m in zip(keys, sel):
            if not m.any():
                continue
            t0 = time.time()
            z = np.load(k)
            waves = np.asarray(z["waves"])  # read once: every z["waves"] re-reads the whole array
            b = a + int(m.sum())
            w[a:b] = waves[m]
            p_onsets[a:b], s_onsets[a:b] = np.asarray(z["p"])[m], np.asarray(z["s"])[m]
            trace_names += list(np.asarray(z["trace_name"]).astype(str)[m])
            z.close()
            a = b
            logger.info("%s %s: %s %s records (%.1f s)", ds, part, k.name, int(m.sum()), time.time() - t0)
        w.flush()
        del w
        np.savez(out / f"{part}_meta.part.npz", p=p_onsets, s=s_onsets, trace_name=np.array(trace_names))
        return total, n_samples, trace_names

    n_tr, n_samples_tr, tr_names = write(
        "train", shard_keys("train")[: math.ceil(len(names) / SHARD)], lambda tn: np.ones(len(tn), bool)
    )
    if tr_names != names:
        raise RuntimeError(f"{ds}: training shards do not hold the records of train_trace_names.txt in order")
    n_dv, n_samples_dv, dv_names = write("dev", shard_keys("eval"), lambda tn: np.isin(tn, list(dev_names)))
    for part in ("train", "dev"):
        (out / f"{part}_waves.npy.part").replace(out / f"{part}_waves.npy")
        (out / f"{part}_meta.part.npz").replace(out / f"{part}_meta.npz")
    info |= {
        "train_records": n_tr,
        "train_length": n_samples_tr,
        "dev_records": n_dv,
        "dev_length": n_samples_dv,
        "dev_target_records": len(dev_names),
        "dev_duplicates": len(dv_names) - len(set(dv_names)),
        "train_names_in_dev_targets": len(set(tr_names) & dev_names),
        "train_names_in_test_targets": len(set(tr_names) & test_names),
    }
    ready.write_text(json.dumps(info, indent=1))
    logger.info("%s arrays ready: %s", ds, info)
    return info


def _seed_everything(seed: int) -> None:
    os.environ["PL_GLOBAL_SEED"] = str(seed)  # as Lightning's seed_everything in the authors' code
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _backends() -> None:
    """phasepick_run.py: cudnn benchmark and deterministic, TF32 matrix products."""
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("high")


def memory_probe(model: FrameClassifier, cfg: FinetuneConfig) -> int:
    """Bytes of GPU memory one training micro-batch needs (peak reserved by a forward and backward pass of
    cfg.batch_size windows, plus the two AdamW moments). The model's state and the random generators are restored
    afterwards, so the probe leaves the run unchanged. A pass that does not fit returns the GPU's total memory."""
    dev = torch.device(cfg.device)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all(), np.random.get_state())
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    model.train()
    try:
        x = torch.zeros(cfg.batch_size, 3, WINDOW, device=dev)
        y = torch.zeros(cfg.batch_size, 3, WINDOW, device=dev, dtype=torch.float64)
        y[:, 2] = 1
        vector_cross_entropy(model(x), y).backward()
        torch.cuda.synchronize(dev)
        peak = torch.cuda.max_memory_reserved(dev) + 8 * sum(p.numel() for p in model.parameters() if p.requires_grad)
    except torch.cuda.OutOfMemoryError:
        peak = torch.cuda.get_device_properties(dev).total_memory
    model.zero_grad(set_to_none=True)
    model.load_state_dict(state)
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state_all(rng[1])
    np.random.set_state(rng[2])
    torch.cuda.empty_cache()
    return int(peak)


def setup(variant: str, ds: str, cfg: FinetuneConfig):
    """The authors' backend settings and seed, the model on cfg.device (transformer activations recomputed if
    cfg.checkpoint_layers says so) and its AdamW optimizer; returns (model, optimizer, {"checkpoint_layers",
    "probe_bytes"})."""
    _backends()
    _seed_everything(cfg.seed)
    model = build_model(variant, cfg, ds).to(cfg.device)
    info = {"checkpoint_layers": cfg.checkpoint_layers == "on", "probe_bytes": None}
    if cfg.checkpoint_layers == "auto" and cfg.device.startswith("cuda"):
        info["probe_bytes"] = memory_probe(model, cfg)
        total = torch.cuda.get_device_properties(torch.device(cfg.device)).total_memory
        info["checkpoint_layers"] = info["probe_bytes"] > 0.85 * total
        logger.info(
            "memory probe: %.1f GiB of %.1f GiB for a micro-batch of %s: transformer activations %s",
            info["probe_bytes"] / 2**30,
            total / 2**30,
            cfg.batch_size,
            "recomputed" if info["checkpoint_layers"] else "stored",
        )
    if info["checkpoint_layers"]:
        _checkpoint_layers(model)
    opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    return model, opt, info


def train_step(model, opt, sched, batch: dict, cfg: FinetuneConfig, dev) -> torch.Tensor:
    """One optimizer step on a batch of cfg.devices x cfg.batch_size windows: each micro-batch's mean loss divided by
    cfg.devices and back-propagated (the gradient average of the authors' DDP replicas), then AdamW and the schedule.
    Returns the mean loss of the batch (on the device, no synchronization)."""
    x, y = batch["X"].to(dev, non_blocking=True), batch["y"].to(dev, non_blocking=True)
    mb = cfg.batch_size
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((), device=dev, dtype=torch.float64)
    for k in range(cfg.devices):
        loss = vector_cross_entropy(model(x[k * mb : (k + 1) * mb]), y[k * mb : (k + 1) * mb])
        (loss / cfg.devices).backward()
        total += loss.detach() / cfg.devices
    opt.step()
    sched.step()
    return total


def dev_loss(model, dl, dev, max_windows: int = 0) -> tuple[float, int]:
    """Mean loss over the windows of the development loader in evaluation mode (the authors' val/loss: per-batch
    means weighted by batch size); max_windows > 0 stops early (small test runs). Returns (loss, windows)."""
    model.eval()
    total, n = torch.zeros((), device=dev, dtype=torch.float64), 0
    with torch.no_grad():
        for b in dl:
            x, y = b["X"].to(dev, non_blocking=True), b["y"].to(dev, non_blocking=True)
            total += vector_cross_entropy(model(x), y) * len(x)
            n += len(x)
            if max_windows and n >= max_windows:
                break
    return float(total) / max(n, 1), n


def train(
    variant: str,
    ds: str,
    folder: str | Path,
    out: str | Path,
    cfg: FinetuneConfig,
    checkpoint: str | Path,
    records=None,
    val_every: int = 1,
) -> dict:
    """Fine-tune SeisLM-<variant> on the arrays of `folder` and write the checkpoint with the lowest development loss
    to `out`; resumes from `checkpoint`. Returns a training record."""
    folder, out, checkpoint = Path(folder), Path(out), Path(checkpoint)
    dl_tr, dl_dv = loaders(folder, cfg, ds, records)
    n_records = len(dl_tr.dataset)
    model, opt, mem = setup(variant, ds, cfg)
    # max_train_steps as the authors compute it: max_epochs * len(train_loader) at the per-GPU batch size
    max_train_steps = cfg.max_epochs * (n_records // cfg.batch_size)
    lr_lambda, t_max, t_warmup = lr_lambda_factory(max_train_steps, cfg.devices, cfg.warmup_frac_step)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    steps_per_epoch = len(dl_tr)
    fp = {"variant": variant, "dataset": ds, "finetune": asdict(cfg), "records": n_records, "folder": str(folder)}
    if records is not None:
        fp |= {
            "subset": hashlib.sha256(np.asarray(records, dtype=np.int64).tobytes()).hexdigest(),
            "val_every": val_every,
        }
    fp = json.dumps(fp, sort_keys=True)
    rec = {
        "variant": variant,
        "dataset": ds,
        "train_records": n_records,
        "dev_records": len(dl_dv.dataset),
        "steps_per_epoch": steps_per_epoch,
        "max_train_steps": max_train_steps,
        "t_max": t_max,
        "t_warmup": t_warmup,
        "finetune": asdict(cfg),
        "sample_boundaries": list(sample_boundaries(ds)),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "torch": torch.__version__,
        "memory": mem,
        "epochs": [],
    }
    if records is not None:
        rec |= {"subset_records": n_records, "val_every": val_every}
    start, best, best_state, step = 0, math.inf, None, 0
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if ck.get("fingerprint") == fp:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            start, best, best_state, step = ck["epoch"] + 1, ck["best"], ck["best_state"], ck["step"]
            rec["epochs"] = ck["epochs"]
            torch.set_rng_state(ck["rng"]["torch"])
            np.random.set_state(ck["rng"]["numpy"])
            if torch.cuda.is_available() and ck["rng"].get("cuda") is not None:
                torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
            logger.info(
                "resumed %s %s after epoch %s (step %s, best development loss %.5f)",
                variant,
                ds,
                ck["epoch"],
                step,
                best,
            )
        else:
            logger.info("%s belongs to another run: starting afresh", checkpoint)
    logger.info(
        "SeisLM-%s fine-tuning on %s: %s training records, %s development records, %s steps per epoch of %s x %s, "
        "warm-up %s of %s scheduled steps, %s trainable parameters, device %s",
        variant,
        ds,
        n_records,
        len(dl_dv.dataset),
        steps_per_epoch,
        cfg.devices,
        cfg.batch_size,
        t_warmup,
        t_max,
        rec["trainable_parameters"],
        cfg.device,
    )
    dev = torch.device(cfg.device)
    if not (start % val_every == 0 or start == cfg.max_epochs):
        raise RuntimeError("the checkpoint is not at an evaluated epoch")
    t0, n_steps = time.time(), 0
    loss_sum = torch.zeros((), device=dev, dtype=torch.float64)
    for ep in range(start, cfg.max_epochs):
        if n_steps == 0:
            t0 = time.time()
        model.train()
        n_epoch = 0
        for b in dl_tr:
            loss = train_step(model, opt, sched, b, cfg, dev)
            loss_sum += loss
            step += 1
            n_steps += 1
            n_epoch += 1
            if step % 50 == 0:
                logger.info(
                    "%s %s epoch %s step %s: loss %.5f lr %.3e (%.0f s)",
                    variant,
                    ds,
                    ep,
                    step,
                    loss.item(),
                    sched.get_last_lr()[0],
                    time.time() - t0,
                )
            if cfg.max_steps and n_epoch >= cfg.max_steps:
                break
        if (ep + 1) % val_every and ep + 1 < cfg.max_epochs:
            continue
        t_train = time.time() - t0
        v, v_n = dev_loss(model, dl_dv, dev, cfg.max_steps * cfg.val_batch_size)
        e = {
            "epoch": ep,
            "train_loss": float(loss_sum) / max(n_steps, 1),
            "dev_loss": v,
            "steps": n_steps,
            "lr_end": sched.get_last_lr()[0],
            "train_s": round(t_train, 1),
            "dev_s": round(time.time() - t0 - t_train, 1),
            "dev_windows": v_n,
        }
        rec["epochs"].append(e)
        if v < best:
            best = v
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            e["best"] = True
        logger.info(
            "%s %s epoch %s: train loss %.5f, development loss %.5f (%.0f s train, %.0f s development)%s",
            variant,
            ds,
            ep,
            e["train_loss"],
            v,
            e["train_s"],
            e["dev_s"],
            " best" if e.get("best") else "",
        )
        tmp = checkpoint.with_name(checkpoint.name + ".part")
        torch.save(
            {
                "fingerprint": fp,
                "epoch": ep,
                "step": step,
                "best": best,
                "best_state": best_state,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "epochs": rec["epochs"],
                "rng": {
                    "torch": torch.get_rng_state(),
                    "numpy": np.random.get_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
            },
            tmp,
        )
        tmp.replace(checkpoint)
        n_steps = 0
        loss_sum = torch.zeros((), device=dev, dtype=torch.float64)
    rec["best_dev_loss"] = best
    rec["best_epoch"] = min(rec["epochs"], key=lambda e: e["dev_loss"])["epoch"]
    rec["steps"] = step
    save(out, best_state, model.config, variant, ds, cfg, rec)
    return rec


def save(out: Path, state: dict, config, variant: str, ds: str, cfg: FinetuneConfig, rec: dict) -> None:
    c = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    tmp = out.with_name(out.name + ".part")
    torch.save(
        {
            "state": state,
            "config": c,
            "variant": variant,
            "dataset": ds,
            "finetune": asdict(cfg),
            "best_epoch": rec["best_epoch"],
            "dev_loss": rec["best_dev_loss"],
        },
        tmp,
    )
    tmp.replace(out)


def load(path: str | Path, device: str = "cuda") -> FrameClassifier:
    """A fine-tuned checkpoint (`train`) as a model in evaluation mode."""
    from ml_collections import ConfigDict

    ck = torch.load(path, map_location="cpu", weights_only=False)
    config = ConfigDict(ck["config"])
    model = FrameClassifier(config)
    if not config.apply_spec_augment or config.mask_time_prob == 0.0:
        _drop_masked_spec_embed(model)
    model.load_state_dict(ck["state"])
    return model.to(device).eval()


@functools.lru_cache(maxsize=1)
def phasenet_annotate_args() -> tuple[int, tuple[int, int], str]:
    """(overlap in samples, blinding, stacking) with which baselines.phasenet.annotate_proba runs the retrained
    PhaseNet: SeisBench's PhaseNet annotate defaults (that model has no default_args of its own), blinding only where
    windows overlap."""
    import seisbench.models as sbm

    m = sbm.PhaseNet(phases="PSN", norm="peak")
    a = {k: v[1] for k, v in m._annotate_args.items()} | dict(getattr(m, "default_args", None) or {})
    ov = a.get("overlap", 0)
    ov = int(ov * m.in_samples) if isinstance(ov, float) and ov < 1 else int(ov)
    return ov, tuple(a.get("blinding", (0, 0))), a.get("stacking", "avg")


def _preprocess(win: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """The authors' evaluation preprocessing of a window: missing components filled, demean, division by the standard
    deviation."""
    std = win.std(-1, unbiased=False)
    zero = std == 0
    nz = zero.sum(1)
    for n in torch.nonzero((nz > 0) & (nz < win.shape[1])).flatten().tolist():
        z = zero[n].cpu().numpy()
        src = np.flatnonzero(~z)
        for r in np.flatnonzero(z):
            win[n, r] = win[n, int(rng.choice(src))]
    win = win - win.mean(-1, keepdim=True)
    return win / (win.std(-1, unbiased=False, keepdim=True) + 1e-10)


def annotate(model: FrameClassifier, records: np.ndarray, seed=0, batch: int = 256) -> np.ndarray:
    """(B, 3, L) records -> (B, L, 3) P, S and detection (1 - noise), from overlapping 3,001-sample windows averaged,
    as timesfm_picker.baselines.phasenet.annotate_proba."""
    ov, (b0, b1), stacking = phasenet_annotate_args()
    use_max = stacking == "max"
    rng = np.random.default_rng(seed)
    win_len = WINDOW
    dev = next(model.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(records, dtype=np.float32)).to(dev)
    n_batch, n_chan, n_in = x.shape
    if n_in < win_len:
        x = torch.nn.functional.pad(x, (0, win_len - n_in))
    n_samples = x.shape[-1]
    starts = list(range(0, n_samples - win_len + 1, win_len - ov))
    if starts[-1] != n_samples - win_len:
        starts.append(n_samples - win_len)
    win = torch.stack([x[:, :, s : s + win_len] for s in starts], 1).reshape(-1, n_chan, win_len)
    win = _preprocess(win, rng)
    outs = []
    with torch.inference_mode():
        for k in range(0, len(win), batch):
            outs.append(model(win[k : k + batch]).float().transpose(1, 2))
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
    return np.stack([acc[..., 0], acc[..., 1], 1 - acc[..., 2]], -1)
