"""Model size and inference speed on one GPU.

Timed: the network only (input copy to the GPU, TimesFM passes, PCA and head; the forward pass for PhaseNet and
EQTransformer), on random input, as the mean of REPS calls after one warm-up call. Each model gets its own window
length. "x real time" = seconds of three-component data per second of compute.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from timesfm_picker.model.features import extract, load_timesfm
from timesfm_picker.model.head import PickingHead

REPS = 5


def timeit(fn, reps: int = REPS) -> float:
    fn()  # warm-up
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / reps


def run(projection, config) -> dict:
    """projection: features.Projection of the model; config: its PickerConfig. -> {"gpu", "params", "timing"}."""
    import seisbench.models as sbm

    tfm = load_timesfm("cuda")
    head = PickingHead(config).cuda().eval()
    res = {
        "gpu": torch.cuda.get_device_name(),
        "params": {
            "TimesFM 3.0 (frozen)": sum(p.numel() for p in tfm.parameters()),
            "head (trained)": sum(p.numel() for p in head.parameters()),
        },
    }
    rows = []

    def timed(model: str, n_samples: int, bs: int, fn) -> None:
        """fn(b): one call on a batch of b windows of n_samples samples."""
        tb, t1 = timeit(lambda: fn(bs)), timeit(lambda: fn(1))
        rows.append(
            {
                "model": model,
                "window_s": n_samples / 100,
                "batch": bs,
                "s_per_batch": tb,
                "x_real_time": bs * n_samples / 100 / tb,
                "latency_1_window_s": t1,
            }
        )

    k = config.shift_eval
    for n_samples, bs in ((5984, 16), (12000, 8)):
        x = np.random.default_rng(0).standard_normal((bs, 3, n_samples)).astype(np.float32)
        amp = torch.zeros(bs, n_samples // 32, config.n_amplitude, device="cuda")
        x2 = np.ascontiguousarray(x[:, :, k : k + n_samples - 32])  # the shifted pass: one patch shorter
        amp2 = torch.zeros(bs, n_samples // 32 - 1, config.n_amplitude, device="cuda")

        def picker(b, shifted=True):
            with torch.inference_mode():
                head(extract(x[:b], projection, config), amp[:b])
                if shifted:
                    head(extract(x2[:b], projection, config), amp2[:b])

        if k:
            timed("TimesFM-Picker", n_samples, bs, picker)
        timed("TimesFM-Picker (1x)" if k else "TimesFM-Picker", n_samples, bs, lambda b: picker(b, shifted=False))
    with torch.inference_mode():
        for name, m, n_samples in (
            ("PhaseNet", sbm.PhaseNet.from_pretrained("stead"), 3001),
            ("EQTransformer", sbm.EQTransformer.from_pretrained("stead"), 6000),
        ):
            m = m.cuda().eval()
            res["params"][name] = sum(p.numel() for p in m.parameters())
            x = torch.randn(256, 3, n_samples, device="cuda")
            timed(name, n_samples, 256, lambda b: m(x[:b]))
    res["timing"] = rows
    return res
