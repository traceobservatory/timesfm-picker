"""TimesFM 3.0 features: hidden states of selected layers of a forward and a time-reversed pass, projected by a
per-layer PCA.

TimesFM is causal: the forward pass sees the signal up to each patch, the reversed pass the signal after it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from timesfm3 import ModelConfig, TimesFM3Evaluator

from timesfm_picker.config import PATCH, PickerConfig

_TIMESFM = {}
# Hugging Face revision of google/timesfm-3.0-pytorch used for every run of the article
TIMESFM_REVISION = "43046b85ec22d584a13f8098c2ed39c889e129c2"


def load_timesfm(device: str = "cuda", weights: str = "pretrained") -> torch.nn.Module:
    """The TimesFM 3.0 model (weights of TIMESFM_REVISION, downloaded by the timesfm package on first use), in eval
    mode. weights="random": the same network with every weight re-initialized (pretraining control, see `randomize`)."""
    if (device, weights) not in _TIMESFM:
        m = TimesFM3Evaluator(ModelConfig(device=device, revision=TIMESFM_REVISION)).model.eval()
        if any(m is v for v in _TIMESFM.values()):
            raise RuntimeError("timesfm3 returned a shared model instance")
        _TIMESFM[(device, weights)] = randomize(m) if weights == "random" else m
    return _TIMESFM[(device, weights)]


def randomize(m: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    """Re-initialize every weight of TimesFM in place (as the pretraining control of the article): each module's
    own reset_parameters with torch.manual_seed(seed); tensors without one get the default initialization by shape
    (matrices: Kaiming uniform; vectors: zero, unless they are constant such as an all-ones scale)."""
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    torch.manual_seed(seed)
    for mod in m.modules():
        if hasattr(mod, "reset_parameters") and mod is not m:
            mod.reset_parameters()
    same = [n for n, p in m.named_parameters() if torch.equal(p.detach(), before[n])]
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n in same:
                if p.dim() >= 2:
                    torch.nn.init.kaiming_uniform_(p, a=5**0.5)
                elif not torch.all(before[n] == before[n].flatten()[0]):
                    p.zero_()
    still = [
        n
        for n, p in m.named_parameters()
        if torch.equal(p.detach(), before[n]) and not torch.all(before[n] == before[n].flatten()[0])
    ]
    if still:
        raise RuntimeError(f"still pretrained after randomize: {still}")
    return m.eval()


def hidden_states(
    x: np.ndarray, layers: dict[str, list[int]], device: str = "cuda", weights: str = "pretrained"
) -> dict[str, torch.Tensor]:
    """x (B, 3, L) scaled records with L % 32 == 0 -> {"f5": (B, 3, n, 1280), ...} for the requested 1-based layers of
    the forward ('f') and reversed ('r') pass; reversed-pass states are flipped back to forward time order. Z, N and E
    enter TimesFM as one multivariate series."""
    model = load_timesfm(device, weights)
    n_layers = len(model.transformer_stack.layers)
    n = x.shape[-1] // PATCH
    wanted = {i - 1 for d in layers.values() for i in d if i < n_layers}  # the last layer comes from decode()
    caps: dict[int, torch.Tensor] = {}
    hooks = [
        model.transformer_stack.layers[i].register_forward_hook(lambda mod, inp, out, i=i: caps.__setitem__(i, out[0]))
        for i in sorted(wanted)
    ]
    out = {}
    try:
        with torch.inference_mode():
            for direction, want in layers.items():
                if not want:
                    continue
                caps.clear()
                arr = x if direction == "f" else x[..., ::-1]
                t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)
                mask = torch.zeros(t.shape[0], t.shape[-1], dtype=torch.bool, device=device)
                with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
                    _, aux = model.decode(target=t, horizon=PATCH, mask=mask, return_aux_outputs=True)
                last = aux["__call__:transformer_output"]
                for k in want:
                    h = (last if k == n_layers else caps[k - 1])[:, :, :n]
                    out[f"{direction}{k}"] = h if direction == "f" else torch.flip(h, dims=[2])
    finally:
        for h in hooks:
            h.remove()
    return out


class Projection:
    """Per-layer PCA: mean (S, 1280) and components (S, 1280, K) for the feature sets in `sets` order."""

    def __init__(self, sets: list[str], mean: np.ndarray, comps: np.ndarray, device: str = "cuda"):
        self.sets = list(sets)
        if not (mean.ndim == 2 and mean.shape[0] == len(self.sets) and comps.shape[:2] == mean.shape):
            raise RuntimeError(f"bad projection shapes: sets={len(self.sets)}, mean={mean.shape}, comps={comps.shape}")
        self.mean = torch.from_numpy(np.asarray(mean, np.float32)).to(device)
        self.comps = torch.from_numpy(np.asarray(comps, np.float32)).to(device)

    @classmethod
    def load(cls, path: str | Path, device: str = "cuda") -> Projection:
        """A projection saved by `save` (pca_<dataset>.npz)."""
        z = np.load(path, allow_pickle=False)
        return cls([str(s) for s in z["sets"]], z["mean"], z["comps"], device)

    def save(self, path: str | Path, **extra) -> None:
        """Write sets, mean and comps to an .npz file, with any extra arrays (e.g. the records it was fitted on)."""
        np.savez(path, sets=np.array(self.sets), mean=self.mean.cpu().numpy(), comps=self.comps.cpu().numpy(), **extra)

    def __call__(self, states: dict[str, torch.Tensor], order: list[str]) -> torch.Tensor:
        """{set: (B, 3, n, 1280)} -> (B, 3, n, len(order) * K) float16, columns in `order`."""
        with torch.inference_mode():
            parts = [
                (states[s].float() - self.mean[self.sets.index(s)]) @ self.comps[self.sets.index(s)] for s in order
            ]
            return torch.cat(parts, dim=-1).to(torch.float16)


def extract(
    x: np.ndarray, projection: Projection | None, config: PickerConfig = PickerConfig(), device: str = "cuda"
) -> torch.Tensor:
    """(B, 3, L) scaled records -> features on `device`: (B, 3, L / 32, config.in_features) float16, or for the raw
    control the records cut into patches, (B, 3, L / 32, 32) float32."""
    if config.raw:
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
        return t.reshape(t.shape[0], t.shape[1], -1, PATCH)
    layers = {"f": config.layers("f"), "r": config.layers("r")}
    return projection(hidden_states(x, layers, device, config.timesfm_weights), config.feature_sets)


def fit_pca(samples: dict[str, np.ndarray], k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """{set: (N, 1280) hidden states} -> mean (S, 1280), components (S, 1280, k), explained variance (S,);
    eigen-decomposition of the covariance in float64, components ordered by decreasing variance."""
    means, comps, evr = [], [], []
    for v in samples.values():
        v = torch.from_numpy(np.asarray(v, np.float64))
        mu = v.mean(0)
        e, vectors = torch.linalg.eigh(torch.cov((v - mu).T))
        e, vectors = e.flip(0), vectors.flip(1)
        means.append(mu.float().numpy())
        comps.append(vectors[:, :k].float().numpy())
        evr.append(float(e[:k].sum() / e.sum()))
    return np.stack(means), np.stack(comps), np.array(evr)
