"""TimesFM-Picker: records in, P / S / noise probabilities and picks out.

from timesfm_picker import TimesFMPicker
picker = TimesFMPicker.from_pretrained("weights/TimesFM-Picker", trained_on="instance")
probs = picker.predict_proba(records)  # records: (B, 3, L) or (3, L), Z N E at 100 Hz
picks = picker.pick(records)           # list of {"phase", "sample", "probability"} per record
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from timesfm_picker.config import PickerConfig, default_batch
from timesfm_picker.model.features import Projection, extract
from timesfm_picker.model.head import PickingHead
from timesfm_picker.model.peaks import find_picks
from timesfm_picker.model.preprocess import average_shifted, prepare, shifted_span

logger = logging.getLogger(__name__)


def load_head(path: str | Path, device: str = "cuda") -> tuple[PickingHead, PickerConfig, dict]:
    """head_<dataset>.pt -> (head in eval mode, its config, its metadata such as thresholds)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    config = PickerConfig.from_dict(ck["config"])
    head = PickingHead(config)
    head.load_state_dict(ck["state_dict"])
    return head.to(device).eval(), config, ck.get("meta", {})


class TimesFMPicker:
    """TimesFM 3.0 (frozen), the PCA projection and a trained head: three-component records at 100 Hz in, P / S /
    noise probabilities and picks out."""

    MIN_LEN = 500  # samples (5 s)
    MAX_LEN = 12000  # samples (120 s): the longest records it was evaluated on; longer input needs windowing

    def __init__(
        self,
        projection: Projection | None,
        head: PickingHead,
        config: PickerConfig,
        meta: dict | None = None,
        device: str = "cuda",
    ):
        self.projection, self.head, self.config, self.device = projection, head, config, device
        self.meta = meta or {}

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, trained_on: str, device: str | None = None) -> TimesFMPicker:
        """The released model in model_dir: head_<trained_on>.pt with pca_<trained_on>.npz. device: 'cuda' if a GPU
        is found, else 'cpu'."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("no CUDA GPU found: pass device='cpu'")
        if device == "cpu":
            logger.warning(
                "running on the CPU: slow, and TimesFM's bfloat16 kernels differ between CPU and GPU, so results can "
                "differ slightly from the article's"
            )
        model_dir = Path(model_dir)
        head, config, meta = load_head(model_dir / f"head_{trained_on}.pt", device)
        proj = None
        if not config.raw:
            pca = model_dir / f"pca_{trained_on}.npz"
            if not pca.exists():
                raise FileNotFoundError(f"{pca} not found (see weights/README.md)")
            proj = Projection.load(pca, device)
        return cls(proj, head, config, meta, device)

    @property
    def thresholds(self) -> dict[str, float]:
        """Decision thresholds chosen on the development split of the training dataset (0.5 s tolerance)."""
        return dict(self.meta.get("thresholds", {"P": 0.5, "S": 0.5}))

    def predict_proba(self, records: np.ndarray, batch_size: int | None = None) -> np.ndarray:
        """(B, 3, L) or (3, L) raw records (equal length within a call) -> (B, L, 3) or (L, 3) probabilities of
        P, S and noise for every sample. The first L % 32 samples do not fill a patch; those that the shifted copy
        (`shift_eval`) does not cover either are reported as noise."""
        x = np.asarray(records, np.float32)
        single = x.ndim == 2
        x = x[None] if single else x
        if x.ndim != 3 or x.shape[1] != 3:
            raise ValueError(f"records must be (3, L) or (B, 3, L) with components Z, N, E; got shape {x.shape}")
        n_samples = x.shape[-1]
        if n_samples < self.MIN_LEN:
            raise ValueError(f"records of {n_samples} samples: at least {self.MIN_LEN} (5 s) are needed")
        if n_samples > self.MAX_LEN:
            raise ValueError(
                f"records of {n_samples} samples: TimesFM-Picker was trained on 60 s and evaluated on records of "
                f"at most {self.MAX_LEN} samples (120 s). Cut longer data, e.g. continuous streams, into "
                "windows of at most 120 s first; how to combine overlapping windows has not been "
                "evaluated."
            )
        bs = batch_size or default_batch(n_samples)
        out = np.zeros((len(x), n_samples, 3), np.float32)
        out[:, :, 2] = 1.0
        for a in range(0, len(x), bs):
            chunk = x[a : a + bs]
            pr, r = self._proba(chunk)
            part = out[a : a + len(chunk)]
            part[:, r:] = pr
            if self.config.shift_eval:
                s1, e1 = shifted_span(r, n_samples, self.config.shift_eval)
                average_shifted(part, self._proba(chunk[:, :, s1:e1])[0], r, s1)
        return out[0] if single else out

    def _proba(self, records: np.ndarray) -> tuple[np.ndarray, int]:
        """(B, 3, L) records of equal length -> (softmax (B, L - r, 3), r samples dropped at the start)."""
        prep = [prepare(w) for w in records]
        amp = torch.from_numpy(np.stack([p[1] for p in prep])).to(self.device)
        f = extract(np.stack([p[0] for p in prep]), self.projection, self.config, self.device)
        with torch.inference_mode():
            return torch.softmax(self.head(f, amp).float(), -1).cpu().numpy(), prep[0][2]

    def pick(
        self,
        records: np.ndarray,
        thresholds: dict[str, float] | None = None,
        refine: bool = False,
        batch_size: int | None = None,
    ) -> list[list[dict]]:
        """Picks per record: peaks of the P and S probability traces above the threshold of each phase, at least
        `config.peak_distance` samples apart. refine=True reports sub-sample peak positions."""
        thr = self.thresholds | (thresholds or {})
        probs = self.predict_proba(records, batch_size)
        probs = probs[None] if probs.ndim == 2 else probs
        out = []
        for pr in probs:
            picks = []
            for k, phase in ((0, "P"), (1, "S")):
                smp, h, ref = find_picks(pr[:, k], max(thr[phase], self.config.peak_floor), self.config.peak_distance)
                picks += [
                    {"phase": phase, "sample": float(f) if refine else int(s), "probability": float(p)}
                    for s, p, f in zip(smp, h, ref)
                ]
            out.append(sorted(picks, key=lambda q: q["sample"]))
        return out
