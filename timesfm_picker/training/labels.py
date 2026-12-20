"""Training targets (three probability traces per record, as in SeisBench's PhaseNet) and the losses."""

from __future__ import annotations

import numpy as np
import torch


def soft_labels(p: np.ndarray, s: np.ndarray, length: int, sigma: float) -> np.ndarray:
    """(3, length) P / S / noise: a Gaussian of standard deviation `sigma` samples at every P and S onset (maximum
    where they overlap), noise = max(0, 1 - P - S). NaN onsets are ignored."""
    t = np.arange(length)
    y = np.zeros((3, length), np.float32)
    for k, onsets in ((0, np.asarray(p, float)), (1, np.asarray(s, float))):
        for v in onsets[np.isfinite(onsets)]:
            y[k] = np.maximum(y[k], np.exp(-0.5 * ((t - v) / sigma) ** 2))
    y[2] = np.clip(1.0 - y[0] - y[1], 0.0, 1.0)
    return y


def vector_cross_entropy(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """The loss of SeisBench's PhaseNet training and of SeisLM's picking recipe, on probabilities (B, classes,
    samples): mean over samples, sum over classes, mean over the batch."""
    return -((y_true * torch.log(y_pred + 1e-5)).mean(-1).sum(-1)).mean()


def soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean over samples of -sum_c y_c log softmax(logits)_c; logits and target (B, T, 3)."""
    return -(target * torch.log_softmax(logits, -1)).sum(-1).mean()
