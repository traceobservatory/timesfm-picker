"""Input preparation: trimming to whole patches, scaling, and the per-patch amplitude input.

Records are three-component (Z, N, E), sampled at 100 Hz, and used without any frequency filter.
"""

from __future__ import annotations

import warnings

import numpy as np

from timesfm_picker.config import PATCH, SAMPLING_RATE


def trim(w: np.ndarray) -> tuple[np.ndarray, int]:
    """Drop the first L % 32 samples so that the record divides into whole patches; returns (trimmed, dropped)."""
    r = w.shape[-1] % PATCH
    return w[..., r:], r


def demean(w: np.ndarray) -> np.ndarray:
    """Subtract the mean of the first second of each component (causal with respect to any later onset)."""
    n = int(SAMPLING_RATE)
    return (w - w[:, :n].mean(axis=1, keepdims=True)).astype(np.float32)


def scale(w: np.ndarray) -> np.ndarray:
    """The TimesFM input: demeaned, each component divided by the standard deviation of its first 2 s."""
    y = demean(w)
    sd = y[:, : int(2 * SAMPLING_RATE)].std(axis=1, keepdims=True)
    if (sd == 0).any():  # e.g. a gap filled with zeros at the start: the input would be scaled by 1e12
        warnings.warn("a component is constant over its first 2 s; its scaled input is meaningless", stacklevel=2)
    return y / (sd + 1e-12)


def amplitude(w: np.ndarray) -> np.ndarray:
    """(3, L) record with L % 32 == 0 -> (L / 32, 4) amplitude input: log10 mean energy of Z, N and E per patch
    relative to the loudest patch of the record (one scale for all components), and log10 of vertical over mean
    horizontal energy; clipped to +-12 and divided by 4."""
    y = demean(w)
    e = np.log10((y.reshape(3, -1, PATCH).astype(np.float64) ** 2).mean(-1) + 1e-30)
    e = e - e.max()
    h = np.log10((10 ** e[1] + 10 ** e[2]) / 2 + 1e-30)
    out = np.stack([e[0], e[1], e[2], e[0] - h], -1)
    return (np.clip(out, -12, 12) / 4).astype(np.float32)


def prepare(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Raw (3, L) record -> (scaled TimesFM input (3, L'), amplitude input (L'/32, 4), samples dropped at the start)."""
    t, r = trim(np.asarray(w))
    return scale(t), amplitude(t), r


def shifted_span(r: int, n_samples: int, k: int) -> tuple[int, int]:
    """Test-time shift averaging: the samples [s1, e1) of a record of n_samples whose patches are shifted by k samples
    (0 < k < 32) against those of the unshifted pass, which starts at sample r."""
    if not (0 < k < PATCH):
        raise ValueError(f"shift_eval must be in (0, {PATCH}), got {k}")
    s1, e1 = (r - k, n_samples - k) if r >= k else (r + k, n_samples - (PATCH - k))
    if not ((e1 - s1) % PATCH == 0 and e1 > s1):
        raise ValueError(f"record of {n_samples} samples is too short for shift averaging")
    return s1, e1


def average_shifted(out: np.ndarray, shifted: np.ndarray, r: int, s1: int) -> None:
    """In place: out (B, L, C), predicted from sample r on, averaged with the shifted pass (B, n, C), which covers the
    samples [s1, s1 + n); samples that only the shifted pass covers take its values."""
    a, b = max(r, s1), min(out.shape[1], s1 + shifted.shape[1])
    out[:, a:b] = 0.5 * (out[:, a:b] + shifted[:, a - s1 : b - s1])
    if s1 < r:
        out[:, s1:r] = shifted[:, : r - s1]
