"""From probability traces to picks: peaks above a threshold, at least `distance` samples apart."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def find_picks(curve: np.ndarray, floor: float, distance: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1-D probability trace -> (sample, probability, refined sample) of every peak >= floor. The refined sample is
    the vertex of the parabola through the peak and its neighbors (within +-0.5 samples)."""
    y = np.nan_to_num(np.asarray(curve, np.float32))
    smp, h = find_peaks(y, height=floor, distance=distance)
    y0, y2 = y[np.maximum(smp - 1, 0)], y[np.minimum(smp + 1, len(y) - 1)]
    den = y0 - 2 * y[smp] + y2
    dlt = np.clip(np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, -1.0), 0.0), -0.5, 0.5)
    return smp, h["peak_heights"].astype(np.float32), (smp + dlt).astype(np.float32)
