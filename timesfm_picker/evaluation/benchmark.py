"""The three tasks of the SeisBench pick benchmark (Münchmeyer et al., 2022): event detection (AUC), P-versus-S
identification (MCC at the development-split threshold) and onset time (residuals).

Every model sees a window of its own input length around each published target window: PhaseNet and EQTransformer
SeisBench's SteeredWindow, TimesFM-Picker 60 s centered on the target (`centered_start`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef, precision_recall_curve, precision_recall_fscore_support, roc_auc_score

STEER_LEN = 6000  # TimesFM-Picker's benchmark window (samples)


def seisbench_start(s0: int, s1: int, n: int, win_len: int) -> int:
    """First sample of SeisBench's SteeredWindow of win_len samples around the target window [s0, s1) of an n-sample
    record."""
    if s1 - s0 > win_len:
        raise ValueError(f"target window of {s1 - s0} samples does not fit into {win_len}")
    if s1 - s0 == win_len:
        return max(0, s0)
    p0 = s0 - (win_len - (s1 - s0)) // 2
    if p0 + win_len > n:
        p0 = n - win_len
    return max(0, p0)


def centered_start(s0: int, s1: int, n: int, win_len: int) -> int:
    """First sample of a window of win_len samples centered on [s0, s1), clipped to the record."""
    return int(np.clip(round((s0 + s1) / 2 - win_len / 2), 0, max(0, n - win_len)))


def steered_windows(record: np.ndarray, rows: list[dict], win_len: int) -> tuple[np.ndarray, list[int]]:
    """(3, n) record and its target rows -> SeisBench's steered windows (len(rows), 3, win_len), zero-padded at the
    end, and their first samples (PhaseNet and EQTransformer)."""
    n = record.shape[-1]
    out, st = np.zeros((len(rows), record.shape[0], win_len), np.float32), []
    for k, r in enumerate(rows):
        a = seisbench_start(int(r["start_sample"]), int(r["end_sample"]), n, win_len)
        seg = record[:, a : a + win_len]
        out[k, :, : seg.shape[-1]] = seg
        st.append(a)
    return out, st


def window_scores(curves: np.ndarray, row: dict, start: int) -> dict:
    """curves (W, 3) = P, S and detection of one steered window that begins at record sample `start`; row = its
    target. Scores inside the target window, onsets in record samples (as pick-benchmark's predict_step)."""
    win_len = len(curves)
    a0 = min(win_len - 1, max(0, int(row["start_sample"]) - start))
    a1 = max(a0 + 1, min(win_len, int(row["end_sample"]) - start))
    seg = curves[a0:a1]
    return row | {
        "score_detection": float(seg[:, 2].max()),
        "score_p_or_s": float(seg[:, 0].max() / max(seg[:, 1].max(), 1e-12)),
        "p_sample_pred": int(seg[:, 0].argmax()) + a0 + start,
        "s_sample_pred": int(seg[:, 1].argmax()) + a0 + start,
    }


def task1(dev: pd.DataFrame, test: pd.DataFrame) -> dict:
    dev, test = dev.dropna(subset=["score_detection"]), test.dropna(subset=["score_detection"])
    yd, yt = dev["trace_type"] == "earthquake", test["trace_type"] == "earthquake"
    prec, rec, thr = precision_recall_curve(yd, dev["score_detection"])
    f1 = 2 * prec * rec / (prec + rec)
    i = int(np.nanargmax(f1))
    p, r, f, _ = precision_recall_fscore_support(yt, test["score_detection"] > thr[i], average="binary")
    return {
        "det_auc": roc_auc_score(yt, test["score_detection"]),
        "det_precision": p,
        "det_recall": r,
        "det_f1": f,
        "det_n": len(test),
    }


def task23(dev: pd.DataFrame, test: pd.DataFrame) -> dict:
    out = {}

    def nan(d):
        return d["p_sample_pred"].isna() & d["s_sample_pred"].isna() & d["score_p_or_s"].isna()

    dev, test = dev[~nan(dev)].copy(), test[~nan(test)].copy()
    for d in (dev, test):
        d["score_p_or_s"] = np.clip(d["score_p_or_s"].values, -1e100, 1e100)
        d["is_p"] = d["phase_label"] == "P"
    dr = dev[~np.isnan(dev["score_p_or_s"])]
    thrs = np.sort(dr["score_p_or_s"].values)
    thrs = thrs[np.linspace(0, len(thrs) - 1, 50, dtype=int)]
    mccs = [matthews_corrcoef(dr["is_p"], dr["score_p_or_s"] > t) for t in thrs]
    t = thrs[int(np.argmax(mccs))]
    out["phase_mcc"] = matthews_corrcoef(test["is_p"], test["score_p_or_s"] > t)
    for ph in ("P", "S"):
        x = test[test["phase_label"] == ph]
        diff = (x[f"{ph.lower()}_sample_pred"] - x["phase_onset"]) / x["sampling_rate"]
        diff = diff.dropna()
        out |= {
            f"{ph}_mean_s": diff.mean(),
            f"{ph}_rms_s": np.sqrt((diff**2).mean()),
            f"{ph}_mae_s": diff.abs().mean(),
            f"{ph}_n": len(diff),
            f"{ph}_lt0.1s": (diff.abs() < 0.1).mean(),
            f"{ph}_lt0.5s": (diff.abs() < 0.5).mean(),
        }
    return out


def score(frames: dict) -> dict:
    """frames[(split, task)]: the window_scores rows of one model -> the scores of tasks 1, 2 and 3."""
    r = {}
    if ("dev", "1") in frames and ("test", "1") in frames:
        r |= task1(frames[("dev", "1")], frames[("test", "1")])
    if ("dev", "23") in frames and ("test", "23") in frames:
        r |= task23(frames[("dev", "23")], frames[("test", "23")])
    return r
