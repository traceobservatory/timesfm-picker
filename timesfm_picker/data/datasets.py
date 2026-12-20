"""SeisBench datasets, the published targets of the pick benchmark (Münchmeyer et al., 2022) and the record shards
the pipeline reads.

A shard is an .npz file of up to 2,000 records: trace_name, waves (N, 3, L), p and s (N, 4) onsets in samples
(NaN-padded) and, for training shards, is_val. Training records are 60 s long; evaluation shards hold every record of
the published development and test targets.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from timesfm_picker.config import SHARD

logger = logging.getLogger(__name__)

TARGETS_URL = "https://hifis-storage.desy.de:2880/Helmholtz/HelmholtzAI/SeisBench/auxiliary/pick-benchmark/targets"
SEISBENCH_NAMES = {"stead": "STEAD", "instance": "InstanceCountsCombined"}
RECORD_LEN = {"stead": 6000, "instance": 12000}  # samples at 100 Hz (crop / zero-pad)
TRAIN_LEN = 6000
MAX_PICKS = 4
DISTANCE_COLUMN = {"stead": "source_distance_km", "instance": "path_ep_distance_km"}
CROP_SEED = 1234
# every metadata column that counts as P or S (pick-benchmark phase_dict)
PHASE_DICT = {
    "trace_p_arrival_sample": "P",
    "trace_pP_arrival_sample": "P",
    "trace_P_arrival_sample": "P",
    "trace_P1_arrival_sample": "P",
    "trace_Pg_arrival_sample": "P",
    "trace_Pn_arrival_sample": "P",
    "trace_PmP_arrival_sample": "P",
    "trace_pwP_arrival_sample": "P",
    "trace_pwPm_arrival_sample": "P",
    "trace_s_arrival_sample": "S",
    "trace_S_arrival_sample": "S",
    "trace_S1_arrival_sample": "S",
    "trace_Sg_arrival_sample": "S",
    "trace_SmS_arrival_sample": "S",
    "trace_Sn_arrival_sample": "S",
}


def load_dataset(name: str):
    """The benchmark's dataset at 100 Hz, components ZNE, with unique trace names for INSTANCE noise records."""
    import seisbench.data as sbd

    ds = getattr(sbd, SEISBENCH_NAMES[name])(sampling_rate=100, component_order="ZNE", dimension_order="NCW")
    return fix_names(name, ds)


def fix_names(name: str, d):
    """INSTANCE noise records share names with event records; as in pick-benchmark, the noise part (the last member
    dataset) gets a 'noise_' prefix. Apply to every (split of a) dataset that is used."""
    if name == "instance":
        n_noise = len(d.datasets[-1])
        vals = d._metadata["trace_name"].to_numpy(copy=True)
        if not str(vals[-1]).startswith("noise_"):
            vals[-n_noise:] = ["noise_" + x for x in vals[-n_noise:]]
            d._metadata["trace_name"] = vals
        if hasattr(d, "_build_trace_name_to_idx_dict"):
            d._build_trace_name_to_idx_dict()
    return d


def picks_of(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """All P and S onsets of a metadata row in samples at 100 Hz, NaN-padded to MAX_PICKS. SeisBench stores arrival
    samples at the record's native rate, so they are rescaled."""
    rate = (
        100.0 / float(row["trace_sampling_rate_hz"])
        if "trace_sampling_rate_hz" in row and pd.notna(row["trace_sampling_rate_hz"])
        else 1.0
    )
    p, s = [], []
    for col, ph in PHASE_DICT.items():
        if col in row and pd.notna(row[col]):
            (p if ph == "P" else s).append(float(row[col]) * rate)
    out = np.full((2, MAX_PICKS), np.nan)
    out[0, : len(p[:MAX_PICKS])] = sorted(p)[:MAX_PICKS]
    out[1, : len(s[:MAX_PICKS])] = sorted(s)[:MAX_PICKS]
    return out[0], out[1]


def fix_len(w: np.ndarray, n: int) -> np.ndarray:
    return w[..., :n] if w.shape[-1] >= n else np.pad(w, ((0, 0), (0, n - w.shape[-1])))


def snr_db(md: pd.DataFrame) -> np.ndarray:
    """Mean SNR (dB) over the components, from the dataset metadata: STEAD stores '[e n z]' strings in snr_db,
    INSTANCE one numeric column per component (trace_E/N/Z_snr_db)."""
    cols = [c for c in md.columns if "snr_db" in c]
    if not cols:
        return np.full(len(md), np.nan)
    vals = []
    for c in cols:
        if not pd.api.types.is_numeric_dtype(md[c]):
            v = md[c].astype(str).str.strip("[]").str.split(expand=True).apply(pd.to_numeric, errors="coerce")
            vals.append(v.to_numpy(float))
        else:
            vals.append(md[[c]].to_numpy(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # records without any SNR value -> NaN
        return np.nanmean(np.concatenate(vals, 1), 1)


def record_metadata(name: str, md: pd.DataFrame) -> pd.DataFrame:
    """trace_name, magnitude, epicentral distance (km), SNR (dB) and channel type (INSTANCE: HH, EH, HN, ...) of every
    record, as the article's analyses by SNR, magnitude, distance and channel use them (SeisBench metadata; NaN where
    missing)."""
    dist = DISTANCE_COLUMN[name]
    return pd.DataFrame(
        {
            "trace_name": md["trace_name"].astype(str).to_numpy(),
            "magnitude": md["source_magnitude"].to_numpy() if "source_magnitude" in md else np.nan,
            "distance_km": md[dist].to_numpy() if dist in md else np.nan,
            "snr_db": snr_db(md),
            "channel": md["station_channels"].astype(str).str[:2].to_numpy() if "station_channels" in md else "",
        }
    ).drop_duplicates("trace_name")


def _instance_border(t: pd.DataFrame) -> int | None:
    """pick-benchmark: the first row where the bucket number stops increasing starts the noise rows."""
    last = 0
    for i, b in enumerate(t["trace_name"].apply(lambda x: int(x.split("$")[0][6:]))):
        if b < last:
            return i
        last = b
    return None


def targets(name: str, task: str, cache_dir: str | Path) -> pd.DataFrame:
    """Published targets for task '1' (detection, 30 s windows) or '23' (phase and onset, 10 s windows), development
    and test rows, INSTANCE noise names fixed per split."""
    f = Path(cache_dir) / name / f"task{task}_published.csv"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{TARGETS_URL}/{name}/task{task}.csv", f)
    t = pd.read_csv(f)
    t = t[t["trace_split"].isin(["dev", "test"])].copy()
    if name == "instance" and task == "1":
        parts = []
        for split in ("dev", "test"):
            s = t[t["trace_split"] == split].copy()
            b = _instance_border(s)
            if b is not None:
                s.iloc[b:, s.columns.get_loc("trace_name")] = "noise_" + s["trace_name"].iloc[b:]
            parts.append(s)
        t = pd.concat(parts)
    return t


def select_training(meta: pd.DataFrame, n_train: int | None, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """A random subset of n_train training-split records in random order; the first 10% are validation records."""
    rng = np.random.default_rng(seed)
    tr = meta[meta["split"] == "train"]
    if n_train and n_train < len(tr):
        tr = tr.iloc[np.sort(rng.choice(len(tr), n_train, replace=False))]
    tr = tr.iloc[rng.permutation(len(tr))]
    is_val = np.zeros(len(tr), bool)
    is_val[: len(tr) // 10] = True
    return tr, is_val


def crop_train(w: np.ndarray, p: np.ndarray, s: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A TRAIN_LEN crop containing the first arrival at a random position (5-55 s), or a random crop of a noise
    record; onsets shifted accordingly (NaN outside the crop)."""
    n_samples = w.shape[-1]
    if n_samples <= TRAIN_LEN:
        return fix_len(w, TRAIN_LEN), p, s
    both = np.concatenate([p, s])
    first = np.nanmin(both) if np.isfinite(both).any() else None
    if first is None:
        a = int(rng.integers(0, n_samples - TRAIN_LEN + 1))
    else:
        lo, hi = max(0, int(first) - (TRAIN_LEN - 500)), min(int(first) - 500, n_samples - TRAIN_LEN)
        if hi >= lo:
            a = int(rng.integers(lo, hi + 1))
        else:
            a = int(np.clip(first - TRAIN_LEN // 2, 0, n_samples - TRAIN_LEN))

    def shift(x):
        return np.where((x - a >= 0) & (x - a < TRAIN_LEN), x - a, np.nan)

    return w[:, a : a + TRAIN_LEN], shift(p), shift(s)


def random_crop(w: np.ndarray, p: np.ndarray, s: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A training record that starts at a random sample, with at least 2 s before its first arrival (noise records:
    within the first 10 s), zero-padded at the end. Onsets are shifted accordingly."""
    n_samples = w.shape[-1]
    both = np.concatenate([p, s])
    both = both[np.isfinite(both)]
    hi = int(both.min()) - 200 if len(both) else 1000
    a = int(rng.integers(0, max(0, hi) + 1))

    def shift(x):
        return np.where((x - a >= 0) & (x - a < n_samples), x - a, np.nan)

    return fix_len(w[:, a:], n_samples), shift(p), shift(s)


def write_shards(
    name: str,
    kind: str,
    ds,
    rows: pd.DataFrame,
    run_dir: Path,
    extra: dict[str, np.ndarray] | None = None,
    rng=None,
) -> int:
    """Write the rows (metadata with a 'pos' column) as shards data/<name>/<kind>/<kind>_NNN.npz of the run directory;
    existing shards are skipped. Returns the number of shards."""
    rec_len = RECORD_LEN[name]
    out = run_dir / "data" / name / kind
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for i in range(0, len(rows), SHARD):
        part = rows.iloc[i : i + SHARD]
        shard = out / f"{kind}_{i // SHARD:03d}.npz"
        n += 1
        rng_state = out / f"rng_{i // SHARD:03d}.json"  # the generator after this shard, to resume a stopped run
        if shard.exists():
            if rng is not None:
                if rng_state.exists():
                    rng.bit_generator.state = json.loads(rng_state.read_text())
                else:
                    logger.info("%s has no %s: later crops differ from an uninterrupted run", shard, rng_state.name)
            continue
        t0 = time.time()
        ws, ps, ss = [], [], []
        for (_, r), j in zip(part.iterrows(), part["pos"]):
            w = ds.get_waveforms(int(j)).astype(np.float32)
            p, s = picks_of(r)
            w, p, s = crop_train(w, p, s, rng) if kind == "train" else (fix_len(w, rec_len), p, s)
            ws.append(w)
            ps.append(p)
            ss.append(s)
        arrays = {
            "trace_name": part["trace_name"].to_numpy(str),
            "waves": np.stack(ws),
            "p": np.stack(ps),
            "s": np.stack(ss),
        } | {k: v[i : i + SHARD] for k, v in (extra or {}).items()}
        tmp = shard.with_name(shard.name + ".part")  # written whole, then renamed
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        tmp.replace(shard)
        if rng is not None:
            rng_state.write_text(json.dumps(rng.bit_generator.state))
        logger.info("%s %s shard %s: %s records, %.0f s", name, kind, i // SHARD, len(part), time.time() - t0)
    return n


def prepare(name: str, run_dir: Path, n_train: int = 50000, seed: int = 42) -> dict:
    """SeisBench dataset -> targets, training subset (names + shards), evaluation shards and the metadata of the
    evaluation records, under data/<name>/ of the run directory."""
    ds = load_dataset(name)
    md = ds.metadata.copy()
    md["pos"] = np.arange(len(md))
    out = run_dir / "data" / name
    (out / "targets").mkdir(parents=True, exist_ok=True)
    t1, t23 = targets(name, "1", run_dir / "downloads"), targets(name, "23", run_dir / "downloads")
    for t, task in ((t1, "1"), (t23, "23")):
        t.to_csv(out / "targets" / f"task{task}.csv", index=False)
    idx = {n: i for i, n in enumerate(ds.metadata["trace_name"].values)}
    need = pd.unique(pd.concat([t1["trace_name"], t23["trace_name"]]))
    ev = md.iloc[sorted(idx[n] for n in need if n in idx)]
    tr, is_val = select_training(md, n_train, seed)
    (out / "train_trace_names.txt").write_text("\n".join(tr["trace_name"]) + "\n")
    n_tr = write_shards(name, "train", ds, tr, run_dir, {"is_val": is_val}, np.random.default_rng(seed + 1))
    n_ev = write_shards(name, "eval", ds, ev, run_dir)
    record_metadata(name, ev).to_csv(out / "eval_metadata.csv", index=False)
    info = {
        "train_records": len(tr),
        "validation_records": int(is_val.sum()),
        "train_shards": n_tr,
        "eval_records": len(ev),
        "eval_shards": n_ev,
        "targets_not_found": int(sum(n not in idx for n in need)),
    }
    if info["targets_not_found"]:
        logger.warning(
            "%s: %s published target records are not in the dataset; the score step refuses to run unless "
            "RunSpec.allow_missing_targets is set",
            name,
            info["targets_not_found"],
        )
    (out / "PREPARED.json").write_text(json.dumps(info))
    return info
