"""Command line.

  timesfm-picker pick MODEL_DIR RECORD... [--trained-on instance] [--out picks.csv] [--device cuda]
      pick P and S in records
  timesfm-picker jobs --run-dir DIR [--spec spec.json] [--deps]
      list the run's jobs
  timesfm-picker run --run-dir DIR [--spec spec.json]
      run every job not yet done
  timesfm-picker step JOB --run-dir DIR [--spec spec.json]
      run one job
  timesfm-picker tables SCORES_DIR
      print the article's numbers (Markdown)

Records for `pick`: .npy / .npz arrays (3, L) or (B, 3, L), components Z, N, E at 100 Hz, or a file ObsPy reads
(one three-component station), at most 120 s long. The heavier modules are imported inside the commands, so `pick`
and `tables` work without the "reproduce" extra.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _read(path: str) -> tuple[np.ndarray, float | None]:
    """-> ((B, 3, L) float32 at 100 Hz, start time as POSIX seconds or None)."""
    p = Path(path)
    if p.suffix in (".npy", ".npz"):
        a = np.load(p)
        a = a[a.files[0]] if p.suffix == ".npz" else a
        a = np.asarray(a, np.float32)
        return (a[None] if a.ndim == 2 else a), None
    import obspy

    st = obspy.read(str(p))
    groups = {(t.stats.network, t.stats.station, t.stats.location, t.stats.channel[:-1]) for t in st}
    if len(groups) != 1:
        raise SystemExit(
            f"{path}: expected one station and one channel family (e.g. HH?), found "
            f"{sorted('.'.join(g) + '?' for g in groups)}; split the file first"
        )
    st.merge(fill_value=0)  # gaps become zeros; a gap in the first 2 s breaks the input scaling
    st.detrend("demean")
    for tr in st:
        if tr.stats.sampling_rate != 100.0:
            # FFT-based (not causal; ObsPy also tapers the spectrum): resample causally beforehand if that matters
            tr.resample(100.0)
    comp = {}
    for tr in st:
        c = tr.stats.channel[-1].upper()
        if c in "123":
            logger.warning(
                "%s: channel %s taken as %s (orientation not checked)", path, tr.stats.channel, "NEZ"["123".index(c)]
            )
        comp[{"1": "N", "2": "E", "3": "Z"}.get(c, c)] = tr
    if not {"Z", "N", "E"} <= set(comp):
        raise SystemExit(f"{path}: need Z, N and E (or 3, 1, 2) components, found {sorted(comp)}")
    t0 = max(comp[c].stats.starttime for c in "ZNE")
    t1 = min(comp[c].stats.endtime for c in "ZNE")
    parts = [comp[c].slice(t0, t1) for c in "ZNE"]
    if max(abs(q.stats.starttime - t0) for q in parts) > 0.005:
        raise SystemExit(f"{path}: the components are not on a common 100 Hz sample grid; align them first")
    n = min([int((t1 - t0) * 100) + 1] + [len(q.data) for q in parts])
    x = np.stack([q.data[:n] for q in parts]).astype(np.float32)
    return x[None], float(t0.timestamp)


def cmd_pick(a):
    from timesfm_picker.model.picker import TimesFMPicker

    picker = TimesFMPicker.from_pretrained(a.model_dir, a.trained_on, device=a.device)
    rows = []
    for f in a.records:
        x, t0 = _read(f)
        for b, picks in enumerate(picker.pick(x, refine=True)):
            for q in picks:
                rows.append(
                    {
                        "record": f if len(x) == 1 else f"{f}[{b}]",
                        "phase": q["phase"],
                        "sample": q["sample"],
                        "probability": round(q["probability"], 4),
                    }
                    | ({"time": pd.Timestamp(t0 + q["sample"] / 100.0, unit="s").isoformat()} if t0 is not None else {})
                )
    df = pd.DataFrame(rows)
    if a.out:
        df.to_csv(a.out, index=False)
    print(df.to_string(index=False) if len(df) else "no picks")


def _run(a):
    """-> (RunSpec, run directory). The settings are --spec, else <run dir>/spec.json, else the article's run;
    they are written to <run dir>/spec.json on first use, so every later job of the run uses the same ones."""
    from timesfm_picker.pipeline.spec import RunSpec

    run_dir = Path(a.run_dir).expanduser()
    stored = run_dir / "spec.json"
    if a.spec:
        spec = RunSpec.from_json(Path(a.spec).read_text())
    elif stored.exists():
        spec = RunSpec.from_json(stored.read_text())
    else:
        spec = RunSpec()
    if not stored.exists():
        run_dir.mkdir(parents=True, exist_ok=True)
        stored.write_text(spec.to_json())
    elif RunSpec.from_json(stored.read_text()) != spec:
        raise SystemExit(f"{stored} holds other settings than --spec: use a new run directory")
    return spec, run_dir


def cmd_jobs(a):
    from timesfm_picker.pipeline.graph import jobs

    for job in jobs(*_run(a)):
        print(job.name, " ".join(job.deps) if a.deps else "")


def cmd_run(a):
    from timesfm_picker.pipeline.graph import run_all

    run_all(*_run(a))


def cmd_step(a):
    from timesfm_picker.pipeline.graph import run

    spec, run_dir = _run(a)
    run(a.job, spec, run_dir)
    (run_dir / "done").mkdir(exist_ok=True)
    (run_dir / "done" / a.job).touch()  # `timesfm-picker run` skips it


def cmd_tables(a):
    from timesfm_picker.analysis.tables import tables

    print(tables(a.scores))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="timesfm-picker", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick", help="pick P and S phases in records")
    p.add_argument("model_dir")
    p.add_argument("records", nargs="+")
    p.add_argument("--trained-on", default="instance", help="head to use (training dataset)")
    p.add_argument("--out")
    p.add_argument("--device", help="cuda or cpu (default: cuda if a GPU is found)")
    p.set_defaults(fn=cmd_pick)
    for name, fn, hlp in (
        ("jobs", cmd_jobs, "list the pipeline's jobs, dependencies first"),
        ("run", cmd_run, "run every job that is not done yet, in order"),
        ("step", cmd_step, "run one job"),
    ):
        p = sub.add_parser(name, help=hlp)
        if name == "step":
            p.add_argument(
                "job", help="e.g. prepare-stead, pca-stead, extract-stead-0, train-stead, predict-stead-12, score"
            )
        if name == "jobs":
            p.add_argument("--deps", action="store_true", help="also print each job's dependencies")
        p.add_argument("--run-dir", required=True, help="directory of the run")
        p.add_argument("--spec", help="RunSpec JSON (default: <run dir>/spec.json, else the article's run)")
        p.set_defaults(fn=fn)
    p = sub.add_parser("tables", help="the numbers of the article's tables from the score files of a run")
    p.add_argument("scores", help="directory with the score files (scores/ of a run, or results/scores)")
    p.set_defaults(fn=cmd_tables)
    a = ap.parse_args(argv)
    logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S")  # other libraries: warnings only
    logging.getLogger("timesfm_picker").setLevel(logging.INFO)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
