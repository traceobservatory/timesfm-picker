"""The article's run as a list of jobs over a run directory. Each job is one call of a step function:

    prepare-<ds>                        SeisBench dataset -> targets, training subset, record shards
    pca-<ds>[-random]                   per-layer PCA of TimesFM hidden states on training records of <ds>
    extract-<ds>-<i>[-random][-sh<k>]   TimesFM features of training shard i (-sh<k>: records shifted by k samples)
    train-<ds>[-n<N>|-s<k>]             the head on all (or the first N) training records; -s<k>: seed k
    train-<ds>-raw | -random            the controls: the head on the raw waveform / on an untrained TimesFM
    phasenet-<ds>[-n<N>|-s<k>]          PhaseNet retrained on the same records
    phasenet-<ds>-g<G>b<B> | -ft        PhaseNet with other label width and batch size / fine-tuned
    seislmft-<ds>-<variant>[-n<N>]      SeisLM fine-tuned on the same records
    predict-<ds>-<i>                    every model on evaluation shard i
    score, analyze, overlap, speed      scores and analyses of the whole run

`jobs(spec, run_dir)` lists the jobs, dependencies first; `run(name, spec, run_dir)` runs one of them and
`run_all(spec, run_dir)` all of them in order, skipping the jobs already done (marked by done/<job> in the run
directory).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from timesfm_picker.pipeline.predict import step_predict
from timesfm_picker.pipeline.score import step_analyze, step_overlap, step_score, step_speed
from timesfm_picker.pipeline.spec import RunSpec, n_train_shards, shard_numbers
from timesfm_picker.pipeline.steps import step_extract, step_pca, step_phasenet, step_prepare, step_seislm, step_train

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Job:
    """One step of the run: `step(spec, run_dir, **kwargs)`, once every job in `deps` is done."""

    name: str
    step: Callable
    kwargs: dict = field(default_factory=dict)
    deps: tuple[str, ...] = ()

    def run(self, spec: RunSpec, run_dir: Path) -> None:
        self.step(spec, run_dir, **self.kwargs)


def _suffix(n: int | None = None, seed: int | None = None) -> str:
    return (f"-n{n}" if n else "") + (f"-s{seed}" if seed is not None else "")


def jobs(spec: RunSpec, run_dir: Path) -> list[Job]:
    """Every job of the run, dependencies first. The evaluation jobs appear once the evaluation shards of their
    dataset exist (after prepare-<ds>)."""
    out = [Job(f"prepare-{ds}", step_prepare, {"ds": ds}) for ds in spec.datasets]
    n_shards = n_train_shards(spec)
    sizes = [None, *spec.data_sizes]
    for ds in spec.datasets:
        prep = (f"prepare-{ds}",)
        crop = ds in spec.train_crop
        heads = [Job(f"train-{ds}{_suffix(n)}", step_train, {"ds": ds, "n": n, "crop": crop}) for n in sizes]
        heads += [
            Job(f"train-{ds}{_suffix(seed=k)}", step_train, {"ds": ds, "seed": k, "crop": crop}) for k in spec.seeds
        ]
        passes = [("pretrained", heads)]
        if "random" in spec.controls:
            passes.append(
                ("random", [Job(f"train-{ds}-random", step_train, {"ds": ds, "control": "random", "crop": crop})])
            )
        for weights, trains in passes:  # the pretrained TimesFM and the random-weights control: own PCA and features
            tag = "" if weights == "pretrained" else f"-{weights}"
            out.append(Job(f"pca-{ds}{tag}", step_pca, {"ds": ds, "weights": weights}, prep))
            extract = [
                Job(
                    f"extract-{ds}-{i}{tag}" + (f"-sh{k}" if k else ""),
                    step_extract,
                    {"ds": ds, "i": i, "weights": weights, "crop": crop, "sub_shift": k},
                    (f"pca-{ds}{tag}", *prep),
                )
                for k in (0, *spec.train_shifts)
                for i in range(n_shards)
            ]
            out += extract
            out += [Job(t.name, t.step, t.kwargs, tuple(e.name for e in extract)) for t in trains]
            if weights == "pretrained" and "raw" in spec.controls:
                out.append(Job(f"train-{ds}-raw", step_train, {"ds": ds, "control": "raw", "crop": crop}, prep))
        out += [Job(f"phasenet-{ds}{_suffix(n)}", step_phasenet, {"ds": ds, "n": n}, prep) for n in sizes]
        out += [Job(f"phasenet-{ds}{_suffix(seed=k)}", step_phasenet, {"ds": ds, "seed": k}, prep) for k in spec.seeds]
        out += [
            Job(f"phasenet-{ds}-g{g}b{b}", step_phasenet, {"ds": ds, "sigma": g, "batch": b}, prep)
            for g, b in spec.phasenet_grid
        ]
        if ds in spec.phasenet_finetune:
            out.append(Job(f"phasenet-{ds}-ft", step_phasenet, {"ds": ds, "init": spec.phasenet_finetune[ds]}, prep))
        out += [
            Job(f"seislmft-{ds}-{v}{_suffix(n)}", step_seislm, {"ds": ds, "variant": v, "n": n}, prep)
            for v in spec.seislm_finetune
            for n in sizes
        ]
    models = tuple(j.name for j in out if j.name.startswith(("train-", "phasenet-", "seislmft-")))
    predict = [
        Job(f"predict-{ds}-{i}", step_predict, {"ds": ds, "i": i}, models)
        for ds in spec.datasets
        if (run_dir / "data" / ds / "PREPARED.json").exists()
        for i in shard_numbers(run_dir, ds, "eval")
        if i in spec.eval_shards.get(ds, [i])
    ]
    out += predict
    if {j.kwargs["ds"] for j in predict} == set(spec.datasets):
        out += [
            Job("score", step_score, {}, tuple(j.name for j in predict)),
            Job("analyze", step_analyze, {}, ("score",)),
            Job("speed", step_speed, {}, (f"pca-{spec.datasets[0]}",)),
        ]
        if {"stead", "instance"} <= set(spec.datasets):  # the overlap analysis compares the two datasets
            out.append(Job("overlap", step_overlap, {}, ("score",)))
    return out


def run(name: str, spec: RunSpec, run_dir: Path) -> None:
    """Run the job called `name`, e.g. 'extract-stead-3-sh11' or 'train-instance-n5000'."""
    by_name = {j.name: j for j in jobs(spec, run_dir)}
    if name not in by_name:
        raise ValueError(f"unknown job {name!r} (`timesfm-picker jobs` lists them)")
    by_name[name].run(spec, run_dir)


def run_all(spec: RunSpec, run_dir: Path) -> None:
    """Run every job whose dependencies are done, until none is left; each finished job is marked by done/<job> in
    the run directory, so an interrupted run continues where it stopped. The evaluation jobs join the list once the
    datasets are prepared."""
    marks = run_dir / "done"
    marks.mkdir(parents=True, exist_ok=True)
    while True:
        done = {f.name for f in marks.iterdir()}
        todo = [j for j in jobs(spec, run_dir) if j.name not in done]
        if not todo:
            logger.info("run: every job is done")
            return
        ready = [j for j in todo if done.issuperset(j.deps)]
        if not ready:
            raise RuntimeError(f"no job can run: {todo[0].name} waits for {sorted(set(todo[0].deps) - done)}")
        logger.info("run: %s (%s jobs left)", ready[0].name, len(todo))
        ready[0].run(spec, run_dir)
        (marks / ready[0].name).touch()
