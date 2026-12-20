"""The settings of a run (RunSpec), the names of its models and small helpers shared by the steps."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from timesfm_picker.baselines.seislm import FAMILY
from timesfm_picker.config import SHARD, PickerConfig

PRETRAINED = ("PhaseNet", "EQTransformer")  # SeisBench's pretrained models (RunSpec.pretrained)
CONTROL_FAMILY = {"raw": "RawWaveformHead", "random": "RandomTimesFMHead"}
# the models TimesFM-Picker is compared with in the analyses (bootstrap, strata, dataset overlap)
BASELINES = ("PhaseNet", "PhaseNet_g20b256", "PhaseNetPretrained", "PhaseNet_ft")


@dataclass
class RunSpec:
    """One run of the pipeline. The defaults are the article's run, except the fine-tuned SeisLM (seislm_finetune)."""

    datasets: tuple[str, ...] = ("stead", "instance")
    n_train: int = 50000
    data_sizes: tuple[int, ...] = (5000, 10000, 25000)  # data-efficiency subsets
    controls: tuple[str, ...] = ("raw", "random")  # raw-waveform and random-weights controls
    seeds: tuple[int, ...] = (1, 2)  # further training runs; the main heads use seed 0
    # PCA: fitted on the first pca_records records of training shard pca_shard, which every data subset contains and
    # which are not validation records; pca_from: a directory with pca_<ds>.npz files to use instead
    pca_records: int = 300
    pca_shard: int = 3
    pca_vectors: int = 12000  # hidden states sampled per feature set
    pca_from: str = ""
    train_shifts: tuple[int, ...] = (11, 21)  # sub-patch offsets (samples) of further training copies
    train_crop: tuple[str, ...] = ("stead",)  # datasets whose training records start at a random sample
    pretrained: bool = True  # also run SeisBench's pretrained PhaseNet and EQTransformer
    # PhaseNet baselines: [[label sigma (samples), batch size], ...] for the tuned one; {dataset: pretrained weights}
    # for the fine-tuned one; {dataset: n} training records that may be missing from SeisBench's training split
    phasenet_grid: tuple = ((20, 256),)
    phasenet_epochs: int = 100
    phasenet_finetune: dict = field(default_factory=lambda: {"instance": "stead", "stead": "instance"})
    phasenet_max_missing: dict = field(default_factory=lambda: {"instance": 218})
    # fine-tuned SeisLM (timesfm_picker.baselines.seislm), e.g. ("base",); needs the SeisLM code
    seislm_finetune: tuple = ()
    seislm_finetune_config: dict = field(default_factory=dict)
    # small test runs: predict only these shards / the first records of each shard; score an incomplete evaluation
    eval_shards: dict = field(default_factory=dict)
    eval_records: int = 0
    allow_missing_targets: bool = False
    config: dict = field(default_factory=lambda: PickerConfig().to_dict())

    @property
    def picker_config(self) -> PickerConfig:
        return PickerConfig.from_dict(self.config)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, s: str) -> RunSpec:
        """Keys that are not settings of RunSpec are ignored."""
        known = {f for f in cls.__dataclass_fields__}
        d = {k: v for k, v in json.loads(s).items() if k in known}

        def tup(v):
            return tuple(tup(x) for x in v) if isinstance(v, list) else v

        return cls(**{k: v if k == "config" else tup(v) for k, v in d.items()})


def shard_numbers(run_dir: Path, ds: str, kind: str) -> list[int]:
    """Numbers of the record shards data/<ds>/<kind>/<kind>_NNN.npz in the run directory."""
    return sorted(int(f.stem.split("_")[1]) for f in (run_dir / "data" / ds / kind).glob(f"{kind}_*.npz"))


def n_train_shards(spec: RunSpec) -> int:
    return math.ceil(spec.n_train / SHARD)


def model_name(stem: str, kind: str = "head") -> str:
    """File stem after 'head_' / 'phasenet_' -> model name '<family>_<training dataset>', e.g. 'stead' ->
    'TimesFMPicker_stead', 'stead-n5000' -> 'TimesFMPicker_n5000_stead', 'stead-s1' -> 'TimesFMPicker_s1_stead',
    'stead-raw' -> 'RawWaveformHead_stead', 'stead-random' -> 'RandomTimesFMHead_stead'."""
    ds, _, n = stem.partition("-")
    if kind == "phasenet":
        return f"PhaseNet{n and '_' + n}_{ds}"
    if kind == "seislmft":  # 'stead-base' -> 'SeisLMBaseFT_stead', 'stead-base-n5000' -> 'SeisLMBaseFT_n5000_stead'
        variant, _, size = n.partition("-")
        return f"{FAMILY[variant]}{size and '_' + size}_{ds}"
    if n in CONTROL_FAMILY:
        return f"{CONTROL_FAMILY[n]}_{ds}"
    return f"TimesFMPicker{n and '_' + n}_{ds}"


def model_files(run_dir: Path, kind: str) -> list[Path]:
    """The trained models of one kind ('head', 'phasenet' or 'seislmft') in model/ of the run directory."""
    return sorted((run_dir / "model").glob(f"{kind}_*.pt"))


def expected_models(spec: RunSpec, run_dir: Path) -> list[str]:
    """Names of every model the predict step runs, from the model files of the run (nothing is loaded)."""
    out = [
        model_name(f.stem[len(kind) + 1 :], kind)
        for kind in ("head", "phasenet", "seislmft")
        for f in model_files(run_dir, kind)
    ]
    if spec.pretrained:
        out += [f"{kind}Pretrained_{ds}" for ds in spec.datasets for kind in PRETRAINED]
    return sorted(out)


def subset_names(names: list[str], n: int) -> list[str]:
    """The data-efficiency subset of n records, the same for both pickers: the first n/10 of the validation block
    (the first tenth of the training list) and the first 9n/10 of the rest."""
    nv, k = len(names) // 10, n // 10
    return names[:k] + names[nv : nv + n - k]


def pca_path(run_dir: Path, ds: str, weights: str = "pretrained") -> Path:
    """The PCA projection of ds; weights: TimesFM's weights, 'pretrained' or 'random' (the control)."""
    return run_dir / "model" / f"pca_{ds}{'' if weights == 'pretrained' else '-' + weights}.npz"
