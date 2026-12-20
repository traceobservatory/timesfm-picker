"""Settings of TimesFM-Picker.

The defaults are the article's model: TimesFM 3.0 frozen, layers 1, 5, 10, 15 and 20 of a forward and a
time-reversed pass, each reduced to 64 values by PCA, and a head of width 80 (245,376 parameters).
input="raw" is the raw-waveform control, timesfm_weights="random" the control with an untrained TimesFM.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

SAMPLING_RATE = 100.0  # Hz; records must be resampled to this rate
PATCH = 32  # samples per TimesFM patch
SHARD = 2000  # records per data shard


@dataclass(frozen=True)
class PickerConfig:
    """Settings of the model (TimesFM layers, PCA size, head), its training and picking."""

    # features: "f<k>" = layer k of the forward pass, "r<k>" = layer k of the reversed pass (flipped back);
    # the order is the column order of the features the head reads
    feature_sets: tuple[str, ...] = ("f1", "f5", "f10", "f15", "f20", "r1", "r5", "r10", "r15", "r20")
    pca_dim: int = 64
    input: str = "timesfm"  # "timesfm" (TimesFM-Picker) | "raw" (raw-waveform control)
    timesfm_weights: str = "pretrained"  # "pretrained" | "random" (pretraining control)
    # head
    width: int = 80
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    dropout: float = 0.15
    n_amplitude: int = 4
    # labels and training (AdamW, linear warm-up and cosine decay to 0.02 x the learning rate, random N/E swaps)
    label_sigma: float = 10.0  # samples
    learning_rate: float = 5e-4
    weight_decay: float = 3e-2
    warmup_epochs: float = 0.5
    batch_size: int = 32
    max_epochs: int = 14
    patience: int = 4
    max_val: int = 3000  # validation records used at most
    seed: int = 0
    # picking
    shift_eval: int = 16  # average with the prediction on the record shifted by this many samples (0: off)
    peak_floor: float = 0.05  # peaks below this probability are never reported
    peak_distance: int = 50  # samples (0.5 s) between peaks of one phase

    def __post_init__(self):
        if self.input not in ("timesfm", "raw"):
            raise ValueError(f"unknown input {self.input!r}: 'timesfm' or 'raw'")

    @property
    def raw(self) -> bool:
        """True for the raw-waveform control (the head reads 32-sample patches instead of TimesFM features)."""
        return self.input == "raw"

    @property
    def in_features(self) -> int:
        """Values per patch and component that the head reads."""
        return PATCH if self.raw else self.pca_dim * len(self.feature_sets)

    def layers(self, direction: str) -> list[int]:
        """1-based TimesFM layers needed for direction 'f' (forward) or 'r' (reversed); none for the raw control."""
        if self.raw:
            return []
        return sorted({int(s[1:]) for s in self.feature_sets if s[0] == direction})

    def to_dict(self) -> dict:
        """The settings as JSON-compatible values (tuples as lists)."""
        d = asdict(self)
        return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}

    @classmethod
    def from_dict(cls, d: dict) -> PickerConfig:
        """Keys that are not settings of PickerConfig are ignored."""
        known = {f for f in cls.__dataclass_fields__}
        kw = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items() if k in known}
        return cls(**kw)


def default_batch(n_samples: int) -> int:
    """Records per TimesFM batch: 32 of 60 s, 16 of longer records."""
    return 32 if n_samples <= 6000 else 16
