"""The picking head: features of each patch and component -> P, S and noise scores for every sample."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812 (the PyTorch convention)

from timesfm_picker.config import PATCH, PickerConfig


class PickingHead(nn.Module):
    """The trained part of TimesFM-Picker: projected features of each patch and component, and four amplitude values
    per patch, -> P, S and noise logits for each of the patch's 32 samples."""

    def __init__(self, config: PickerConfig = PickerConfig()):
        super().__init__()
        din, width = config.in_features, config.width
        self.norm = nn.LayerNorm(din)
        self.proj = nn.Sequential(nn.Linear(3 * din, width), nn.GELU(), nn.Dropout(config.dropout))
        self.convs = nn.ModuleList(nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in config.dilations)
        self.drop = nn.Dropout(config.dropout)
        self.out = nn.Linear(width, PATCH * 3)
        self.side = nn.Sequential(  # amplitude features
            nn.Linear(config.n_amplitude, 64), nn.GELU(), nn.Linear(64, width)
        )

    def forward(self, features: torch.Tensor, amplitude: torch.Tensor) -> torch.Tensor:
        """features (B, 3, n, in_features), amplitude (B, n, 4) -> logits (B, 32 n, 3)."""
        n_batch, _, n, _ = features.shape
        x = self.norm(features.float()).permute(0, 2, 1, 3).reshape(n_batch, n, -1)
        h = (self.proj(x) + self.side(amplitude.float())).transpose(1, 2)
        for conv in self.convs:
            h = h + self.drop(F.gelu(conv(h)))
        return self.out(h.transpose(1, 2)).reshape(n_batch, n * PATCH, 3)
