from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VideoTokenBatch:
    tokens: torch.Tensor
    temporal_size: int
    spatial_size: tuple[int, int]
    valid_mask: torch.Tensor


@dataclass(frozen=True)
class TemporalCondition:
    dense_map: torch.Tensor
    tokens: torch.Tensor
    valid_mask: torch.Tensor
