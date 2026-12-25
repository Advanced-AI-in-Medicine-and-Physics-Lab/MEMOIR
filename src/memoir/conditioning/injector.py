from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .types import TemporalCondition


class ContextInjector(nn.Module):
    def __init__(
        self,
        *,
        input_channels: int,
        output_channels: int = 256,
        reduction_factor: int = 4,
        num_groups: int = 32,
    ) -> None:
        super().__init__()
        if output_channels % num_groups:
            raise ValueError("output_channels must be divisible by num_groups")
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.reduction_factor = reduction_factor
        self.projection = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=1,
        )
        self.normalization = nn.GroupNorm(num_groups, output_channels)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        condition: TemporalCondition,
        target_hw: tuple[int, int],
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        dense_map = condition.dense_map
        if dense_map.ndim != 4 or dense_map.shape[1] != self.input_channels:
            raise ValueError(
                f"condition map must have shape [B,{self.input_channels},H,W]"
            )
        if len(target_hw) != 2 or any(size < 1 for size in target_hw):
            raise ValueError("target_hw must contain two positive dimensions")
        if any(size % self.reduction_factor for size in target_hw):
            raise ValueError("target dimensions must be divisible by reduction_factor")
        if active_mask.shape != (dense_map.shape[0],):
            raise ValueError("active_mask must have shape [B]")

        latent_hw = tuple(size // self.reduction_factor for size in target_hw)
        resized = F.interpolate(
            dense_map,
            size=latent_hw,
            mode="bilinear",
            align_corners=False,
        )
        context = self.normalization(self.projection(resized))
        scale = torch.tanh(self.gate)
        active = active_mask[:, None, None, None].to(context.dtype)
        context = active * scale * context
        return context


class MultiscaleContextInjector(nn.Module):
    def __init__(
        self,
        *,
        input_channels: int,
        num_groups: int = 32,
    ) -> None:
        super().__init__()
        if input_channels % num_groups:
            raise ValueError("input_channels must be divisible by num_groups")
        self.input_channels = input_channels
        self.projection = nn.Conv2d(
            input_channels,
            input_channels,
            kernel_size=1,
        )
        self.normalization = nn.GroupNorm(num_groups, input_channels)

    def forward(
        self,
        condition: TemporalCondition,
        target_hw: tuple[int, int],
        active_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        del target_hw
        tokens = condition.tokens
        if tokens.ndim != 5 or tokens.shape[-1] != self.input_channels:
            raise ValueError(
                "multiscale condition tokens must have shape "
                f"[B,T,H,W,{self.input_channels}]"
            )
        batch, temporal_size, height, width, channels = tokens.shape
        if condition.valid_mask.shape != (batch, temporal_size):
            raise ValueError("multiscale token validity must have shape [B,T]")
        if active_mask.shape != (batch,):
            raise ValueError("active_mask must have shape [B]")
        memory = tokens.permute(0, 1, 4, 2, 3).reshape(
            batch * temporal_size,
            channels,
            height,
            width,
        ).contiguous()
        memory = self.normalization(self.projection(memory))
        memory = memory.reshape(
            batch,
            temporal_size,
            channels,
            height,
            width,
        )
        valid_mask = condition.valid_mask.to(
            device=tokens.device,
            dtype=torch.bool,
        )
        memory = memory * valid_mask[:, :, None, None, None].to(memory.dtype)
        return {
            "memory": memory,
            "valid_mask": valid_mask,
            "active_mask": active_mask.to(dtype=torch.bool),
        }
