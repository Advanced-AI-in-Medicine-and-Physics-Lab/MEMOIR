from __future__ import annotations

import torch
from torch import nn

from .adapters import DenseTemporalAdapter, _condition_from_map
from .types import TemporalCondition, VideoTokenBatch


class GlobalTokenAdapter(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.projection = nn.Linear(input_dim, output_dim)

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def forward(
        self,
        batch: VideoTokenBatch,
        history_offsets: torch.Tensor,
    ) -> TemporalCondition:
        del history_offsets
        tokens = batch.tokens
        if tokens.ndim != 5 or tokens.shape[-1] != self.input_dim:
            raise ValueError(
                f"tokens must have shape [B,T,H,W,{self.input_dim}]"
            )
        validity = batch.valid_mask.to(
            device=tokens.device,
            dtype=tokens.dtype,
        )
        weights = validity[:, :, None, None, None]
        denominator = (
            validity.sum(dim=1).clamp_min(1)
            * tokens.shape[2]
            * tokens.shape[3]
        ).unsqueeze(-1)
        pooled = (tokens * weights).sum(dim=(1, 2, 3)) / denominator
        projected = self.projection(pooled)
        height, width = batch.spatial_size
        dense_map = projected[:, :, None, None].expand(
            -1,
            -1,
            height,
            width,
        )
        return _condition_from_map(dense_map)


class RawHistoryEncoder(nn.Module):
    def __init__(
        self,
        *,
        output_dim: int = 256,
        width: int = 704,
        num_heads: int = 8,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.patch_embedding = nn.Conv2d(
            1,
            width,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.temporal_adapter = DenseTemporalAdapter(
            input_dim=width,
            output_dim=output_dim,
            num_heads=num_heads,
        )

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def forward(
        self,
        history: torch.Tensor,
        history_valid: torch.Tensor,
        history_offsets: torch.Tensor,
    ) -> TemporalCondition:
        if history.ndim != 5 or history.shape[2] != 1:
            raise ValueError("history must have shape [B,T,1,H,W]")
        batch_size, frames, _, height, width = history.shape
        embedded = self.patch_embedding(
            history.reshape(batch_size * frames, 1, height, width)
        )
        spatial_height, spatial_width = embedded.shape[-2:]
        tokens = embedded.reshape(
            batch_size,
            frames,
            embedded.shape[1],
            spatial_height,
            spatial_width,
        ).permute(0, 1, 3, 4, 2)
        token_batch = VideoTokenBatch(
            tokens=tokens,
            temporal_size=frames,
            spatial_size=(spatial_height, spatial_width),
            valid_mask=history_valid.to(dtype=torch.bool),
        )
        return self.temporal_adapter(token_batch, history_offsets)
