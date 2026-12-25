from __future__ import annotations

import torch
from torch import nn

from .types import TemporalCondition, VideoTokenBatch


def _temporal_offsets(
    history_offsets: torch.Tensor,
    temporal_size: int,
) -> torch.Tensor:
    if history_offsets.ndim != 2:
        raise ValueError("history_offsets must have shape [B,F]")
    if history_offsets.shape[1] % temporal_size:
        raise ValueError("history offsets cannot be grouped into token tubelets")
    group_size = history_offsets.shape[1] // temporal_size
    return history_offsets.reshape(
        history_offsets.shape[0],
        temporal_size,
        group_size,
    ).amax(dim=-1)


def _condition_from_map(dense_map: torch.Tensor) -> TemporalCondition:
    tokens = dense_map.flatten(2).transpose(1, 2)
    valid_mask = torch.ones(
        tokens.shape[:2],
        dtype=torch.bool,
        device=tokens.device,
    )
    return TemporalCondition(
        dense_map=dense_map,
        tokens=tokens,
        valid_mask=valid_mask,
    )


class DenseTemporalAdapter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_heads: int,
    ) -> None:
        super().__init__()
        if input_dim % num_heads:
            raise ValueError("input_dim must be divisible by num_heads")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.time_embedding = nn.Sequential(
            nn.Linear(1, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, input_dim),
        )
        self.query = nn.Parameter(torch.empty(1, 1, input_dim))
        nn.init.normal_(self.query, std=0.02)
        self.attention = nn.MultiheadAttention(
            input_dim,
            num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.output_projection = nn.Linear(input_dim, output_dim)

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
        tokens = batch.tokens
        if tokens.ndim != 5:
            raise ValueError("video tokens must have shape [B,T,H,W,D]")
        batch_size, temporal_size, height, width, channels = tokens.shape
        if channels != self.input_dim:
            raise ValueError(
                f"Expected token dimension {self.input_dim}, got {channels}"
            )
        if batch.valid_mask.shape != (batch_size, temporal_size):
            raise ValueError("token validity must have shape [B,T]")
        if (~batch.valid_mask).all(dim=1).any():
            raise ValueError("each sample must contain at least one valid tubelet")

        temporal_offsets = _temporal_offsets(
            history_offsets,
            temporal_size,
        ).to(device=tokens.device, dtype=tokens.dtype)
        time_embedding = self.time_embedding(temporal_offsets.unsqueeze(-1))
        keys = tokens.permute(0, 2, 3, 1, 4)
        keys = keys + time_embedding[:, None, None, :, :]
        keys = keys.reshape(
            batch_size * height * width,
            temporal_size,
            channels,
        )
        query = self.query.to(dtype=tokens.dtype).expand(
            batch_size * height * width,
            -1,
            -1,
        )
        padding_mask = ~batch.valid_mask[:, None, None, :].expand(
            batch_size,
            height,
            width,
            temporal_size,
        ).reshape(batch_size * height * width, temporal_size)
        attended, _ = self.attention(
            query,
            keys,
            keys,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        projected = self.output_projection(attended[:, 0])
        dense_map = projected.reshape(
            batch_size,
            height,
            width,
            self.output_dim,
        ).permute(0, 3, 1, 2).contiguous()
        return _condition_from_map(dense_map)


class SpatiotemporalTokenAdapter(nn.Module):
    """Project V-JEPA tubelets without collapsing their temporal axis."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.token_norm = nn.LayerNorm(input_dim)
        self.token_projection = nn.Linear(input_dim, output_dim)
        self.time_embedding = nn.Sequential(
            nn.Linear(1, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )
        self.output_norm = nn.LayerNorm(output_dim)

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
        tokens = batch.tokens
        if tokens.ndim != 5 or tokens.shape[-1] != self.input_dim:
            raise ValueError(
                f"tokens must have shape [B,T,H,W,{self.input_dim}]"
            )
        batch_size, temporal_size, height, width, _ = tokens.shape
        if batch.valid_mask.shape != (batch_size, temporal_size):
            raise ValueError("token validity must have shape [B,T]")
        if (~batch.valid_mask).all(dim=1).any():
            raise ValueError("each sample must contain at least one valid tubelet")

        temporal_offsets = _temporal_offsets(
            history_offsets,
            temporal_size,
        ).to(device=tokens.device, dtype=tokens.dtype)
        projected = self.token_projection(self.token_norm(tokens))
        projected = projected + self.time_embedding(
            temporal_offsets.unsqueeze(-1)
        )[:, :, None, None, :]
        projected = self.output_norm(projected)

        valid_mask = batch.valid_mask.to(device=tokens.device, dtype=torch.bool)
        valid = valid_mask[:, :, None, None, None].to(projected.dtype)
        projected = projected * valid
        denominator = valid.sum(dim=1).clamp_min(1)
        dense_map = (projected * valid).sum(dim=1) / denominator
        dense_map = dense_map.permute(0, 3, 1, 2).contiguous()
        return TemporalCondition(
            dense_map=dense_map,
            tokens=projected,
            valid_mask=valid_mask,
        )
