from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels: int, maximum: int = 8) -> int:
    groups = min(maximum, channels)
    while channels % groups and groups > 1:
        groups -= 1
    return groups


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.activation = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        scale = self.pool(inputs)
        scale = self.fc1(scale)
        scale = self.activation(scale)
        scale = self.fc2(scale)
        return inputs * self.gate(scale)


class ResidualSEBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        groups = _group_count(output_channels)
        self.conv1 = nn.Conv2d(input_channels, output_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, output_channels)
        self.activation1 = nn.GELU()
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, output_channels)
        self.se = SqueezeExcitation(output_channels)
        self.skip = (
            nn.Conv2d(input_channels, output_channels, kernel_size=1)
            if input_channels != output_channels
            else nn.Identity()
        )
        self.output_activation = nn.GELU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.skip(inputs)
        features = self.activation1(self.norm1(self.conv1(inputs)))
        features = self.se(self.norm2(self.conv2(features)))
        return self.output_activation(features + residual)


class DownBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.conv = ResidualSEBlock(input_channels, output_channels)
        self.pool = nn.MaxPool2d(kernel_size=2)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.conv(inputs)
        return features, self.pool(features)


class UpBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        skip_channels: int,
        output_channels: int,
    ) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            input_channels,
            output_channels,
            kernel_size=2,
            stride=2,
        )
        self.conv = ResidualSEBlock(
            output_channels + skip_channels,
            output_channels,
        )

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        features = self.up(inputs)
        if features.shape[-2:] != skip.shape[-2:]:
            features = F.interpolate(
                features,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return self.conv(torch.cat((features, skip), dim=1))


class VesselUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be at least 2")
        channels = [base_channels * 2**index for index in range(depth)]
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.depth = depth
        self.feature_channels = channels
        self.down_blocks = nn.ModuleList()
        previous = in_channels
        for channels_at_level in channels:
            self.down_blocks.append(DownBlock(previous, channels_at_level))
            previous = channels_at_level
        self.bottleneck = ResidualSEBlock(channels[-1], channels[-1] * 2)
        self.up_blocks = nn.ModuleList()
        previous = channels[-1] * 2
        for skip_channels in reversed(channels):
            self.up_blocks.append(UpBlock(previous, skip_channels, skip_channels))
            previous = skip_channels
        self.head = nn.Conv2d(channels[0], out_channels, kernel_size=1)

    def encode(
        self,
        inputs: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        features = []
        current = inputs
        for block in self.down_blocks:
            level, current = block(current)
            features.append(level)
        return features, self.bottleneck(current)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        return_features: bool = False,
    ):
        features, current = self.encode(inputs)
        for block, skip in zip(self.up_blocks, reversed(features)):
            current = block(current, skip)
        prediction = torch.sigmoid(self.head(current))
        return (prediction, features) if return_features else prediction


def load_vessel_backbone(
    checkpoint_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[VesselUNet, dict[str, Any]]:
    checkpoint = torch.load(
        Path(checkpoint_path).expanduser().resolve(),
        map_location=map_location,
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise TypeError("vessel checkpoint must contain a mapping")
    model_config = checkpoint.get("model_cfg", {})
    model = VesselUNet(
        in_channels=int(model_config.get("in_channels", 1)),
        out_channels=int(model_config.get("out_channels", 1)),
        base_channels=int(model_config.get("base_channels", 32)),
        depth=int(model_config.get("depth", 4)),
    )
    state_dict = checkpoint.get("model", checkpoint)
    model.load_state_dict(state_dict)
    model.eval().requires_grad_(False)
    return model, checkpoint
