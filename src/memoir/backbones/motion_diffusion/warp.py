"""Backward warping adapted from Apache-2.0 source; see NOTICE."""

import torch
from einops import repeat
from torch import nn
from torch.nn.functional import grid_sample


class BackWarp(nn.Module):
    def __init__(
        self,
        clip: bool = False,
        interpolation: str = "bilinear",
        align_corners: bool = False,
    ) -> None:
        super().__init__()
        self.clip = clip
        self.interpolation = interpolation
        self.align_corners = align_corners

    def forward(self, img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = img.shape
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, device=img.device),
            torch.arange(width, device=img.device),
            indexing="ij",
        )
        x = repeat(grid_x, "h w -> b h w", b=batch).float() + flow[:, 0]
        y = repeat(grid_y, "h w -> b h w", b=batch).float() + flow[:, 1]
        x = (x / width) * 2 - 1
        y = (y / height) * 2 - 1
        grid = torch.stack((x, y), dim=-1)
        padding_mode = "border" if self.clip else "zeros"
        return grid_sample(
            img,
            grid,
            mode=self.interpolation,
            align_corners=self.align_corners,
            padding_mode=padding_mode,
        )
