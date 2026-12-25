from __future__ import annotations

import torch


class SynchronizedTransform:
    def __init__(
        self,
        crop_size: int | None = None,
        horizontal_flip_probability: float = 0.5,
        vertical_flip_probability: float = 0.5,
        seed: int = 0,
    ) -> None:
        if crop_size is not None and crop_size < 1:
            raise ValueError("crop_size must be positive")
        for name, probability in (
            ("horizontal_flip_probability", horizontal_flip_probability),
            ("vertical_flip_probability", vertical_flip_probability),
        ):
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be between zero and one")
        self.crop_size = crop_size
        self.horizontal_flip_probability = horizontal_flip_probability
        self.vertical_flip_probability = vertical_flip_probability
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(
        self,
        frames: torch.Tensor,
        flow: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if frames.ndim != 4:
            raise ValueError("frames must have shape [N,C,H,W]")
        if flow.ndim != 3 or flow.shape[0] != 4:
            raise ValueError("flow must have shape [4,H,W]")
        if frames.shape[-2:] != flow.shape[-2:]:
            raise ValueError("frames and flow must share spatial dimensions")
        rng = self.generator if generator is None else generator
        height, width = frames.shape[-2:]

        if self.crop_size is not None:
            if self.crop_size > min(height, width):
                raise ValueError("crop_size exceeds input dimensions")
            top = int(
                torch.randint(
                    height - self.crop_size + 1,
                    (),
                    generator=rng,
                )
            )
            left = int(
                torch.randint(
                    width - self.crop_size + 1,
                    (),
                    generator=rng,
                )
            )
            frames = frames[
                ...,
                top : top + self.crop_size,
                left : left + self.crop_size,
            ]
            flow = flow[
                ...,
                top : top + self.crop_size,
                left : left + self.crop_size,
            ]

        if float(torch.rand((), generator=rng)) < self.horizontal_flip_probability:
            frames = torch.flip(frames, dims=(-1,))
            flow = torch.flip(flow, dims=(-1,)).clone()
            flow[[0, 2]] *= -1
        if float(torch.rand((), generator=rng)) < self.vertical_flip_probability:
            frames = torch.flip(frames, dims=(-2,))
            flow = torch.flip(flow, dims=(-2,)).clone()
            flow[[1, 3]] *= -1
        return frames.contiguous(), flow.contiguous()
