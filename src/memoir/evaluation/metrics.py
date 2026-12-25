from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from math import exp
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def _freeze(model: nn.Module) -> nn.Module:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


class _VolumetricSSIM:
    def __init__(self, window_size: int = 11) -> None:
        self.window_size = window_size
        self._windows: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}

    @staticmethod
    def _gaussian(window_size: int, sigma: float) -> torch.Tensor:
        values = torch.tensor(
            [
                exp(
                    -((position - window_size // 2) ** 2)
                    / float(2 * sigma**2)
                )
                for position in range(window_size)
            ]
        )
        return values / values.sum()

    def _window(self, image: torch.Tensor) -> torch.Tensor:
        real_size = min(self.window_size, *image.shape[-2:])
        key = real_size, image.device, image.dtype
        if key not in self._windows:
            one_dimensional = self._gaussian(real_size, 1.5).unsqueeze(1)
            two_dimensional = one_dimensional.mm(one_dimensional.t())
            three_dimensional = two_dimensional.unsqueeze(2) @ one_dimensional.t()
            self._windows[key] = three_dimensional.expand(
                1,
                1,
                real_size,
                real_size,
                real_size,
            ).contiguous().to(device=image.device, dtype=image.dtype)
        return self._windows[key]

    def __call__(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        window = self._window(prediction)
        padding = self.window_size // 2
        prediction = prediction.unsqueeze(1)
        target = target.unsqueeze(1)
        padded_prediction = F.pad(
            prediction,
            (padding,) * 6,
            mode="replicate",
        )
        padded_target = F.pad(
            target,
            (padding,) * 6,
            mode="replicate",
        )
        mean_prediction = F.conv3d(padded_prediction, window)
        mean_target = F.conv3d(padded_target, window)
        mean_prediction_squared = mean_prediction.square()
        mean_target_squared = mean_target.square()
        mean_product = mean_prediction * mean_target
        variance_prediction = (
            F.conv3d(
                F.pad(prediction.square(), (padding,) * 6, mode="replicate"),
                window,
            )
            - mean_prediction_squared
        )
        variance_target = (
            F.conv3d(
                F.pad(target.square(), (padding,) * 6, mode="replicate"),
                window,
            )
            - mean_target_squared
        )
        covariance = (
            F.conv3d(
                F.pad(prediction * target, (padding,) * 6, mode="replicate"),
                window,
            )
            - mean_product
        )
        c1 = 0.01**2
        c2 = 0.03**2
        contrast = 2.0 * covariance + c2
        variance = variance_prediction + variance_target + c2
        score = (
            (2.0 * mean_product + c1) * contrast
            / ((mean_prediction_squared + mean_target_squared + c1) * variance)
        )
        return score.mean(dim=(1, 2, 3, 4))


class FrameMetrics:
    def __init__(
        self,
        *,
        include_learned: bool = True,
        lpips_model: nn.Module | None = None,
        dists_model: nn.Module | None = None,
    ) -> None:
        self.include_learned = include_learned
        self.ssim_model = _VolumetricSSIM()
        if include_learned:
            if lpips_model is None:
                import lpips

                lpips_model = lpips.LPIPS(net="alex")
            if dists_model is None:
                from DISTS_pytorch import DISTS

                dists_model = DISTS()
            self.lpips_model = _freeze(lpips_model)
            self.dists_model = _freeze(dists_model)
        else:
            self.lpips_model = None
            self.dists_model = None

    @staticmethod
    def _validate(prediction: torch.Tensor, target: torch.Tensor) -> None:
        if prediction.shape != target.shape:
            raise ValueError("prediction and target shapes differ")
        if prediction.ndim != 4 or prediction.shape[1] != 1:
            raise ValueError("images must have shape [B,1,H,W]")
        if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
            raise ValueError("images contain non-finite values")
        if (
            prediction.min() < 0
            or prediction.max() > 1
            or target.min() < 0
            or target.max() > 1
        ):
            raise ValueError("images must be in [0,1]")

    @staticmethod
    def _psnr(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse = (prediction - target).square().flatten(1).mean(dim=1)
        return -10.0 * torch.log10(mse)

    def compute(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        self._validate(prediction, target)
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            prediction = prediction.float()
            target = target.float()
            quantized_prediction = (
                torch.round(prediction * 255.0).clamp(0, 255) / 255.0
            )
            quantized_target = torch.round(target * 255.0).clamp(0, 255) / 255.0
            scores = {
                "psnr_float": self._psnr(prediction, target),
                "psnr_uint8": self._psnr(
                    quantized_prediction,
                    quantized_target,
                ),
                "ssim": self.ssim_model(quantized_prediction, target),
            }
            if self.include_learned:
                assert self.lpips_model is not None
                assert self.dists_model is not None
                self.lpips_model.to(prediction.device)
                self.dists_model.to(prediction.device)
                prediction_rgb = quantized_prediction.repeat(1, 3, 1, 1)
                target_rgb = target.repeat(1, 3, 1, 1)
                scores["lpips"] = self.lpips_model(
                    prediction_rgb,
                    target_rgb,
                    normalize=True,
                ).reshape(prediction.shape[0], -1).mean(dim=1)
                scores["dists"] = self.dists_model(
                    prediction_rgb,
                    target_rgb,
                ).reshape(prediction.shape[0], -1).mean(dim=1)
        return scores


class MetricAccumulator:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def update(
        self,
        video_id: str,
        frame_id: str,
        scores: Mapping[str, torch.Tensor | float],
    ) -> None:
        row: dict[str, Any] = {
            "video_id": str(video_id),
            "frame_id": str(frame_id),
        }
        for name, value in scores.items():
            tensor = torch.as_tensor(value).detach().cpu()
            if tensor.numel() != 1:
                raise ValueError("MetricAccumulator.update expects scalar scores")
            row[name] = float(tensor.item())
        self.rows.append(row)

    @staticmethod
    def _mean_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
        metric_names = [
            key
            for key in rows[0]
            if key not in {"video_id", "frame_id"}
        ]
        return {
            name: sum(float(row[name]) for row in rows) / len(rows)
            for name in metric_names
        }

    def summary(self) -> dict[str, Any]:
        if not self.rows:
            raise ValueError("Cannot summarize an empty metric accumulator")
        by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.rows:
            by_video[row["video_id"]].append(row)
        return {
            "frames": list(self.rows),
            "videos": {
                video_id: self._mean_rows(rows)
                for video_id, rows in sorted(by_video.items())
            },
            "pooled": self._mean_rows(self.rows),
            "num_frames": len(self.rows),
            "num_videos": len(by_video),
        }
