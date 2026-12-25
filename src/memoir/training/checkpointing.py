from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import torch


class DeltaCheckpointManager:
    def __init__(
        self,
        baseline_psnr: float,
        psnr_floor_db: float,
    ) -> None:
        self.baseline_psnr = float(baseline_psnr)
        self.psnr_floor_db = float(psnr_floor_db)
        self.best_metrics: dict[str, float] | None = None

    @staticmethod
    def _values(metrics: Mapping[str, float]) -> tuple[float, float, float]:
        values = tuple(
            float(metrics[name])
            for name in ("psnr_float", "lpips", "dists")
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("checkpoint metrics must be finite")
        return values

    def is_eligible(self, metrics: Mapping[str, float]) -> bool:
        psnr, _, _ = self._values(metrics)
        return psnr >= self.baseline_psnr + self.psnr_floor_db

    def consider_metrics(self, metrics: Mapping[str, float]) -> bool:
        if not self.is_eligible(metrics):
            return False
        _, lpips_value, dists_value = self._values(metrics)
        rank = (lpips_value, dists_value)
        if self.best_metrics is not None:
            best_rank = (
                self.best_metrics["lpips"],
                self.best_metrics["dists"],
            )
            if rank >= best_rank:
                return False
        self.best_metrics = {
            name: float(value) for name, value in metrics.items()
        }
        return True

    @staticmethod
    def save_delta(
        path: str | Path,
        state: Mapping[str, Any],
    ) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        torch.save(dict(state), temporary)
        temporary.replace(output)
