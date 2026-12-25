from pathlib import Path

import torch

from memoir.training.checkpointing import DeltaCheckpointManager


def test_checkpoint_selection_enforces_psnr_floor() -> None:
    manager = DeltaCheckpointManager(
        baseline_psnr=34.0,
        psnr_floor_db=-0.1,
    )
    assert not manager.is_eligible(
        {"psnr_float": 33.89, "lpips": 0.01, "dists": 0.01}
    )
    assert manager.is_eligible(
        {"psnr_float": 33.90, "lpips": 0.06, "dists": 0.05}
    )


def test_lower_lpips_wins_then_lower_dists_breaks_tie() -> None:
    manager = DeltaCheckpointManager(
        baseline_psnr=34.0,
        psnr_floor_db=-0.1,
    )
    assert manager.consider_metrics(
        {"psnr_float": 34.0, "lpips": 0.07, "dists": 0.06}
    )
    assert manager.consider_metrics(
        {"psnr_float": 34.0, "lpips": 0.06, "dists": 0.08}
    )
    assert manager.consider_metrics(
        {"psnr_float": 34.0, "lpips": 0.06, "dists": 0.07}
    )
    assert not manager.consider_metrics(
        {"psnr_float": 34.2, "lpips": 0.06, "dists": 0.08}
    )


def test_delta_checkpoint_save_is_atomic_and_loadable(tmp_path: Path) -> None:
    path = tmp_path / "best.pt"
    state = {
        "format_version": 1,
        "base_checkpoint_sha256": "abc",
        "adapter": {"weight": torch.ones(2)},
    }
    DeltaCheckpointManager(34.0, -0.1).save_delta(path, state)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    assert loaded["base_checkpoint_sha256"] == "abc"
    assert not (tmp_path / "best.pt.tmp").exists()
