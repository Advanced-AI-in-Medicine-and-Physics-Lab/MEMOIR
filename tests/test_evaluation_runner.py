from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from memoir.evaluation.metrics import FrameMetrics
from memoir.evaluation.runner import (
    classify_high_motion,
    classify_history_bin,
    evaluate,
    paired_video_bootstrap,
    retain_recent_history,
)


@pytest.fixture
def fake_video(tmp_path):
    path = tmp_path / "video.mp4"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        5,
        (32, 32),
    )
    assert writer.isOpened()
    for index in range(7):
        frame = np.full((32, 32, 3), index * 30, dtype=np.uint8)
        frame[8:16, 4 + index : 12 + index] = 255
        writer.write(frame)
    writer.release()
    return path


class FakeBaseline(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.calls = 0

    def forward(self, endpoints, **kwargs):
        del kwargs
        self.calls += 1
        prediction = endpoints.mean(dim=2)
        return prediction, torch.zeros(
            endpoints.shape[0],
            4,
            *endpoints.shape[-2:],
        )


class FakeConditioned(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.adapter = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        *,
        history_valid,
        endpoints,
        **kwargs,
    ):
        del kwargs
        prediction = endpoints.mean(dim=2)
        active = (history_valid.sum(dim=1) >= 2)[:, None, None, None]
        prediction = prediction + active * self.adapter
        return prediction, torch.zeros(
            endpoints.shape[0],
            4,
            *endpoints.shape[-2:],
        )


def fake_config():
    return SimpleNamespace(
        seed=20260724,
        interpolator=SimpleNamespace(inference_steps=1),
        evaluation=SimpleNamespace(
            fps=5,
            save_videos=False,
            psnr_floor_db=-0.1,
        ),
    )


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (1, "cold_start"),
        (2, "history_2_3"),
        (3, "history_2_3"),
        (4, "history_4_7"),
        (7, "history_4_7"),
        (8, "history_8"),
    ],
)
def test_history_bins(count: int, expected: str) -> None:
    assert classify_history_bin(count) == expected


def test_high_motion_includes_threshold_boundary() -> None:
    assert classify_high_motion(0.25, 0.25)
    assert not classify_high_motion(0.24, 0.25)


@pytest.mark.parametrize(
    ("visible_count", "expected"),
    [
        (0, [False] * 8),
        (2, [False] * 6 + [True] * 2),
        (4, [False] * 4 + [True] * 4),
        (8, [True] * 8),
    ],
)
def test_retain_recent_history_masks_full_history(
    visible_count: int,
    expected: list[bool],
) -> None:
    valid = torch.ones(1, 8, dtype=torch.bool)

    observed = retain_recent_history(valid, visible_count)

    assert observed.tolist() == [expected]


def test_retain_recent_history_counts_only_valid_entries() -> None:
    valid = torch.tensor([[False, True, False, True, True]])

    observed = retain_recent_history(valid, 2)

    assert observed.tolist() == [[False, False, False, True, True]]


def test_retain_recent_history_rejects_invalid_count() -> None:
    with pytest.raises(ValueError, match="visible_count"):
        retain_recent_history(torch.ones(1, 8, dtype=torch.bool), 9)


def test_runner_emits_one_row_per_odd_frame(fake_video) -> None:
    result = evaluate(
        fake_config(),
        FakeBaseline(),
        FakeConditioned(),
        [fake_video],
        metrics=FrameMetrics(include_learned=False),
        bootstrap_draws=100,
    )
    assert len(result.frame_rows) == (result.frame_count - 1) // 2
    assert [row["source_frame_index"] for row in result.frame_rows] == [1, 3, 5]
    assert result.frame_rows[0]["history_bin"] == "cold_start"
    assert "high_motion_threshold" in result.summary


def test_video_bootstrap_is_deterministic() -> None:
    rows = [
        {
            "video_id": f"v{video}",
            "baseline_lpips": 0.2,
            "conditioned_lpips": 0.1 + video * 0.01,
        }
        for video in range(4)
    ]
    first = paired_video_bootstrap(rows, draws=100, seed=7)
    second = paired_video_bootstrap(rows, draws=100, seed=7)
    assert first == second
    assert first["lpips"]["upper"] < 0


def test_baseline_only_evaluation_reuses_each_prediction(fake_video) -> None:
    baseline = FakeBaseline()
    result = evaluate(
        fake_config(),
        baseline,
        baseline,
        [fake_video],
        metrics=FrameMetrics(include_learned=False),
        bootstrap_draws=20,
    )
    assert baseline.calls == len(result.frame_rows)


def test_evaluation_batches_frames_without_changing_rows(fake_video) -> None:
    baseline = FakeBaseline()
    result = evaluate(
        fake_config(),
        baseline,
        baseline,
        [fake_video],
        metrics=FrameMetrics(include_learned=False),
        bootstrap_draws=20,
        batch_size=2,
    )
    assert baseline.calls == 2
    assert [row["source_frame_index"] for row in result.frame_rows] == [1, 3, 5]
    assert result.summary["inference"] == {
        "batch_size": 2,
        "inference_steps": 1,
        "resize_to_fit": False,
    }
