import json
from pathlib import Path

import cv2
import torch

from memoir.evaluation.video import ComparisonVideoWriter


def video_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ground_truth = torch.zeros(5, 1, 32, 40)
    for index in range(5):
        ground_truth[index] = index / 4
    baseline = torch.ones_like(ground_truth) * 0.25
    causal = torch.ones_like(ground_truth) * 0.75
    return ground_truth, baseline, causal


def test_comparison_video_has_expected_frame_count_and_dimensions(
    tmp_path: Path,
) -> None:
    output = tmp_path / "comparison.mp4"
    writer = ComparisonVideoWriter(fps=5, label_height=24)
    writer.write(output, *video_tensors())
    capture = cv2.VideoCapture(str(output))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
        assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 5 * 40
        assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 32 + 24
    finally:
        capture.release()


def test_blinded_assignment_is_seeded_and_saved(
    tmp_path: Path,
) -> None:
    writer = ComparisonVideoWriter()
    first_key = tmp_path / "first.json"
    second_key = tmp_path / "second.json"
    writer.write(
        tmp_path / "first.mp4",
        *video_tensors(),
        blinded=True,
        blind_seed=17,
        key_path=first_key,
        video_id="vid_0007",
    )
    writer.write(
        tmp_path / "second.mp4",
        *video_tensors(),
        blinded=True,
        blind_seed=17,
        key_path=second_key,
        video_id="vid_0007",
    )
    assert json.loads(first_key.read_text()) == json.loads(second_key.read_text())
    key = json.loads(first_key.read_text())
    assert {key["A"], key["B"]} == {"baseline", "memoir"}
