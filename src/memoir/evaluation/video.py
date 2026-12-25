from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch


def _frames_to_uint8(frames: torch.Tensor) -> np.ndarray:
    tensor = torch.as_tensor(frames).detach().cpu()
    if tensor.ndim == 4 and tensor.shape[1] == 1:
        tensor = tensor[:, 0]
    if tensor.ndim != 3:
        raise ValueError("video frames must have shape [F,1,H,W] or [F,H,W]")
    if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
        raise ValueError("video frames must be finite and in [0,1]")
    return torch.round(tensor * 255).to(torch.uint8).numpy()


class ComparisonVideoWriter:
    def __init__(
        self,
        *,
        fps: int = 5,
        codec: str = "mp4v",
        label_height: int = 28,
    ) -> None:
        if len(codec) != 4:
            raise ValueError("codec must contain exactly four characters")
        self.fps = fps
        self.codec = codec
        self.label_height = label_height

    def _assignment(
        self,
        *,
        blinded: bool,
        blind_seed: int,
        video_id: str,
    ) -> tuple[tuple[str, str], tuple[str, str]]:
        if not blinded:
            return (
                ("baseline", "memoir"),
                ("Base Interpolator", "MEMOIR"),
            )
        methods = ["baseline", "memoir"]
        random.Random(f"{blind_seed}:{video_id}").shuffle(methods)
        return (tuple(methods), ("A", "B"))

    @staticmethod
    def _labeled_panel(
        image: np.ndarray,
        label: str,
        label_height: int,
    ) -> np.ndarray:
        panel = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        panel = cv2.copyMakeBorder(
            panel,
            label_height,
            0,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(16, 16, 16),
        )
        cv2.putText(
            panel,
            label,
            (5, max(16, label_height - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return panel

    def write(
        self,
        output_path: str | Path,
        ground_truth: torch.Tensor,
        baseline: torch.Tensor,
        memoir: torch.Tensor,
        *,
        acquired_mask: torch.Tensor | None = None,
        blinded: bool = False,
        blind_seed: int = 0,
        key_path: str | Path | None = None,
        video_id: str = "",
    ) -> Path:
        gt = _frames_to_uint8(ground_truth)
        predictions = {
            "baseline": _frames_to_uint8(baseline),
            "memoir": _frames_to_uint8(memoir),
        }
        if any(value.shape != gt.shape for value in predictions.values()):
            raise ValueError("all video sequences must share shape")
        frame_count, height, width = gt.shape
        if acquired_mask is None:
            acquired = torch.arange(frame_count) % 2 == 0
        else:
            acquired = torch.as_tensor(acquired_mask, dtype=torch.bool)
        if acquired.shape != (frame_count,):
            raise ValueError("acquired_mask must have shape [F]")
        acquired_np = acquired.numpy()
        for method in predictions:
            predictions[method] = predictions[method].copy()
            predictions[method][acquired_np] = gt[acquired_np]

        method_order, display_labels = self._assignment(
            blinded=blinded,
            blind_seed=blind_seed,
            video_id=video_id,
        )
        if blinded:
            if key_path is None:
                raise ValueError("key_path is required for blinded videos")
            private_key = Path(key_path)
            private_key.parent.mkdir(parents=True, exist_ok=True)
            private_key.write_text(
                json.dumps(
                    {
                        "video_id": video_id,
                        "seed": blind_seed,
                        "A": method_order[0],
                        "B": method_order[1],
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            private_key.chmod(0o600)

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output),
            cv2.VideoWriter_fourcc(*self.codec),
            float(self.fps),
            (width * 5, height + self.label_height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {output}")
        try:
            for frame_index in range(frame_count):
                first = predictions[method_order[0]][frame_index]
                second = predictions[method_order[1]][frame_index]
                error_first = cv2.absdiff(first, gt[frame_index])
                error_second = cv2.absdiff(second, gt[frame_index])
                panels = [
                    self._labeled_panel(
                        gt[frame_index],
                        "Ground Truth",
                        self.label_height,
                    ),
                    self._labeled_panel(
                        first,
                        display_labels[0],
                        self.label_height,
                    ),
                    self._labeled_panel(
                        second,
                        display_labels[1],
                        self.label_height,
                    ),
                    self._labeled_panel(
                        error_first,
                        f"|{display_labels[0]}-GT|",
                        self.label_height,
                    ),
                    self._labeled_panel(
                        error_second,
                        f"|{display_labels[1]}-GT|",
                        self.label_height,
                    ),
                ]
                writer.write(np.concatenate(panels, axis=1))
        finally:
            writer.release()

        capture = cv2.VideoCapture(str(output))
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Could not reopen written video: {output}")
            observed_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            capture.release()
        if observed_frames != frame_count:
            raise RuntimeError(
                f"Expected {frame_count} video frames, found {observed_frames}"
            )
        return output
