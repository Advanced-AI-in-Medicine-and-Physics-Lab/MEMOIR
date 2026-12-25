from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class CausalSampleIndex:
    sample_id: str
    video_id: str
    sequence_index: int
    target_sequence_index: int
    history_sequence_indices: tuple[int, ...]
    time_offsets: tuple[int, ...]
    history_paths: tuple[Path, ...]
    left_endpoint_path: Path
    target_path: Path
    right_endpoint_path: Path


def _parse_sample_id(value: str) -> tuple[str, int]:
    parts = value.strip().split("/")
    if len(parts) != 2 or not parts[0]:
        raise ValueError(f"Invalid triplet identifier: {value!r}")
    try:
        sequence_index = int(parts[1])
    except ValueError as error:
        raise ValueError(f"Invalid triplet identifier: {value!r}") from error
    if sequence_index < 0:
        raise ValueError(f"Negative triplet index: {value!r}")
    return parts[0], sequence_index


def _validate_contiguous(
    video_id: str,
    sequence_indices: Sequence[int],
) -> None:
    expected = list(range(sequence_indices[0], sequence_indices[-1] + 1))
    if list(sequence_indices) != expected:
        raise ValueError(f"Triplets for {video_id} are not contiguous")


def _triplet_paths(root: Path, video_id: str, sequence_index: int) -> tuple[Path, ...]:
    directory = root / "sequences" / video_id / f"{sequence_index:04d}"
    paths = tuple(directory / f"im{image_index}.png" for image_index in range(1, 4))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing triplet file(s) for {video_id}/{sequence_index:04d}: "
            + ", ".join(missing)
        )
    return paths


def build_causal_index(
    root: str | Path,
    list_path: str | Path,
    history_length: int = 8,
) -> list[CausalSampleIndex]:
    if history_length < 1:
        raise ValueError("history_length must be positive")
    dataset_root = Path(root).expanduser().resolve()
    identifiers = [
        line.strip()
        for line in Path(list_path).expanduser().resolve().read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    if not identifiers:
        raise ValueError("Triplet list is empty")

    by_video: dict[str, list[int]] = defaultdict(list)
    for identifier in identifiers:
        video_id, sequence_index = _parse_sample_id(identifier)
        by_video[video_id].append(sequence_index)

    samples = []
    for video_id in sorted(by_video):
        sequence_indices = sorted(by_video[video_id])
        if len(sequence_indices) != len(set(sequence_indices)):
            raise ValueError(f"Duplicate triplets found for {video_id}")
        _validate_contiguous(video_id, sequence_indices)
        available = set(sequence_indices)
        paths_by_index = {
            sequence_index: _triplet_paths(
                dataset_root,
                video_id,
                sequence_index,
            )
            for sequence_index in sequence_indices
        }
        for sequence_index in sequence_indices:
            if sequence_index % 2:
                continue
            history_indices = tuple(
                index
                for index in range(
                    max(sequence_indices[0], sequence_index - 2 * (history_length - 1)),
                    sequence_index + 1,
                    2,
                )
                if index in available and index % 2 == 0
            )
            if not history_indices:
                raise ValueError(
                    f"No causal even anchor for {video_id}/{sequence_index:04d}"
                )
            left, target, right = paths_by_index[sequence_index]
            samples.append(
                CausalSampleIndex(
                    sample_id=f"{video_id}/{sequence_index:04d}",
                    video_id=video_id,
                    sequence_index=sequence_index,
                    target_sequence_index=sequence_index,
                    history_sequence_indices=history_indices,
                    time_offsets=tuple(
                        index - (sequence_index + 1)
                        for index in history_indices
                    ),
                    history_paths=tuple(
                        paths_by_index[index][0] for index in history_indices
                    ),
                    left_endpoint_path=left,
                    target_path=target,
                    right_endpoint_path=right,
                )
            )
    return samples
