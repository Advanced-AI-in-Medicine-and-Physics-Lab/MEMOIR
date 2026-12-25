from __future__ import annotations

from pathlib import Path
from typing import Collection

import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, get_worker_info

from .index import CausalSampleIndex, build_causal_index
from .transforms import SynchronizedTransform


def _load_grayscale(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return torch.from_numpy(image).to(dtype=torch.float32).unsqueeze(0) / 255.0


def _resize_flow(
    flow: torch.Tensor,
    output_size: tuple[int, int],
) -> torch.Tensor:
    input_height, input_width = flow.shape[-2:]
    output_height, output_width = output_size
    if (input_height, input_width) == output_size:
        return flow
    resized = F.interpolate(
        flow.unsqueeze(0),
        size=output_size,
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    scales = flow.new_tensor(
        [output_width / input_width, output_height / input_height] * 2
    ).view(4, 1, 1)
    return resized * scales


class CausalTripletDataset(Dataset):
    def __init__(
        self,
        *,
        root: str | Path,
        list_path: str | Path,
        flow_cache_root: str | Path,
        history_length: int = 8,
        video_ids: Collection[str] | None = None,
        transform: SynchronizedTransform | None = None,
        random_history: bool = False,
        load_target: bool = True,
        seed: int = 0,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.flow_cache_root = Path(flow_cache_root).expanduser().resolve()
        samples = build_causal_index(
            self.root,
            list_path,
            history_length=history_length,
        )
        selected_videos = None if video_ids is None else set(video_ids)
        self.samples = [
            sample
            for sample in samples
            if selected_videos is None or sample.video_id in selected_videos
        ]
        if not self.samples:
            raise ValueError("Dataset selection contains no causal samples")
        self.history_length = history_length
        self.transform = transform
        self.random_history = random_history
        self.load_target = load_target
        self.seed = seed
        self._generator: torch.Generator | None = None
        self._generator_seed: int | None = None
        self._sample_positions = {
            sample.sample_id: index for index, sample in enumerate(self.samples)
        }

    def __len__(self) -> int:
        return len(self.samples)

    def index_of(self, sample_id: str) -> int:
        try:
            return self._sample_positions[sample_id]
        except KeyError as error:
            raise KeyError(f"Unknown sample: {sample_id}") from error

    def _worker_generator(self) -> torch.Generator:
        worker = get_worker_info()
        generator_seed = self.seed if worker is None else worker.seed
        if self._generator is None or self._generator_seed != generator_seed:
            self._generator = torch.Generator().manual_seed(generator_seed)
            self._generator_seed = generator_seed
        return self._generator

    def _select_history(
        self,
        sample: CausalSampleIndex,
        generator: torch.Generator,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[Path, ...]]:
        count = len(sample.history_paths)
        retained = count
        if self.random_history and count > 1:
            retained = int(torch.randint(1, count + 1, (), generator=generator))
        return (
            sample.history_sequence_indices[-retained:],
            sample.time_offsets[-retained:],
            sample.history_paths[-retained:],
        )

    def _load_teacher_flow(self, sample: CausalSampleIndex) -> torch.Tensor:
        path = (
            self.flow_cache_root
            / sample.video_id
            / f"{sample.sequence_index:04d}.pt"
        )
        if not path.is_file():
            raise FileNotFoundError(f"Missing teacher flow: {path}")
        flow = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(flow, torch.Tensor) or flow.ndim != 3 or flow.shape[0] != 4:
            shape = getattr(flow, "shape", None)
            raise ValueError(
                f"Invalid teacher flow at {path}: expected [4,H,W], got {shape}"
            )
        return flow.to(dtype=torch.float32)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sample = self.samples[index]
        generator = self._worker_generator()
        history_indices, history_offsets, history_paths = self._select_history(
            sample,
            generator,
        )
        real_history = [_load_grayscale(path) for path in history_paths]
        pad_count = self.history_length - len(real_history)
        history = torch.stack(
            [real_history[0]] * pad_count + real_history,
            dim=0,
        )
        history_valid = torch.tensor(
            [False] * pad_count + [True] * len(real_history),
            dtype=torch.bool,
        )
        history_offsets_tensor = torch.tensor(
            [history_offsets[0]] * pad_count + list(history_offsets),
            dtype=torch.float32,
        )

        left = _load_grayscale(sample.left_endpoint_path)
        target = _load_grayscale(sample.target_path) if self.load_target else None
        right = _load_grayscale(sample.right_endpoint_path)
        flow = self._load_teacher_flow(sample)
        image_size = left.shape[-2:]
        images_to_check = [*real_history, right]
        if target is not None:
            images_to_check.append(target)
        if any(image.shape[-2:] != image_size for image in images_to_check):
            raise ValueError(f"Inconsistent image dimensions for {sample.sample_id}")
        if flow.shape[-2:] != image_size:
            flow = _resize_flow(flow, image_size)

        auxiliary_frames = [left.unsqueeze(0)]
        if target is not None:
            auxiliary_frames.append(target.unsqueeze(0))
        auxiliary_frames.append(right.unsqueeze(0))
        all_frames = torch.cat([history, *auxiliary_frames], dim=0)
        if self.transform is not None:
            all_frames, flow = self.transform(
                all_frames,
                flow,
                generator=generator,
            )
        history = all_frames[: self.history_length]
        if self.load_target:
            left, target, right = all_frames[self.history_length :]
        else:
            left, right = all_frames[self.history_length :]
        endpoints = torch.stack([left, right], dim=1)

        result = {
            "history": history,
            "history_valid": history_valid,
            "history_offsets": history_offsets_tensor,
            "endpoints": endpoints,
            "teacher_flow": flow,
            "sample_id": sample.sample_id,
            "real_history_source_indices": torch.tensor(
                [history_indices[0]] * pad_count + list(history_indices),
                dtype=torch.int64,
            ),
        }
        if target is not None:
            result["target"] = target
        return result
