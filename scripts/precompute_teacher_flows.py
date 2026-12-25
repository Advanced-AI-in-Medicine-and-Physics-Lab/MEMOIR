"""Precompute oracle bidirectional RAFT flows used as MEMOIR targets."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import cv2
import torch
import torch.distributed as dist
import torch.nn.functional as F
from accelerate import PartialState
from torch.utils.data import DataLoader, Dataset
from torchvision.models.optical_flow import raft_large
from tqdm import tqdm


FLOW_SIZE = (512, 512)


class TripletDataset(Dataset):
    def __init__(self, root: Path, identifiers: list[str]) -> None:
        self.root = root
        self.identifiers = identifiers

    def __len__(self) -> int:
        return len(self.identifiers)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        identifier = self.identifiers[index]
        directory = self.root / "sequences" / identifier
        frames = []
        for name in ("im1.png", "im2.png", "im3.png"):
            image = cv2.imread(str(directory / name), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(directory / name)
            frames.append(torch.from_numpy(image).float().unsqueeze(0) / 255.0)
        if not (frames[0].shape == frames[1].shape == frames[2].shape):
            raise ValueError(f"Inconsistent dimensions for {identifier}")
        endpoints = torch.stack((frames[0], frames[2]), dim=0)
        return endpoints, frames[1], identifier


class FlowTeacher(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = raft_large(weights=None, progress=False)

    @staticmethod
    def _pad(images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
        height, width = images.shape[-2:]
        pad_height = (8 - height % 8) % 8
        pad_width = (8 - width % 8) % 8
        padding = (
            pad_width // 2,
            pad_width - pad_width // 2,
            0,
            pad_height,
        )
        return F.pad(images, padding, mode="replicate"), padding

    def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        if first.shape[1] == 1:
            first = first.repeat(1, 3, 1, 1)
            second = second.repeat(1, 3, 1, 1)
        first, padding = self._pad(first * 2 - 1)
        second, _ = self._pad(second * 2 - 1)
        with torch.backends.cudnn.flags(enabled=False):
            flow = self.model(first.contiguous(), second.contiguous())[-1]
        left, right, top, bottom = padding
        height, width = flow.shape[-2:]
        return flow[..., top : height - bottom, left : width - right]


def identity_collate(batch):
    return batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test", "all"), default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_identifiers(root: Path, split: str) -> list[str]:
    names = ("train", "test") if split == "all" else (split,)
    identifiers = []
    for name in names:
        path = root / f"tri_{name}list.txt"
        identifiers.extend(line.strip() for line in path.read_text().splitlines() if line.strip())
    return identifiers


def autocast_context(precision: str):
    if precision == "fp32" or not torch.cuda.is_available():
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast("cuda", dtype=dtype)


def save_flow(flow: torch.Tensor, destination: Path, rank: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f".rank{rank}.tmp")
    torch.save(flow.clone(), temporary, _use_new_zipfile_serialization=False)
    os.replace(temporary, destination)


def main() -> None:
    args = parse_args()
    state = PartialState()
    data_root = args.data_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    identifiers = read_identifiers(data_root, args.split)
    shard = identifiers[state.process_index :: state.num_processes]
    loader = DataLoader(
        TripletDataset(data_root, shard),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=identity_collate,
    )

    teacher = FlowTeacher()
    checkpoint = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=True)
    teacher.load_state_dict(checkpoint["flow_model"])
    teacher.to(state.device).eval().requires_grad_(False)

    saved = skipped = 0
    progress = tqdm(loader, disable=not state.is_local_main_process, desc="Teacher flow")
    with torch.inference_mode():
        for samples in progress:
            pending = []
            for endpoints, target, identifier in samples:
                destination = output_root / f"{identifier}.pt"
                if args.force or not destination.is_file():
                    pending.append((endpoints, target, destination))
                else:
                    skipped += 1
            groups: dict[tuple[int, ...], list] = defaultdict(list)
            for sample in pending:
                groups[tuple(sample[0].shape)].append(sample)
            for group in groups.values():
                endpoints = torch.stack([item[0] for item in group]).to(state.device)
                target = torch.stack([item[1] for item in group]).to(state.device)
                batch_size = endpoints.shape[0]
                endpoints = F.interpolate(
                    endpoints.permute(0, 2, 1, 3, 4).reshape(-1, 1, *endpoints.shape[-2:]),
                    size=FLOW_SIZE,
                    mode="bilinear",
                    align_corners=False,
                ).reshape(batch_size, 2, 1, *FLOW_SIZE)
                target = F.interpolate(target, size=FLOW_SIZE, mode="bilinear", align_corners=False)
                first = torch.cat((target, target), dim=0)
                second = torch.cat((endpoints[:, 0], endpoints[:, 1]), dim=0)
                with autocast_context(args.precision):
                    flow = teacher(first, second)
                flow = flow.reshape(2, batch_size, 2, *FLOW_SIZE).permute(1, 0, 2, 3, 4)
                flow = flow.reshape(batch_size, 4, *FLOW_SIZE).half().cpu()
                for item, tensor in zip(group, flow):
                    save_flow(tensor, item[2], state.process_index)
                    saved += 1

    totals = torch.tensor((saved, skipped), device=state.device, dtype=torch.long)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(totals)
    state.wait_for_everyone()
    if state.is_main_process:
        print(f"Teacher flow cache: {output_root}")
        print(f"Saved {totals[0].item()}, skipped {totals[1].item()}")


if __name__ == "__main__":
    main()
