from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


@pytest.fixture
def fake_triplet_root(tmp_path: Path) -> Path:
    root = tmp_path / "vimeo_triplet"
    sequence_root = root / "sequences"
    flow_root = tmp_path / "flows"
    entries = []
    for video_number in range(2):
        video_id = f"vid_{video_number:04d}"
        for sequence_index in range(20):
            sample_id = f"{video_id}/{sequence_index:04d}"
            entries.append(sample_id)
            triplet_dir = sequence_root / sample_id
            triplet_dir.mkdir(parents=True)
            for image_number, source_index in enumerate(
                range(sequence_index, sequence_index + 3),
                start=1,
            ):
                image = np.full(
                    (24, 24),
                    source_index + 20 * video_number,
                    dtype=np.uint8,
                )
                image[7, 11] = 255
                Image.fromarray(image).save(triplet_dir / f"im{image_number}.png")
            flow_path = flow_root / video_id / f"{sequence_index:04d}.pt"
            flow_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(torch.zeros(4, 24, 24), flow_path)
    (root / "tri_trainlist.txt").write_text(
        "\n".join(entries) + "\n",
        encoding="utf-8",
    )
    return root
