from pathlib import Path

from torch.utils.data import DataLoader

import numpy as np
import torch
from PIL import Image

from memoir.data.dataset import CausalTripletDataset
from memoir.data.transforms import SynchronizedTransform


def causal_dataset(
    root: Path,
    *,
    random_history: bool = False,
    seed: int = 0,
) -> CausalTripletDataset:
    return CausalTripletDataset(
        root=root,
        list_path=root / "tri_trainlist.txt",
        flow_cache_root=root.parent / "flows",
        random_history=random_history,
        seed=seed,
    )


def test_training_history_truncation_never_reveals_odd_frames(
    fake_triplet_root: Path,
) -> None:
    dataset = causal_dataset(fake_triplet_root, random_history=True, seed=11)
    sample = dataset[dataset.index_of("vid_0000/0016")]
    assert 1 <= int(sample["history_valid"].sum()) <= 8
    assert all(
        int(index) % 2 == 0
        for index in sample["real_history_source_indices"]
    )


def test_changing_frames_after_right_endpoint_cannot_change_sample(
    fake_triplet_root: Path,
) -> None:
    dataset = causal_dataset(fake_triplet_root)
    before = dataset[4]
    future = (
        fake_triplet_root
        / "sequences"
        / "vid_0000"
        / "0019"
        / "im2.png"
    )
    Image.fromarray(np.full((24, 24), 255, dtype=np.uint8)).save(future)
    after = dataset[4]
    for key in ("history", "endpoints", "target"):
        torch.testing.assert_close(before[key], after[key])


def test_cold_start_is_left_padded_and_marked_invalid(
    fake_triplet_root: Path,
) -> None:
    sample = causal_dataset(fake_triplet_root)[0]
    assert sample["history"].shape == (8, 1, 24, 24)
    assert sample["history_valid"].tolist() == [
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    ]
    torch.testing.assert_close(sample["history"][0], sample["history"][-1])


def test_dataset_rejects_invalid_teacher_flow_shape(
    fake_triplet_root: Path,
) -> None:
    torch.save(
        torch.zeros(2, 24, 24),
        fake_triplet_root.parent / "flows" / "vid_0000" / "0000.pt",
    )
    dataset = causal_dataset(fake_triplet_root)
    try:
        dataset[0]
    except ValueError as error:
        assert "teacher flow" in str(error)
    else:
        raise AssertionError("invalid teacher flow was accepted")


def test_dataset_resizes_cached_flow_before_synchronized_transform(
    fake_triplet_root: Path,
) -> None:
    flow = torch.zeros(4, 12, 8)
    flow[0] = 1.0
    flow[1] = 2.0
    flow[2] = 3.0
    flow[3] = 4.0
    torch.save(
        flow,
        fake_triplet_root.parent / "flows" / "vid_0000" / "0000.pt",
    )

    transform = SynchronizedTransform(
        crop_size=16,
        horizontal_flip_probability=1.0,
        vertical_flip_probability=1.0,
        seed=7,
    )
    dataset = CausalTripletDataset(
        root=fake_triplet_root,
        list_path=fake_triplet_root / "tri_trainlist.txt",
        flow_cache_root=fake_triplet_root.parent / "flows",
        transform=transform,
    )
    sample = dataset[0]

    assert sample["teacher_flow"].shape == (4, 16, 16)
    expected = torch.tensor([-3.0, -4.0, -9.0, -8.0]).view(4, 1, 1)
    torch.testing.assert_close(
        sample["teacher_flow"],
        expected.expand(4, 16, 16),
    )


def test_flow_only_dataset_skips_loading_target(
    fake_triplet_root: Path,
) -> None:
    dataset = CausalTripletDataset(
        root=fake_triplet_root,
        list_path=fake_triplet_root / "tri_trainlist.txt",
        flow_cache_root=fake_triplet_root.parent / "flows",
        load_target=False,
    )
    dataset.samples[0].target_path.unlink()

    sample = dataset[0]

    assert "target" not in sample
    assert sample["endpoints"].shape == (1, 2, 24, 24)
    assert sample["teacher_flow"].shape == (4, 24, 24)


def test_dataset_metadata_collates_at_batch_size_four(
    fake_triplet_root: Path,
) -> None:
    dataset = causal_dataset(fake_triplet_root, random_history=True, seed=3)
    batch = next(iter(DataLoader(dataset, batch_size=4, shuffle=False)))
    assert batch["real_history_source_indices"].shape == (4, 8)
