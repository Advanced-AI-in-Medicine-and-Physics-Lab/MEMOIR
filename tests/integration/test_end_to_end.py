from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch
from torch.utils.data import default_collate

from memoir.config import ExperimentConfig
from memoir.data.dataset import CausalTripletDataset
from memoir.data.transforms import SynchronizedTransform
from memoir.training.losses import AdapterLoss
from memoir.training.runner import (
    build_conditioned_model,
    train_one_epoch,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/base.json"


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_real_vjepa_dense_delta_round_trip(tmp_path: Path) -> None:
    config = ExperimentConfig.from_json(CONFIG)
    dataset = CausalTripletDataset(
        root=config.data.triplet_root,
        list_path=config.data.triplet_root / "tri_trainlist.txt",
        flow_cache_root=config.data.flow_cache_root,
        video_ids=["vid_0000", "vid_0001"],
        transform=SynchronizedTransform(crop_size=64, seed=config.seed),
        random_history=False,
        seed=config.seed,
    )
    batch = default_collate(
        [
            dataset[dataset.index_of("vid_0000/0002")],
            dataset[dataset.index_of("vid_0001/0002")],
        ]
    )
    device = torch.device("cuda")
    batch = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }

    model = build_conditioned_model(config).to(device)
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    train_one_epoch(
        model,
        [batch],
        optimizer,
        AdapterLoss(1.0, 0.2, 0.0),
    )
    assert model.injector.gate.detach().abs() > 0

    model.eval()
    torch.manual_seed(91)
    with torch.inference_mode():
        expected = model(
            history=batch["history"],
            history_valid=batch["history_valid"],
            history_offsets=batch["history_offsets"],
            endpoints=batch["endpoints"],
            num_inference_steps=1,
        )[0].cpu()
    delta_path = tmp_path / "dense_delta.pt"
    torch.save(model.delta_state_dict(), delta_path)

    del optimizer, trainable, model
    gc.collect()
    torch.cuda.empty_cache()

    restored = build_conditioned_model(config).to(device).eval()
    restored.load_delta_state_dict(
        torch.load(delta_path, map_location="cpu", weights_only=False)
    )
    torch.manual_seed(91)
    with torch.inference_mode():
        actual = restored(
            history=batch["history"],
            history_valid=batch["history_valid"],
            history_offsets=batch["history_offsets"],
            endpoints=batch["endpoints"],
            num_inference_steps=1,
        )[0].cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
