from __future__ import annotations

import torch

from memoir.backbones.vessel import VesselUNet, load_vessel_backbone
from memoir.training.losses import AdapterLoss


def test_vessel_checkpoint_round_trip(tmp_path) -> None:
    model = VesselUNet(base_channels=8, depth=2)
    checkpoint = tmp_path / "vessel.pth"
    torch.save(
        {
            "model": model.state_dict(),
            "model_cfg": {
                "in_channels": 1,
                "out_channels": 1,
                "base_channels": 8,
                "depth": 2,
            },
            "epoch": 3,
        },
        checkpoint,
    )

    restored, metadata = load_vessel_backbone(checkpoint)

    assert restored.base_channels == 8
    assert restored.depth == 2
    assert metadata["epoch"] == 3
    assert all(not parameter.requires_grad for parameter in restored.parameters())


def test_vessel_loss_requires_and_uses_frame_prediction() -> None:
    vessel = VesselUNet(base_channels=8, depth=2)
    loss = AdapterLoss(
        lambda_flow=1.0,
        lambda_charbonnier=0.0,
        lambda_lpips=0.0,
        lambda_vessel=0.5,
        vessel_model=vessel,
        vessel_feature_layers=(0, 1),
        vessel_feature_weights=(1.0, 2.0),
    )
    predicted_frame = torch.rand(2, 1, 16, 16, requires_grad=True)
    target = torch.rand_like(predicted_frame)
    predicted_flows = torch.zeros(2, 4, 16, 16, requires_grad=True)

    breakdown = loss(
        {"pred_flows": predicted_flows, "pred_frame": predicted_frame},
        {"teacher_flow": torch.ones_like(predicted_flows), "target": target},
    )

    assert loss.requires_image_prediction is True
    assert breakdown.vessel_perception.item() > 0
    torch.testing.assert_close(
        breakdown.weighted_vessel,
        0.5 * breakdown.vessel_perception,
    )
    breakdown.total.backward()
    assert predicted_frame.grad is not None
    assert all(parameter.grad is None for parameter in vessel.parameters())
