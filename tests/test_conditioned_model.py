from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from memoir.conditioning.adapters import (
    DenseTemporalAdapter,
    SpatiotemporalTokenAdapter,
)
from memoir.conditioning.controls import RawHistoryEncoder
from memoir.conditioning.injector import (
    ContextInjector,
    MultiscaleContextInjector,
)
from memoir.conditioning.model import MEMOIR
from memoir.conditioning.types import VideoTokenBatch


class FakeHistoryEncoder(nn.Module):
    def __init__(self, channels: int = 8) -> None:
        super().__init__()
        self.channels = channels

    def forward(
        self,
        history: torch.Tensor,
        history_valid: torch.Tensor,
    ) -> VideoTokenBatch:
        pooled = F.adaptive_avg_pool2d(
            history[:, :, 0].reshape(-1, 1, *history.shape[-2:]),
            (4, 4),
        ).reshape(history.shape[0], history.shape[1], 4, 4, 1)
        tokens = pooled.expand(-1, -1, -1, -1, self.channels)
        return VideoTokenBatch(
            tokens=tokens,
            temporal_size=history.shape[1],
            spatial_size=(4, 4),
            valid_mask=history_valid,
        )


class TinyBackbone(nn.Module):
    def __init__(self, context_channels: int = 8) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.25))
        self.model = nn.Linear(1, 1)
        self.context_channels = context_channels
        self.last_context = "not-called"

    @staticmethod
    def inference_resolution(
        input_hw: tuple[int, int],
        *,
        resize_to_fit: bool = False,
        pad_to_fit_unet: bool = False,
    ) -> tuple[int, int]:
        del pad_to_fit_unet
        if resize_to_fit:
            return tuple(size // 2 for size in input_hw)
        return input_hw

    def forward(
        self,
        endpoints: torch.Tensor,
        *,
        context: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del kwargs
        self.last_context = context
        prediction = endpoints.mean(dim=2) * self.weight
        if context is not None:
            contribution = F.interpolate(
                context.mean(dim=1, keepdim=True),
                size=prediction.shape[-2:],
                mode="nearest",
            )
            prediction = prediction + contribution
        flows = torch.zeros(
            endpoints.shape[0],
            4,
            *endpoints.shape[-2:],
            device=endpoints.device,
        )
        return prediction, flows


def fake_causal_batch(valid_count: int = 8) -> dict[str, torch.Tensor]:
    valid = torch.tensor(
        [[False] * (8 - valid_count) + [True] * valid_count]
    )
    return {
        "history": torch.rand(1, 8, 1, 32, 32),
        "history_valid": valid,
        "history_offsets": torch.tensor(
            [[-15, -13, -11, -9, -7, -5, -3, -1]],
            dtype=torch.float32,
        ),
        "endpoints": torch.rand(1, 1, 2, 32, 32),
    }


def tiny_conditioned_memoir(
    gate_value: float = 0.0,
    *,
    train_backbone: bool = False,
) -> MEMOIR:
    injector = ContextInjector(
        input_channels=8,
        output_channels=8,
        reduction_factor=4,
        num_groups=4,
    )
    injector.gate.data.fill_(gate_value)
    return MEMOIR(
        backbone=TinyBackbone(),
        history_encoder=FakeHistoryEncoder(),
        adapter=DenseTemporalAdapter(8, 8, 2),
        injector=injector,
        base_checkpoint_sha256="base-hash",
        train_backbone=train_backbone,
    )


def test_zero_gate_matches_backbone() -> None:
    model = tiny_conditioned_memoir()
    batch = fake_causal_batch(valid_count=8)
    expected = model.backbone(batch["endpoints"])[0]
    actual = model(**batch)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_resize_to_fit_builds_context_at_backbone_inference_resolution() -> None:
    model = tiny_conditioned_memoir(gate_value=1.0)

    model(**fake_causal_batch(), resize_to_fit=True)

    assert isinstance(model.backbone.last_context, torch.Tensor)
    assert model.backbone.last_context.shape[-2:] == (4, 4)


def test_one_anchor_forces_context_off() -> None:
    model = tiny_conditioned_memoir(gate_value=2.0)
    batch = fake_causal_batch(valid_count=1)
    assert model.compute_active_mask(batch["history_valid"]).item() is False
    model(**batch)
    assert model.backbone.last_context is None


def test_only_context_stack_has_trainable_parameters() -> None:
    model = tiny_conditioned_memoir()
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    assert any(parameter.requires_grad for parameter in model.adapter.parameters())
    assert any(parameter.requires_grad for parameter in model.injector.parameters())


def test_diffusion_backbone_can_be_trained_with_context_stack() -> None:
    model = tiny_conditioned_memoir(train_backbone=True)
    assert all(parameter.requires_grad for parameter in model.backbone.model.parameters())
    assert not model.backbone.weight.requires_grad
    assert "backbone_model.weight" in model.trainable_state_dict()


def test_trainable_delta_checks_base_checkpoint_hash() -> None:
    model = tiny_conditioned_memoir()
    delta = model.delta_state_dict()
    clone = tiny_conditioned_memoir()
    clone.load_delta_state_dict(delta)
    bad_delta = dict(delta)
    bad_delta["base_checkpoint_sha256"] = "wrong"
    try:
        clone.load_delta_state_dict(bad_delta)
    except RuntimeError as error:
        assert "checkpoint hash" in str(error)
    else:
        raise AssertionError("delta with wrong base hash was accepted")


def test_raw_history_can_serve_as_complete_adapter_stack() -> None:
    injector = ContextInjector(
        input_channels=8,
        output_channels=8,
        reduction_factor=4,
        num_groups=4,
    )
    injector.gate.data.fill_(1.0)
    model = MEMOIR(
        backbone=TinyBackbone(),
        history_encoder=None,
        adapter=RawHistoryEncoder(
            output_dim=8,
            width=8,
            num_heads=2,
            patch_size=8,
        ),
        injector=injector,
        base_checkpoint_sha256="base-hash",
    )
    model(**fake_causal_batch())
    assert isinstance(model.backbone.last_context, torch.Tensor)


def test_training_mode_reaches_frozen_interpolator_backbone() -> None:
    model = tiny_conditioned_memoir()
    model.train()
    assert model.backbone.training
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())


def test_multiscale_injector_preserves_temporal_memory_and_activity() -> None:
    adapter = SpatiotemporalTokenAdapter(8, 8)
    batch = fake_causal_batch(valid_count=8)
    tokens = FakeHistoryEncoder()(batch["history"], batch["history_valid"])
    condition = adapter(tokens, batch["history_offsets"])
    injector = MultiscaleContextInjector(
        input_channels=8,
        num_groups=4,
    )

    context = injector(
        condition,
        target_hw=(32, 32),
        active_mask=torch.tensor([True]),
    )

    assert context["memory"].shape == (1, 8, 8, 4, 4)
    assert context["valid_mask"].shape == (1, 8)
    assert context["active_mask"].tolist() == [True]


def test_multiscale_injector_projection_gradient_matches_parameter_layout() -> None:
    adapter = SpatiotemporalTokenAdapter(8, 8)
    batch = fake_causal_batch(valid_count=8)
    tokens = FakeHistoryEncoder()(batch["history"], batch["history_valid"])
    condition = adapter(tokens, batch["history_offsets"])
    injector = MultiscaleContextInjector(
        input_channels=8,
        num_groups=4,
    )

    memory = injector(
        condition,
        target_hw=(32, 32),
        active_mask=torch.tensor([True]),
    )["memory"]
    memory.square().mean().backward()

    gradient = injector.projection.weight.grad
    assert gradient is not None
    assert gradient.stride() == injector.projection.weight.stride()
