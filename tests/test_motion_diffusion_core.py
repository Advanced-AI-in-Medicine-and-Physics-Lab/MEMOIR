import pytest
import torch

from memoir.backbones.motion_diffusion.model import MotionDiffusionInterpolator
from memoir.backbones.motion_diffusion.unet import ConvexUpUNet2DModel


def tiny_unet() -> ConvexUpUNet2DModel:
    return ConvexUpUNet2DModel(
        sample_size=None,
        in_channels=1,
        out_channels=4,
        down_block_types=("DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D"),
        block_out_channels=(32, 32),
        add_attention=False,
        norm_num_groups=8,
        gradual_stem=True,
        reduction_factor=4,
        stem_stage_channels=(32, 32),
        flow_stem_stage_channels=(32, 32),
    )


def multiscale_unet() -> ConvexUpUNet2DModel:
    model = ConvexUpUNet2DModel(
        sample_size=None,
        in_channels=1,
        out_channels=4,
        down_block_types=("DownBlock2D",) * 4,
        up_block_types=("UpBlock2D",) * 4,
        block_out_channels=(32, 32, 64, 64),
        add_attention=False,
        norm_num_groups=8,
        gradual_stem=True,
        reduction_factor=4,
        stem_stage_channels=(32, 32),
        flow_stem_stage_channels=(32, 32),
    )
    model.enable_multiscale_context(
        context_channels=8,
        attention_dim=32,
        num_heads=4,
        max_memory_grid=4,
    )
    return model


def tiny_interpolator() -> MotionDiffusionInterpolator:
    return MotionDiffusionInterpolator(
        synth_model=None,
        dims=(32, 32),
        T=10,
        in_channels=1,
        use_attn=False,
        gradual_stem=True,
        reduction_factor=4,
        stem_stage_channels=(32, 32),
        flow_stem_stage_channels=(32, 32),
    )


def test_context_none_does_not_change_memoir_state_keys() -> None:
    model = tiny_interpolator().train()
    keys_before = tuple(model.state_dict())
    endpoints = torch.rand(1, 1, 2, 32, 32)
    target_flow = torch.rand(1, 4, 32, 32)
    torch.manual_seed(7)
    loss = model(endpoints, target=target_flow, context=None)
    assert loss.ndim == 0
    assert tuple(model.state_dict()) == keys_before


def test_training_aux_can_skip_synthesis() -> None:
    model = tiny_interpolator().train()
    endpoints = torch.rand(1, 1, 2, 32, 32)
    target_flow = torch.rand(1, 4, 32, 32)

    output = model(
        endpoints,
        target=target_flow,
        return_aux=True,
        synthesize_aux_frame=False,
    )

    assert set(output) == {"flow_loss", "pred_flows"}


def test_unet_accepts_matching_context() -> None:
    unet = tiny_unet()
    sample = torch.randn(2, 6, 32, 32)
    context = torch.randn(2, 32, 8, 8)
    output = unet(sample, torch.tensor([1, 1]), context=context).sample
    assert output.shape == (2, 4, 32, 32)


def test_unet_rejects_wrong_context_shape() -> None:
    unet = tiny_unet()
    sample = torch.randn(2, 6, 32, 32)
    with pytest.raises(ValueError, match="context shape"):
        unet(sample, torch.tensor([1, 1]), context=torch.randn(2, 7, 8, 8))


def multiscale_context(
    *,
    active: bool = True,
    memory: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if memory is None:
        memory = torch.randn(2, 4, 8, 6, 6)
    if valid_mask is None:
        valid_mask = torch.ones(2, 4, dtype=torch.bool)
    return {
        "memory": memory,
        "valid_mask": valid_mask,
        "active_mask": torch.full((2,), active, dtype=torch.bool),
    }


def test_multiscale_zero_outputs_exactly_match_unconditioned_forward() -> None:
    unet = multiscale_unet().eval()
    sample = torch.randn(2, 6, 32, 32)
    timestep = torch.tensor([1, 1])
    context = multiscale_context()

    expected = unet(sample, timestep, context=None).sample
    actual = unet(sample, timestep, context=context).sample

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(unet.multiscale_down_fusions) == 2
    assert len(unet.multiscale_up_fusions) == 1
    assert unet.multiscale_mid_fusion is not None


def test_multiscale_active_projections_change_output() -> None:
    unet = multiscale_unet().eval()
    for fusion in (
        *unet.multiscale_down_fusions,
        unet.multiscale_mid_fusion,
        *unet.multiscale_up_fusions,
    ):
        torch.nn.init.normal_(fusion.output_projection.weight, std=0.02)
        torch.nn.init.normal_(fusion.ffn_output.weight, std=0.02)
    sample = torch.randn(2, 6, 32, 32)
    timestep = torch.tensor([1, 1])
    context = multiscale_context()

    expected = unet(sample, timestep, context=None).sample
    actual = unet(sample, timestep, context=context).sample

    assert actual.shape == expected.shape
    assert not torch.equal(actual, expected)


def test_multiscale_inactive_history_is_exactly_neutral() -> None:
    unet = multiscale_unet().eval()
    for fusion in (
        *unet.multiscale_down_fusions,
        unet.multiscale_mid_fusion,
        *unet.multiscale_up_fusions,
    ):
        torch.nn.init.normal_(fusion.output_projection.weight, std=0.02)
        torch.nn.init.normal_(fusion.ffn_output.weight, std=0.02)
    sample = torch.randn(2, 6, 32, 32)
    timestep = torch.tensor([1, 1])
    context = multiscale_context(active=False)

    expected = unet(sample, timestep, context=None).sample
    actual = unet(sample, timestep, context=context).sample

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_multiscale_output_projections_receive_first_step_gradients() -> None:
    fusion = multiscale_unet().multiscale_down_fusions[0]
    features = torch.randn(2, 32, 8, 8)
    target = torch.randn_like(features)

    output = fusion(features, multiscale_context())
    (output * target).mean().backward()

    assert fusion.output_projection.weight.grad is not None
    assert fusion.output_projection.weight.grad.abs().sum() > 0
    assert fusion.ffn_output.weight.grad is not None
    assert fusion.ffn_output.weight.grad.abs().sum() > 0


def test_multiscale_attention_ignores_invalid_tubelets() -> None:
    fusion = multiscale_unet().multiscale_down_fusions[0]
    torch.nn.init.normal_(fusion.output_projection.weight, std=0.02)
    features = torch.randn(2, 32, 8, 8)
    memory = torch.randn(2, 4, 8, 6, 6)
    valid_mask = torch.tensor(
        [[False, True, True, True], [False, False, True, True]]
    )
    changed = memory.clone()
    changed[:, 0] = 1000
    changed[1, 1] = 1000

    first = fusion(
        features,
        multiscale_context(memory=memory, valid_mask=valid_mask),
    )
    second = fusion(
        features,
        multiscale_context(memory=changed, valid_mask=valid_mask),
    )

    torch.testing.assert_close(first, second)


def test_prepare_latents_is_invariant_to_batching() -> None:
    model = tiny_interpolator().eval()
    batched = model.prepare_latents(
        (2, 4, 8, 8),
        generators=[
            torch.Generator().manual_seed(11),
            torch.Generator().manual_seed(29),
        ],
    )
    separate = torch.cat(
        [
            model.prepare_latents(
                (1, 4, 8, 8),
                generators=[torch.Generator().manual_seed(sample_seed)],
            )
            for sample_seed in (11, 29)
        ]
    )

    torch.testing.assert_close(batched, separate, rtol=0, atol=0)


def test_inference_resolution_matches_resize_and_unet_alignment() -> None:
    model = tiny_interpolator()

    assert model.inference_resolution((512, 512), resize_to_fit=True) == (
        256,
        256,
    )
    assert model.inference_resolution((320, 512), resize_to_fit=True) == (
        256,
        408,
    )
