import torch

from memoir.conditioning.adapters import (
    DenseTemporalAdapter,
    SpatiotemporalTokenAdapter,
)
from memoir.conditioning.controls import (
    GlobalTokenAdapter,
    RawHistoryEncoder,
)
from memoir.conditioning.types import VideoTokenBatch


def token_batch(masked_value: float = 0.0) -> VideoTokenBatch:
    tokens = torch.randn(2, 4, 24, 24, 32)
    valid = torch.tensor(
        [[False, True, True, True], [False, False, True, True]]
    )
    tokens[:, 0] = masked_value
    tokens[1, 1] = masked_value
    return VideoTokenBatch(
        tokens=tokens,
        temporal_size=4,
        spatial_size=(24, 24),
        valid_mask=valid,
    )


def offsets() -> torch.Tensor:
    return torch.tensor(
        [
            [-15, -13, -11, -9, -7, -5, -3, -1],
            [-15, -13, -11, -9, -7, -5, -3, -1],
        ],
        dtype=torch.float32,
    )


def test_dense_adapter_ignores_masked_tubelets() -> None:
    torch.manual_seed(5)
    adapter = DenseTemporalAdapter(input_dim=32, output_dim=16, num_heads=4)
    first = token_batch(masked_value=0.0)
    second = VideoTokenBatch(
        tokens=first.tokens.clone(),
        temporal_size=first.temporal_size,
        spatial_size=first.spatial_size,
        valid_mask=first.valid_mask,
    )
    second.tokens[:, 0] = 1000
    second.tokens[1, 1] = 1000
    torch.testing.assert_close(
        adapter(first, offsets()).dense_map,
        adapter(second, offsets()).dense_map,
    )


def test_dense_adapter_keeps_spatial_grid() -> None:
    condition = DenseTemporalAdapter(32, 16, 4)(token_batch(), offsets())
    assert condition.dense_map.shape == (2, 16, 24, 24)
    assert condition.tokens.shape == (2, 24 * 24, 16)
    assert condition.valid_mask.shape == (2, 24 * 24)


def test_dense_adapter_receives_gradients() -> None:
    adapter = DenseTemporalAdapter(32, 16, 4)
    adapter(token_batch(), offsets()).dense_map.square().mean().backward()
    assert all(
        parameter.grad is not None
        for parameter in adapter.parameters()
        if parameter.requires_grad
    )


def test_spatiotemporal_adapter_preserves_tubelets_and_masks_invalid() -> None:
    adapter = SpatiotemporalTokenAdapter(32, 16)
    condition = adapter(token_batch(masked_value=1000.0), offsets())

    assert condition.dense_map.shape == (2, 16, 24, 24)
    assert condition.tokens.shape == (2, 4, 24, 24, 16)
    assert condition.valid_mask.shape == (2, 4)
    assert torch.count_nonzero(condition.tokens[:, 0]) == 0
    assert torch.count_nonzero(condition.tokens[1, 1]) == 0


def test_spatiotemporal_adapter_ignores_masked_tubelets() -> None:
    torch.manual_seed(9)
    adapter = SpatiotemporalTokenAdapter(32, 16)
    first = token_batch(masked_value=0.0)
    second = VideoTokenBatch(
        tokens=first.tokens.clone(),
        temporal_size=first.temporal_size,
        spatial_size=first.spatial_size,
        valid_mask=first.valid_mask,
    )
    second.tokens[:, 0] = 1000
    second.tokens[1, 1] = 1000

    first_condition = adapter(first, offsets())
    second_condition = adapter(second, offsets())

    torch.testing.assert_close(
        first_condition.tokens,
        second_condition.tokens,
    )
    torch.testing.assert_close(
        first_condition.dense_map,
        second_condition.dense_map,
    )


def test_spatiotemporal_adapter_receives_gradients() -> None:
    adapter = SpatiotemporalTokenAdapter(32, 16)
    adapter(token_batch(), offsets()).tokens.square().mean().backward()
    assert all(
        parameter.grad is not None
        for parameter in adapter.parameters()
        if parameter.requires_grad
    )


def test_spatiotemporal_adapter_encodes_frame_order() -> None:
    torch.manual_seed(13)
    adapter = SpatiotemporalTokenAdapter(32, 16)
    first = token_batch()
    second = VideoTokenBatch(
        tokens=first.tokens.flip(1),
        temporal_size=first.temporal_size,
        spatial_size=first.spatial_size,
        valid_mask=first.valid_mask.flip(1),
    )

    first_condition = adapter(first, offsets())
    second_condition = adapter(second, offsets())

    assert not torch.equal(
        first_condition.dense_map,
        second_condition.dense_map,
    )


def test_global_adapter_ignores_masked_tokens() -> None:
    adapter = GlobalTokenAdapter(input_dim=32, output_dim=16)
    first = token_batch(masked_value=0.0)
    second = VideoTokenBatch(
        tokens=first.tokens.clone(),
        temporal_size=first.temporal_size,
        spatial_size=first.spatial_size,
        valid_mask=first.valid_mask,
    )
    second.tokens[:, 0] = 1000
    second.tokens[1, 1] = 1000
    torch.testing.assert_close(
        adapter(first, offsets()).dense_map,
        adapter(second, offsets()).dense_map,
    )


def test_raw_history_control_matches_shape_and_parameter_budget() -> None:
    dense = DenseTemporalAdapter(768, 256, 8)
    raw = RawHistoryEncoder(
        output_dim=256,
        width=704,
        num_heads=8,
        patch_size=16,
    )
    condition = raw(
        torch.rand(2, 8, 1, 384, 384),
        torch.ones(2, 8, dtype=torch.bool),
        offsets(),
    )
    assert condition.dense_map.shape == (2, 256, 24, 24)
    ratio = raw.trainable_parameter_count() / dense.trainable_parameter_count()
    assert 0.85 <= ratio <= 1.15
