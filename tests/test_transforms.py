import inspect

import torch

from memoir.data.transforms import SynchronizedTransform


def test_crop_and_flip_keep_all_frames_aligned() -> None:
    frames = torch.zeros(11, 1, 16, 16)
    frames[:, :, 6, 9] = 1
    flow = torch.zeros(4, 16, 16)
    flow[0] = 2
    flow[1] = 3
    transform = SynchronizedTransform(
        crop_size=12,
        horizontal_flip_probability=1.0,
        vertical_flip_probability=1.0,
        seed=7,
    )

    transformed, transformed_flow = transform(frames, flow)

    marker_locations = [
        torch.nonzero(frame[0] == 1, as_tuple=False).tolist()
        for frame in transformed
    ]
    assert all(location == marker_locations[0] for location in marker_locations)
    assert torch.all(transformed_flow[0] == -2)
    assert torch.all(transformed_flow[1] == -3)


def test_temporal_reversal_is_not_exposed() -> None:
    signature = inspect.signature(SynchronizedTransform)
    assert "temporal_reversal" not in signature.parameters
