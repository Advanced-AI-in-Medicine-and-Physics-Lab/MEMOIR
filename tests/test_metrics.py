import math

import pytest
import torch

from memoir.evaluation.metrics import FrameMetrics, MetricAccumulator


def frame_metrics_without_learned_models() -> FrameMetrics:
    return FrameMetrics(include_learned=False)


def random_pair() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(23)
    return (
        torch.rand(1, 1, 64, 64, generator=generator),
        torch.rand(1, 1, 64, 64, generator=generator),
    )


def test_identity_metrics() -> None:
    image = torch.linspace(0, 1, 64 * 64).reshape(1, 1, 64, 64)
    scores = frame_metrics_without_learned_models().compute(image, image)
    assert torch.isinf(scores["psnr_float"]).all()
    assert torch.isinf(scores["psnr_uint8"]).all()
    torch.testing.assert_close(
        scores["ssim"],
        torch.tensor([0.9996140599250793]),
        atol=1e-7,
        rtol=0,
    )


def test_ssim_matches_volumetric_reference() -> None:
    prediction, target = random_pair()

    score = frame_metrics_without_learned_models().compute(
        prediction,
        target,
    )["ssim"]

    torch.testing.assert_close(
        score,
        torch.tensor([0.017531219869852066]),
        atol=1e-7,
        rtol=1e-5,
    )


def test_learned_metrics_receive_interpolator_quantized_prediction() -> None:
    class CaptureLPIPS(torch.nn.Module):
        def forward(self, prediction, target, *, normalize):
            assert normalize is True
            self.inputs = prediction.detach().clone(), target.detach().clone()
            return prediction.new_zeros((prediction.shape[0], 1, 1, 1))

    class CaptureDISTS(torch.nn.Module):
        def forward(self, prediction, target):
            self.inputs = prediction.detach().clone(), target.detach().clone()
            return prediction.new_zeros((prediction.shape[0],))

    lpips_model = CaptureLPIPS()
    dists_model = CaptureDISTS()
    metrics = FrameMetrics(
        lpips_model=lpips_model,
        dists_model=dists_model,
    )
    prediction = torch.tensor([[[[0.101, 0.499], [0.501, 0.899]]]])
    target = torch.tensor([[[[0.111, 0.489], [0.511, 0.889]]]])

    metrics.compute(prediction, target)

    expected_prediction = (torch.round(prediction * 255.0) / 255.0).repeat(
        1, 3, 1, 1
    )
    expected_target = target.repeat(1, 3, 1, 1)
    torch.testing.assert_close(lpips_model.inputs[0], expected_prediction)
    torch.testing.assert_close(lpips_model.inputs[1], expected_target)
    torch.testing.assert_close(dists_model.inputs[0], expected_prediction)
    torch.testing.assert_close(dists_model.inputs[1], expected_target)


def test_metrics_are_batch_invariant() -> None:
    pred, target = random_pair()
    metrics = frame_metrics_without_learned_models()
    single = metrics.compute(pred, target)
    doubled = metrics.compute(
        pred.repeat(2, 1, 1, 1),
        target.repeat(2, 1, 1, 1),
    )
    for key in single:
        torch.testing.assert_close(single[key], doubled[key][:1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_metrics_agree_between_cpu_and_gpu() -> None:
    pred, target = random_pair()
    metrics = frame_metrics_without_learned_models()
    cpu = metrics.compute(pred, target)
    gpu = metrics.compute(pred.cuda(), target.cuda())
    for key in cpu:
        rtol, atol = (1e-2, 2e-4) if key == "ssim" else (1e-4, 1e-5)
        torch.testing.assert_close(
            cpu[key],
            gpu[key].cpu(),
            rtol=rtol,
            atol=atol,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_metrics_disable_outer_bf16_autocast() -> None:
    prediction, target = random_pair()
    metrics = frame_metrics_without_learned_models()
    prediction = prediction.cuda()
    target = target.cuda()

    expected = metrics.compute(prediction, target)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = metrics.compute(prediction, target)

    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def test_accumulator_uses_frame_rows_before_video_means() -> None:
    accumulator = MetricAccumulator()
    accumulator.update("a", "0", {"psnr_float": torch.tensor(10.0)})
    accumulator.update("a", "1", {"psnr_float": torch.tensor(20.0)})
    accumulator.update("b", "0", {"psnr_float": torch.tensor(40.0)})
    summary = accumulator.summary()
    assert math.isclose(summary["videos"]["a"]["psnr_float"], 15.0)
    assert math.isclose(summary["videos"]["b"]["psnr_float"], 40.0)
    assert math.isclose(summary["pooled"]["psnr_float"], 70.0 / 3.0)
