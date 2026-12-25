from __future__ import annotations

from shutil import copytree
from types import SimpleNamespace

import torch
from torch import nn

from memoir.training.losses import AdapterLoss
from memoir.training import runner as training_runner
from memoir.training.runner import learning_rate_factor, train_one_epoch


class FakeTrainModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Conv2d(1, 1, 1)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.adapter = nn.Parameter(torch.tensor(0.5))

    def forward(self, **batch):
        flow = batch["teacher_flow"] * self.adapter
        frame = batch["target"] * self.adapter
        return {"pred_flows": flow, "pred_frame": frame}


def synthetic_loader() -> list[dict[str, torch.Tensor]]:
    batch = {
        "teacher_flow": torch.ones(2, 4, 8, 8),
        "target": torch.ones(2, 1, 8, 8),
    }
    return [batch, batch]


def test_cosine_schedule_warms_up_and_reaches_minimum() -> None:
    factors = [
        learning_rate_factor(
            epoch,
            epochs=200,
            schedule="cosine",
            warmup_epochs=5,
            min_lr_ratio=0.05,
        )
        for epoch in range(200)
    ]
    assert factors[0] == 0.1
    assert factors[5] == 1.0
    assert factors[-1] == 0.05
    assert factors[100] < factors[50]


def test_distributed_startup_binds_cuda_device_before_collectives(
    monkeypatch,
) -> None:
    calls = []
    monkeypatch.setattr(torch.cuda, "set_device", calls.append)
    accelerator = SimpleNamespace(
        device=torch.device("cuda", 2),
        local_process_index=2,
    )

    training_runner.bind_accelerator_device(accelerator)

    assert calls == [2]


def test_single_gpu_startup_binds_indexless_cuda_to_local_rank(
    monkeypatch,
) -> None:
    calls = []
    monkeypatch.setattr(torch.cuda, "set_device", calls.append)
    accelerator = SimpleNamespace(
        device=torch.device("cuda"),
        local_process_index=0,
    )

    training_runner.bind_accelerator_device(accelerator)

    assert calls == [0]


def test_first_distributed_barrier_uses_local_cuda_device(monkeypatch) -> None:
    barriers = []
    fallbacks = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed,
        "barrier",
        lambda **kwargs: barriers.append(kwargs),
    )
    accelerator = SimpleNamespace(
        device=torch.device("cuda", 2),
        local_process_index=2,
        wait_for_everyone=lambda: fallbacks.append(True),
    )

    training_runner.wait_for_everyone_on_device(accelerator)

    assert barriers == [{"device_ids": [2]}]
    assert fallbacks == []


def test_loaders_use_fixed_triplet_train_and_test_partitions(
    fake_triplet_root,
    tmp_path,
) -> None:
    entries = (fake_triplet_root / "tri_trainlist.txt").read_text().splitlines()
    train_entries = [entry for entry in entries if entry.startswith("vid_0000/")]
    validation_entries = [
        entry for entry in entries if entry.startswith("vid_0001/")
    ]
    validation_ids = [f"vid_{video_number:04d}" for video_number in range(1, 21)]
    for target_id in validation_ids[1:]:
        source_id = "vid_0001"
        copytree(
            fake_triplet_root / "sequences" / source_id,
            fake_triplet_root / "sequences" / target_id,
        )
        copytree(
            fake_triplet_root.parent / "flows" / source_id,
            fake_triplet_root.parent / "flows" / target_id,
        )
        validation_entries.extend(
            entry.replace(source_id, target_id)
            for entry in entries
            if entry.startswith(f"{source_id}/")
        )
    (fake_triplet_root / "tri_trainlist.txt").write_text(
        "\n".join(train_entries) + "\n",
        encoding="utf-8",
    )
    (fake_triplet_root / "tri_testlist.txt").write_text(
        "\n".join(validation_entries) + "\n",
        encoding="utf-8",
    )

    config = SimpleNamespace(
        seed=3,
        data=SimpleNamespace(
            triplet_root=fake_triplet_root,
            flow_cache_root=fake_triplet_root.parent / "flows",
            crop_size=16,
        ),
        training=SimpleNamespace(
            batch_size=4,
            validation_batch_size=4,
            num_workers=0,
            lambda_charbonnier=0.0,
            lambda_lpips=0.0,
        ),
    )

    train_loader, validation_loader, _ = training_runner._build_loaders(
        config, tmp_path / "splits"
    )

    assert train_loader.batch_size == 4
    assert validation_loader.batch_size == 4
    assert {sample.video_id for sample in train_loader.dataset.samples} == {
        "vid_0000"
    }
    assert {
        sample.video_id for sample in validation_loader.dataset.samples
    } == set(validation_ids)
    assert len(validation_loader.dataset) == 200
    assert (tmp_path / "splits" / "train_videos.txt").read_text().splitlines() == [
        "vid_0000"
    ]
    assert (
        tmp_path / "splits" / "validation_videos.txt"
    ).read_text().splitlines() == validation_ids
    assert not (tmp_path / "splits" / "validation_samples.txt").exists()
    batch = next(iter(validation_loader))
    assert batch["history"].shape == (4, 8, 1, 24, 24)


def test_adapter_loss_returns_named_weighted_terms() -> None:
    loss = AdapterLoss(
        lambda_flow=1.0,
        lambda_charbonnier=0.2,
        lambda_lpips=0.0,
    )
    model = FakeTrainModel()
    breakdown = loss(model(**synthetic_loader()[0]), synthetic_loader()[0])
    assert breakdown.total.ndim == 0
    assert breakdown.flow_l1.ndim == 0
    assert breakdown.charbonnier.ndim == 0
    torch.testing.assert_close(
        breakdown.total,
        breakdown.weighted_flow + breakdown.weighted_charbonnier,
    )


def test_flow_only_loss_does_not_require_frame_or_target() -> None:
    loss = AdapterLoss(
        lambda_flow=1.0,
        lambda_charbonnier=0.0,
        lambda_lpips=0.0,
    )
    predicted_flows = torch.zeros(2, 4, 8, 8, requires_grad=True)
    breakdown = loss(
        {"pred_flows": predicted_flows},
        {"teacher_flow": torch.ones_like(predicted_flows)},
    )

    assert loss.requires_image_prediction is False
    assert breakdown.charbonnier.item() == 0.0
    assert breakdown.lpips.item() == 0.0
    breakdown.total.backward()
    assert predicted_flows.grad is not None


def test_training_changes_adapter_but_not_frozen_backbone() -> None:
    model = FakeTrainModel()
    frozen_before = {
        key: value.clone() for key, value in model.backbone.state_dict().items()
    }
    adapter_before = model.adapter.detach().clone()
    optimizer = torch.optim.AdamW([model.adapter], lr=0.1)
    loss = AdapterLoss(
        lambda_flow=1.0,
        lambda_charbonnier=0.2,
        lambda_lpips=0.0,
    )
    metrics = train_one_epoch(model, synthetic_loader(), optimizer, loss)
    assert metrics["total"] > 0
    assert not torch.equal(model.adapter.detach(), adapter_before)
    for key, value in model.backbone.state_dict().items():
        torch.testing.assert_close(value, frozen_before[key], rtol=0, atol=0)


def test_all_cold_start_batch_allows_zero_gradient_step() -> None:
    class ColdStartModel(FakeTrainModel):
        def forward(self, **batch):
            return {
                "pred_flows": torch.zeros_like(batch["teacher_flow"]),
                "pred_frame": torch.zeros_like(batch["target"]),
            }

    model = ColdStartModel()
    before = model.adapter.detach().clone()
    optimizer = torch.optim.AdamW([model.adapter], lr=0.1)
    train_one_epoch(
        model,
        synthetic_loader(),
        optimizer,
        AdapterLoss(1.0, 0.2, 0.0),
    )
    torch.testing.assert_close(model.adapter.detach(), before, rtol=0, atol=0)


def test_validation_counts_only_truncated_gathered_metric_rows(monkeypatch) -> None:
    autocast_active = False

    class FakeMetrics:
        def __init__(self, **_kwargs) -> None:
            pass

        def compute(self, prediction, _target):
            assert autocast_active is False
            return {
                "score": torch.tensor(
                    [1.0, 2.0, 3.0, 4.0],
                    device=prediction.device,
                )
            }

    calls = []

    class Backbone(nn.Module):
        def forward(
            self,
            endpoints,
            *,
            num_inference_steps,
            resize_to_fit,
            latent_generators,
        ):
            assert autocast_active is True
            calls.append((num_inference_steps, resize_to_fit))
            del latent_generators
            return (endpoints[:, :1],)

    class ValidationModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = Backbone()

    class FakeAccelerator:
        is_main_process = False

        def __init__(self) -> None:
            self.autocast_calls = 0

        @staticmethod
        def unwrap_model(model):
            return model

        def autocast(self):
            class AutocastContext:
                def __enter__(inner_self):
                    nonlocal autocast_active
                    autocast_active = True

                def __exit__(inner_self, *_args):
                    nonlocal autocast_active
                    autocast_active = False

            self.autocast_calls += 1
            return AutocastContext()

        @staticmethod
        def gather_for_metrics(values):
            if values.shape == (4,):
                return torch.arange(1.0, 7.0, device=values.device)
            return torch.full((4,), 4.0, device=values.device)

    monkeypatch.setattr(
        training_runner,
        "FrameMetrics",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("validation must reuse the supplied metric suite")
        ),
    )
    batch = {
        "endpoints": torch.zeros(4, 2, 8, 8),
        "target": torch.zeros(4, 1, 8, 8),
        "sample_id": [f"sample-{index}" for index in range(4)],
    }
    accelerator = FakeAccelerator()

    result = training_runner._validate(
        ValidationModel(),
        [batch],
        accelerator,
        metrics=FakeMetrics(),
        inference_steps=8,
        resize_to_fit=True,
        baseline=True,
        seed=0,
        description="validation",
    )

    assert result == {"score": 3.5}
    assert accelerator.autocast_calls == 1
    assert calls == [(8, True)]


def test_validation_latent_generators_are_stable_per_sample() -> None:
    batched = training_runner._validation_latent_generators(
        ["vid_0001/0000", "vid_0001/0002"],
        seed=17,
        device=torch.device("cpu"),
    )
    single = training_runner._validation_latent_generators(
        ["vid_0001/0002"],
        seed=17,
        device=torch.device("cpu"),
    )

    batched_second = torch.randn(4, 8, 8, generator=batched[1])
    single_sample = torch.randn(4, 8, 8, generator=single[0])
    torch.testing.assert_close(batched_second, single_sample, rtol=0, atol=0)
