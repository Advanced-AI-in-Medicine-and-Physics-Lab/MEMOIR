from __future__ import annotations

import hashlib
import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from memoir.backbones.motion_diffusion.checkpoint import load_interpolator
from memoir.backbones.vessel import load_vessel_backbone
from memoir.conditioning.adapters import (
    DenseTemporalAdapter,
    SpatiotemporalTokenAdapter,
)
from memoir.conditioning.controls import (
    GlobalTokenAdapter,
    RawHistoryEncoder,
)
from memoir.conditioning.injector import (
    ContextInjector,
    MultiscaleContextInjector,
)
from memoir.conditioning.model import MEMOIR
from memoir.conditioning.vjepa import VJEPAHistoryEncoder
from memoir.config import ExperimentConfig
from memoir.data.dataset import CausalTripletDataset
from memoir.data.index import build_causal_index
from memoir.data.transforms import SynchronizedTransform
from memoir.evaluation.metrics import FrameMetrics
from memoir.manifests import sha256_file, write_manifest

from .checkpointing import DeltaCheckpointManager
from .losses import AdapterLoss
from .progress import progress_bar


def bind_accelerator_device(accelerator: Accelerator) -> None:
    if accelerator.device.type == "cuda":
        torch.cuda.set_device(accelerator.local_process_index)


def wait_for_everyone_on_device(accelerator: Accelerator) -> None:
    if accelerator.device.type == "cuda" and torch.distributed.is_initialized():
        torch.distributed.barrier(
            device_ids=[accelerator.local_process_index],
        )
    else:
        accelerator.wait_for_everyone()


def _validation_latent_generators(
    sample_ids: Iterable[str],
    *,
    seed: int,
    device: torch.device,
) -> list[torch.Generator]:
    generators = []
    for sample_id in sample_ids:
        if not isinstance(sample_id, str):
            raise TypeError("validation sample IDs must be strings")
        digest = hashlib.sha256(f"{seed}\0{sample_id}".encode("utf-8")).digest()
        sample_seed = int.from_bytes(digest[:8], byteorder="big")
        generator = torch.Generator(device=device)
        generator.manual_seed(sample_seed)
        generators.append(generator)
    return generators


def learning_rate_factor(
    epoch_index: int,
    *,
    epochs: int,
    schedule: str,
    warmup_epochs: int,
    min_lr_ratio: float,
) -> float:
    if schedule == "constant":
        return 1.0
    if schedule != "cosine":
        raise ValueError(f"Unsupported learning-rate schedule: {schedule}")
    if epoch_index < warmup_epochs:
        progress = epoch_index / max(warmup_epochs, 1)
        return 0.1 + 0.9 * progress
    decay_span = max(epochs - warmup_epochs - 1, 1)
    progress = min((epoch_index - warmup_epochs) / decay_span, 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def _training_output(
    model: torch.nn.Module,
    batch: Mapping[str, Any],
    *,
    synthesize_frame: bool,
):
    if "history" not in batch:
        return model(**batch)
    return model(
        history=batch["history"],
        history_valid=batch["history_valid"],
        history_offsets=batch["history_offsets"],
        endpoints=batch["endpoints"],
        target=batch["teacher_flow"],
        return_aux=True,
        synthesize_aux_frame=synthesize_frame,
    )


def train_one_epoch(
    model: torch.nn.Module,
    loader: Iterable[Mapping[str, Any]],
    optimizer: torch.optim.Optimizer,
    loss_function: AdapterLoss,
    *,
    accelerator: Accelerator | None = None,
    max_grad_norm: float = 1.0,
    description: str | None = None,
) -> dict[str, float]:
    model.train()
    totals: dict[str, torch.Tensor] = {}
    batches = 0
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer.zero_grad(set_to_none=True)
    progress = (
        progress_bar(loader, accelerator=accelerator, description=description)
        if accelerator is not None and description is not None
        else loader
    )
    for batch in progress:
        accumulation = (
            accelerator.accumulate(model)
            if accelerator is not None
            else nullcontext()
        )
        with accumulation:
            output = _training_output(
                model,
                batch,
                synthesize_frame=loss_function.requires_image_prediction,
            )
            breakdown = loss_function(output, batch)
            loss_to_backward = breakdown.total
            if loss_to_backward.requires_grad:
                if accelerator is None:
                    loss_to_backward.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                else:
                    accelerator.backward(loss_to_backward)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for name, value in breakdown.detached_tensors().items():
            totals[name] = totals.get(name, torch.zeros_like(value)) + value
        batches += 1
    if batches == 0:
        raise ValueError("training loader is empty")
    if accelerator is not None:
        names = sorted(totals)
        aggregate = torch.stack(
            [totals[name] for name in names]
            + [
                torch.tensor(
                    float(batches),
                    device=accelerator.device,
                    dtype=torch.float64,
                )
            ]
        )
        reduced = accelerator.reduce(aggregate, reduction="sum").cpu()
        batches = int(reduced[-1])
        totals = {name: reduced[index] for index, name in enumerate(names)}
    return {
        name: float((value / batches).item())
        for name, value in totals.items()
    }


def build_conditioned_model(config: ExperimentConfig) -> MEMOIR:
    backbone = load_interpolator(
        config.interpolator.args,
        config.interpolator.checkpoint,
        initialize_diffusion=config.training.initialize_backbone,
    )
    base_hash = sha256_file(config.interpolator.checkpoint)
    kind = config.context.kind
    if kind == "raw_history":
        history_encoder = None
        adapter = RawHistoryEncoder(output_dim=config.context.context_channels)
    elif kind in {"vjepa_dense", "vjepa_global"}:
        history_encoder = VJEPAHistoryEncoder.from_hub(
            hub_repo=config.context.hub_repo,
            hub_model=config.context.hub_model,
            input_size=config.context.input_size,
            patch_size=config.context.patch_size,
            tubelet_size=config.context.tubelet_size,
        )
        input_dim = int(getattr(history_encoder.model, "embed_dim", 768))
        if kind == "vjepa_dense":
            if config.context.fusion == "multiscale_cross_attention":
                adapter = SpatiotemporalTokenAdapter(
                    input_dim,
                    config.context.context_channels,
                )
            else:
                adapter = DenseTemporalAdapter(
                    input_dim,
                    config.context.context_channels,
                    num_heads=8,
                )
        else:
            adapter = GlobalTokenAdapter(
                input_dim,
                config.context.context_channels,
            )
    else:
        raise ValueError(f"Unsupported trainable context kind: {kind}")
    if config.context.fusion == "additive":
        injector = ContextInjector(
            input_channels=config.context.context_channels,
            output_channels=backbone.dims[0],
            reduction_factor=config.interpolator.reduction_factor,
        )
    elif config.context.fusion == "multiscale_cross_attention":
        backbone.model.enable_multiscale_context(
            context_channels=config.context.context_channels,
            attention_dim=config.context.attention_dim,
            num_heads=config.context.attention_heads,
            max_memory_grid=config.context.memory_grid,
            ffn_multiplier=config.context.ffn_multiplier,
        )
        injector = MultiscaleContextInjector(
            input_channels=config.context.context_channels,
        )
    else:
        raise ValueError(f"Unsupported context fusion: {config.context.fusion}")
    return MEMOIR(
        backbone=backbone,
        history_encoder=history_encoder,
        adapter=adapter,
        injector=injector,
        base_checkpoint_sha256=base_hash,
        train_backbone=config.training.train_backbone,
    )


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_value(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_value(dict(payload)), sort_keys=True) + "\n")


def _build_loaders(
    config: ExperimentConfig,
    split_directory: Path,
) -> tuple[DataLoader, DataLoader, tuple[Path, ...]]:
    train_list_path = config.data.triplet_root / "tri_trainlist.txt"
    validation_list_path = config.data.triplet_root / "tri_testlist.txt"
    train_samples = build_causal_index(config.data.triplet_root, train_list_path)
    validation_samples = build_causal_index(
        config.data.triplet_root,
        validation_list_path,
    )
    train_ids = sorted({sample.video_id for sample in train_samples})
    validation_ids = sorted({sample.video_id for sample in validation_samples})
    overlap = sorted(set(train_ids).intersection(validation_ids))
    if overlap:
        raise ValueError(
            "Training and validation video partitions overlap: "
            + ", ".join(overlap)
        )
    if len(validation_ids) != 20:
        raise ValueError(
            "Expected tri_testlist.txt to contain exactly 20 validation videos, "
            f"found {len(validation_ids)}"
        )

    split_directory.mkdir(parents=True, exist_ok=True)
    train_path = split_directory / "train_videos.txt"
    validation_path = split_directory / "validation_videos.txt"
    train_path.write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    validation_path.write_text(
        "\n".join(validation_ids) + "\n",
        encoding="utf-8",
    )
    train_dataset = CausalTripletDataset(
        root=config.data.triplet_root,
        list_path=train_list_path,
        flow_cache_root=config.data.flow_cache_root,
        transform=SynchronizedTransform(
            crop_size=config.data.crop_size,
            seed=config.seed,
        ),
        random_history=True,
        load_target=(
            config.training.lambda_charbonnier > 0
            or config.training.lambda_lpips > 0
            or getattr(config.training, "lambda_vessel", 0.0) > 0
        ),
        seed=config.seed,
    )
    validation_dataset = CausalTripletDataset(
        root=config.data.triplet_root,
        list_path=validation_list_path,
        flow_cache_root=config.data.flow_cache_root,
        random_history=False,
        seed=config.seed,
    )
    loader_options = {
        "num_workers": config.training.num_workers,
        "pin_memory": True,
    }
    if config.training.num_workers:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = 4
    return (
        DataLoader(
            train_dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            drop_last=True,
            **loader_options,
        ),
        DataLoader(
            validation_dataset,
            batch_size=config.training.validation_batch_size,
            shuffle=False,
            **loader_options,
        ),
        (train_path, validation_path),
    )


def _validate(
    model: torch.nn.Module,
    loader: Iterable[Mapping[str, Any]],
    accelerator: Accelerator,
    *,
    metrics: FrameMetrics,
    inference_steps: int,
    resize_to_fit: bool,
    baseline: bool,
    seed: int,
    description: str,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    unwrapped = accelerator.unwrap_model(model)
    progress = progress_bar(
        loader,
        accelerator=accelerator,
        description=description,
    )
    for batch in progress:
        sample_ids = batch.get("sample_id")
        if not isinstance(sample_ids, (list, tuple)):
            raise TypeError("validation batch sample_id must be a sequence")
        latent_generators = _validation_latent_generators(
            sample_ids,
            seed=seed,
            device=batch["endpoints"].device,
        )
        if len(latent_generators) != batch["endpoints"].shape[0]:
            raise ValueError("validation sample_id count must match batch size")
        with accelerator.autocast(), torch.inference_mode():
            if baseline:
                prediction = unwrapped.backbone(
                    batch["endpoints"],
                    num_inference_steps=inference_steps,
                    resize_to_fit=resize_to_fit,
                    latent_generators=latent_generators,
                )[0]
            else:
                prediction = model(
                    history=batch["history"],
                    history_valid=batch["history_valid"],
                    history_offsets=batch["history_offsets"],
                    endpoints=batch["endpoints"],
                    num_inference_steps=inference_steps,
                    resize_to_fit=resize_to_fit,
                    latent_generators=latent_generators,
                )[0]
        with torch.inference_mode():
            scores = metrics.compute(prediction, batch["target"])
        batch_count = None
        for name, values in scores.items():
            gathered = accelerator.gather_for_metrics(values)
            gathered_count = int(gathered.shape[0])
            if batch_count is None:
                batch_count = gathered_count
            elif gathered_count != batch_count:
                raise ValueError("gathered metric sample counts differ")
            totals[name] = totals.get(name, 0.0) + float(gathered.sum().cpu())
        if batch_count is None:
            raise ValueError("metric set is empty")
        count += batch_count
    if count == 0:
        raise ValueError("validation loader is empty")
    return {name: value / count for name, value in totals.items()}


def _delta_payload(
    model: MEMOIR,
    *,
    context_kind: str,
    epoch: int,
    validation_metrics: Mapping[str, float],
    config_sha256: str,
) -> dict[str, Any]:
    return {
        "format_version": 2 if model.train_backbone else 1,
        "base_checkpoint_sha256": model.base_checkpoint_sha256,
        "context_kind": context_kind,
        "adapter": {
            key: value.detach().cpu()
            for key, value in model.adapter.state_dict().items()
        },
        "injector": {
            key: value.detach().cpu()
            for key, value in model.injector.state_dict().items()
        },
        **(
            {
                "backbone_model": {
                    key: value.detach().cpu()
                    for key, value in model.backbone.model.state_dict().items()
                }
            }
            if model.train_backbone
            else {}
        ),
        "epoch": epoch,
        "validation_metrics": dict(validation_metrics),
        "config_sha256": config_sha256,
    }


def _load_training_checkpoint(
    model: MEMOIR,
    path: str | Path,
    *,
    context_kind: str,
) -> int:
    checkpoint_path = Path(path).expanduser().resolve()
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if checkpoint.get("base_checkpoint_sha256") != model.base_checkpoint_sha256:
        raise RuntimeError("Resume checkpoint base model does not match")
    if checkpoint.get("context_kind") != context_kind:
        raise RuntimeError("Resume checkpoint context kind does not match")
    model.adapter.load_state_dict(checkpoint["adapter"], strict=True)
    model.injector.load_state_dict(checkpoint["injector"], strict=True)
    if model.train_backbone:
        model.backbone.model.load_state_dict(
            checkpoint["backbone_model"],
            strict=True,
        )
    return int(checkpoint["epoch"])


def train(
    config: ExperimentConfig,
    *,
    run_directory: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
) -> Path:
    set_seed(config.seed)
    accelerator = Accelerator(
        gradient_accumulation_steps=config.training.gradient_accumulation,
        mixed_precision=config.training.mixed_precision,
        step_scheduler_with_optimizer=False,
    )
    bind_accelerator_device(accelerator)
    if run_directory is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_directory = Path("runs") / f"{timestamp}_{config.context.kind}_{os.getpid()}"
    run_path = Path(run_directory).resolve()
    config_path = run_path / "config.json"
    split_directory = run_path / "splits"
    checkpoint_directory = run_path / "checkpoints"
    metrics_path = run_path / "metrics.jsonl"
    if accelerator.is_main_process:
        run_path.mkdir(parents=True, exist_ok=False)
        _write_json(config_path, asdict(config))
    else:
        while not config_path.exists():
            time.sleep(0.05)

    train_loader, validation_loader, split_paths = _build_loaders(
        config,
        split_directory,
    )
    model = build_conditioned_model(config)
    context_parameters = [
        parameter
        for module in (model.adapter, model.injector)
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    diffusion_model = model.backbone.model
    fusion_modules = [
        *getattr(diffusion_model, "multiscale_down_fusions", ()),
        *getattr(diffusion_model, "multiscale_up_fusions", ()),
    ]
    mid_fusion = getattr(diffusion_model, "multiscale_mid_fusion", None)
    if mid_fusion is not None:
        fusion_modules.append(mid_fusion)
    fusion_parameters = [
        parameter
        for module in fusion_modules
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    context_parameters.extend(fusion_parameters)
    fusion_parameter_ids = {id(parameter) for parameter in fusion_parameters}
    backbone_parameters = [
        parameter
        for parameter in diffusion_model.parameters()
        if parameter.requires_grad and id(parameter) not in fusion_parameter_ids
    ]
    trainable_parameters = context_parameters + backbone_parameters
    if not trainable_parameters:
        raise RuntimeError("model has no trainable context parameters")
    frozen_ids = {
        id(parameter)
        for parameter in model.parameters()
        if not parameter.requires_grad
    }
    if any(id(parameter) in frozen_ids for parameter in trainable_parameters):
        raise RuntimeError("frozen parameter entered optimizer selection")
    parameter_groups = [
        {
            "params": context_parameters,
            "lr": config.training.learning_rate,
        }
    ]
    if backbone_parameters:
        parameter_groups.append(
            {
                "params": backbone_parameters,
                "lr": config.training.backbone_learning_rate,
            }
        )
    optimizer = torch.optim.AdamW(
        parameter_groups,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch_index: learning_rate_factor(
            epoch_index,
            epochs=config.training.epochs,
            schedule=config.training.lr_schedule,
            warmup_epochs=config.training.warmup_epochs,
            min_lr_ratio=config.training.min_lr_ratio,
        ),
    )
    vessel_model = None
    if config.training.lambda_vessel > 0:
        assert config.training.vessel_checkpoint is not None
        vessel_model, _ = load_vessel_backbone(
            config.training.vessel_checkpoint
        )
    loss_function = AdapterLoss(
        config.training.lambda_flow,
        config.training.lambda_charbonnier,
        config.training.lambda_lpips,
        lambda_vessel=config.training.lambda_vessel,
        vessel_model=vessel_model,
        vessel_feature_layers=config.training.vessel_feature_layers,
        vessel_feature_weights=config.training.vessel_feature_weights,
    )
    model, optimizer, train_loader, validation_loader, scheduler = accelerator.prepare(
        model,
        optimizer,
        train_loader,
        validation_loader,
        scheduler,
    )
    start_epoch = 0
    if resume_checkpoint is not None:
        start_epoch = _load_training_checkpoint(
            accelerator.unwrap_model(model),
            resume_checkpoint,
            context_kind=config.context.kind,
        )
    final_epoch = start_epoch + config.training.epochs
    metric_suite = FrameMetrics(include_learned=True)

    baseline_metrics = _validate(
        model,
        validation_loader,
        accelerator,
        metrics=metric_suite,
        inference_steps=config.training.validation_inference_steps,
        resize_to_fit=config.training.validation_resize_to_fit,
        baseline=True,
        seed=config.seed,
        description="baseline validation",
    )
    manager = DeltaCheckpointManager(
        baseline_psnr=baseline_metrics["psnr_float"],
        psnr_floor_db=config.evaluation.psnr_floor_db,
    )
    config_hash = sha256_file(config_path)
    if accelerator.is_main_process:
        manifest_files = [
            config.interpolator.args,
            config.interpolator.checkpoint,
            config_path,
            *split_paths,
        ]
        if config.training.vessel_checkpoint is not None:
            manifest_files.append(config.training.vessel_checkpoint)
        if resume_checkpoint is not None:
            manifest_files.append(Path(resume_checkpoint).expanduser().resolve())
        write_manifest(
            run_path / "manifest.json",
            config=config,
            files=manifest_files,
        )

    for continuation_epoch in range(1, config.training.epochs + 1):
        epoch = start_epoch + continuation_epoch
        epoch_learning_rates = [
            float(group["lr"]) for group in optimizer.param_groups
        ]
        training_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_function,
            accelerator=accelerator,
            max_grad_norm=1.0,
            description=f"epoch {epoch}/{final_epoch} train",
        )
        scheduler.step()
        should_validate = (
            continuation_epoch % config.training.validation_every == 0
            or continuation_epoch == config.training.epochs
        )
        if not should_validate:
            if accelerator.is_main_process:
                _append_jsonl(
                    metrics_path,
                    {
                        "epoch": epoch,
                        "training": training_metrics,
                        "learning_rates": epoch_learning_rates,
                        "validation": None,
                        "eligible": None,
                        "best": False,
                    },
                )
            accelerator.wait_for_everyone()
            continue
        validation_metrics = _validate(
            model,
            validation_loader,
            accelerator,
            metrics=metric_suite,
            inference_steps=config.training.validation_inference_steps,
            resize_to_fit=config.training.validation_resize_to_fit,
            baseline=False,
            seed=config.seed,
            description=f"epoch {epoch}/{final_epoch} validation",
        )
        unwrapped = accelerator.unwrap_model(model)
        payload = _delta_payload(
            unwrapped,
            context_kind=config.context.kind,
            epoch=epoch,
            validation_metrics=validation_metrics,
            config_sha256=config_hash,
        )
        is_best = manager.consider_metrics(validation_metrics)
        if accelerator.is_main_process:
            DeltaCheckpointManager.save_delta(
                checkpoint_directory / "latest.pt",
                payload,
            )
            if is_best:
                DeltaCheckpointManager.save_delta(
                    checkpoint_directory / "best.pt",
                    payload,
                )
            _append_jsonl(
                metrics_path,
                {
                    "epoch": epoch,
                    "training": training_metrics,
                    "learning_rates": epoch_learning_rates,
                    "validation": validation_metrics,
                    "eligible": manager.is_eligible(validation_metrics),
                    "best": is_best,
                },
            )
        accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        _write_json(
            run_path / "summary.json",
            {
                "baseline_validation": baseline_metrics,
                "best_validation": manager.best_metrics,
                "epochs": final_epoch,
                "start_epoch": start_epoch,
                "resume_checkpoint": (
                    str(Path(resume_checkpoint).expanduser().resolve())
                    if resume_checkpoint is not None
                    else None
                ),
                "context_kind": config.context.kind,
            },
        )
    accelerator.wait_for_everyone()
    return run_path
