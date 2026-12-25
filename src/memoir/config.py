from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


def _path(value: str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return (base_dir / path).resolve() if not path.is_absolute() else path.resolve()


def _optional_path(value: Any, base_dir: Path) -> Path | None:
    return None if value is None else _path(str(value), base_dir)


def _section(payload: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = payload.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"missing or invalid '{name}' configuration section")
    return value


@dataclass(frozen=True)
class DataConfig:
    triplet_root: Path
    flow_cache_root: Path
    evaluation_list: Path
    history_length: int
    crop_size: int


@dataclass(frozen=True)
class InterpolatorConfig:
    checkpoint: Path
    args: Path
    inference_steps: int
    reduction_factor: int


@dataclass(frozen=True)
class ContextConfig:
    kind: str
    fusion: str
    attention_dim: int
    attention_heads: int
    memory_grid: int
    ffn_multiplier: int
    hub_repo: str
    hub_model: str
    input_size: int
    patch_size: int
    tubelet_size: int
    context_channels: int


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    batch_size: int
    validation_batch_size: int
    validation_every: int
    validation_inference_steps: int
    validation_resize_to_fit: bool
    gradient_accumulation: int
    learning_rate: float
    backbone_learning_rate: float
    lr_schedule: str
    warmup_epochs: int
    min_lr_ratio: float
    train_backbone: bool
    initialize_backbone: bool
    weight_decay: float
    lambda_flow: float
    lambda_charbonnier: float
    lambda_lpips: float
    lambda_vessel: float
    vessel_checkpoint: Path | None
    vessel_feature_layers: tuple[int, ...]
    vessel_feature_weights: tuple[float, ...]
    mixed_precision: str
    num_workers: int


@dataclass(frozen=True)
class EvaluationConfig:
    fps: int
    psnr_floor_db: float
    save_videos: bool


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    data: DataConfig
    interpolator: InterpolatorConfig
    context: ContextConfig
    training: TrainingConfig
    evaluation: EvaluationConfig

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        config_path = Path(path).expanduser().resolve()
        with config_path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload, base_dir=config_path.parent)

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        base_dir: str | Path,
    ) -> "ExperimentConfig":
        base = Path(base_dir).expanduser().resolve()
        data = _section(payload, "data")
        interpolator = _section(payload, "interpolator")
        context = _section(payload, "context")
        training = _section(payload, "training")
        evaluation = _section(payload, "evaluation")
        config = cls(
            seed=int(payload["seed"]),
            data=DataConfig(
                triplet_root=_path(str(data["triplet_root"]), base),
                flow_cache_root=_path(str(data["flow_cache_root"]), base),
                evaluation_list=_path(str(data["evaluation_list"]), base),
                history_length=int(data["history_length"]),
                crop_size=int(data["crop_size"]),
            ),
            interpolator=InterpolatorConfig(
                checkpoint=_path(str(interpolator["checkpoint"]), base),
                args=_path(str(interpolator["args"]), base),
                inference_steps=int(interpolator["inference_steps"]),
                reduction_factor=int(interpolator["reduction_factor"]),
            ),
            context=ContextConfig(
                kind=str(context["kind"]),
                fusion=str(context.get("fusion", "additive")),
                attention_dim=int(context.get("attention_dim", 256)),
                attention_heads=int(context.get("attention_heads", 8)),
                memory_grid=int(context.get("memory_grid", 16)),
                ffn_multiplier=int(context.get("ffn_multiplier", 2)),
                hub_repo=str(context["hub_repo"]),
                hub_model=str(context["hub_model"]),
                input_size=int(context["input_size"]),
                patch_size=int(context["patch_size"]),
                tubelet_size=int(context["tubelet_size"]),
                context_channels=int(context["context_channels"]),
            ),
            training=TrainingConfig(
                epochs=int(training["epochs"]),
                batch_size=int(training["batch_size"]),
                validation_batch_size=int(training["validation_batch_size"]),
                validation_every=int(training.get("validation_every", 1)),
                validation_inference_steps=int(
                    training["validation_inference_steps"]
                ),
                validation_resize_to_fit=bool(
                    training["validation_resize_to_fit"]
                ),
                gradient_accumulation=int(training["gradient_accumulation"]),
                learning_rate=float(training["learning_rate"]),
                backbone_learning_rate=float(
                    training.get("backbone_learning_rate", training["learning_rate"])
                ),
                lr_schedule=str(training.get("lr_schedule", "constant")),
                warmup_epochs=int(training.get("warmup_epochs", 0)),
                min_lr_ratio=float(training.get("min_lr_ratio", 1.0)),
                train_backbone=bool(training.get("train_backbone", False)),
                initialize_backbone=bool(
                    training.get("initialize_backbone", False)
                ),
                weight_decay=float(training["weight_decay"]),
                lambda_flow=float(training["lambda_flow"]),
                lambda_charbonnier=float(training["lambda_charbonnier"]),
                lambda_lpips=float(training["lambda_lpips"]),
                lambda_vessel=float(training.get("lambda_vessel", 0.0)),
                vessel_checkpoint=_optional_path(
                    training.get("vessel_checkpoint"), base
                ),
                vessel_feature_layers=tuple(
                    int(index)
                    for index in training.get(
                        "vessel_feature_layers", [0, 1, 2, 3, 4]
                    )
                ),
                vessel_feature_weights=tuple(
                    float(weight)
                    for weight in training.get(
                        "vessel_feature_weights", [1.0, 1.0, 1.0, 1.0, 1.0]
                    )
                ),
                mixed_precision=str(training["mixed_precision"]),
                num_workers=int(training["num_workers"]),
            ),
            evaluation=EvaluationConfig(
                fps=int(evaluation["fps"]),
                psnr_floor_db=float(evaluation["psnr_floor_db"]),
                save_videos=bool(evaluation["save_videos"]),
            ),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.data.history_length != 8:
            raise ValueError("history_length must be exactly 8")
        if self.training.validation_batch_size < 1:
            raise ValueError("validation_batch_size must be positive")
        if self.training.validation_every < 1:
            raise ValueError("validation_every must be positive")
        if self.training.validation_inference_steps < 1:
            raise ValueError("validation_inference_steps must be positive")
        if self.training.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.training.backbone_learning_rate <= 0:
            raise ValueError("backbone_learning_rate must be positive")
        if self.training.lr_schedule not in {"constant", "cosine"}:
            raise ValueError("lr_schedule must be constant or cosine")
        if self.training.warmup_epochs < 0:
            raise ValueError("warmup_epochs must be nonnegative")
        if self.training.warmup_epochs >= self.training.epochs:
            raise ValueError("warmup_epochs must be less than epochs")
        if not 0 < self.training.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in (0,1]")
        if self.interpolator.reduction_factor != 4:
            raise ValueError("reduction_factor must be 4 for the selected checkpoint")
        if self.context.tubelet_size != 2:
            raise ValueError("tubelet_size must be 2")
        if self.context.input_size % self.context.patch_size:
            raise ValueError("context input_size must be divisible by patch_size")
        if self.context.fusion not in {"additive", "multiscale_cross_attention"}:
            raise ValueError(
                "context fusion must be additive or multiscale_cross_attention"
            )
        if (
            self.context.fusion == "multiscale_cross_attention"
            and not self.training.train_backbone
        ):
            raise ValueError(
                "multiscale cross-attention requires train_backbone=true"
            )
        if self.context.attention_dim < 1:
            raise ValueError("context attention_dim must be positive")
        if self.context.attention_heads < 1:
            raise ValueError("context attention_heads must be positive")
        if self.context.attention_dim % self.context.attention_heads:
            raise ValueError(
                "context attention_dim must be divisible by attention_heads"
            )
        if self.context.memory_grid < 1:
            raise ValueError("context memory_grid must be positive")
        if self.context.ffn_multiplier < 1:
            raise ValueError("context ffn_multiplier must be positive")
        if self.training.lambda_vessel < 0:
            raise ValueError("lambda_vessel must be nonnegative")
        if (
            self.training.lambda_vessel > 0
            and self.training.vessel_checkpoint is None
        ):
            raise ValueError("lambda_vessel > 0 requires vessel_checkpoint")
        if len(self.training.vessel_feature_layers) != len(
            self.training.vessel_feature_weights
        ):
            raise ValueError(
                "vessel feature layers and weights must have equal length"
            )
        if self.training.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError("mixed_precision must be one of: no, fp16, bf16")
