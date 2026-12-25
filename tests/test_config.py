import json
from pathlib import Path

import pytest

from memoir.config import ExperimentConfig


def minimal_config(tmp_path: Path) -> dict:
    return {
        "seed": 20260724,
        "data": {
            "triplet_root": "triplets",
            "flow_cache_root": "flows",
            "evaluation_list": "eval.txt",
            "history_length": 8,
            "crop_size": 256,
        },
        "interpolator": {
            "checkpoint": "model.pth",
            "args": "args.json",
            "inference_steps": 25,
            "reduction_factor": 4,
        },
        "context": {
            "kind": "vjepa_dense",
            "hub_repo": "facebookresearch/vjepa2",
            "hub_model": "vjepa2_1_vit_base_384",
            "input_size": 384,
            "patch_size": 16,
            "tubelet_size": 2,
            "context_channels": 256,
        },
        "training": {
            "epochs": 30,
            "batch_size": 8,
            "gradient_accumulation": 1,
            "learning_rate": 1e-4,
            "backbone_learning_rate": 1e-5,
            "train_backbone": True,
            "validation_batch_size": 4,
            "validation_every": 5,
            "validation_inference_steps": 8,
            "validation_resize_to_fit": True,
            "weight_decay": 0.01,
            "lambda_flow": 1.0,
            "lambda_charbonnier": 0.2,
            "lambda_lpips": 0.05,
            "mixed_precision": "bf16",
            "num_workers": 8,
        },
        "evaluation": {
            "fps": 5,
            "psnr_floor_db": -0.1,
            "save_videos": True,
        },
    }


def test_config_resolves_external_paths(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(minimal_config(tmp_path)))
    cfg = ExperimentConfig.from_json(path)
    assert cfg.data.history_length == 8
    assert cfg.interpolator.checkpoint == (tmp_path / "model.pth").resolve()
    assert cfg.data.triplet_root == (tmp_path / "triplets").resolve()
    assert cfg.training.validation_batch_size == 4
    assert cfg.training.validation_every == 5
    assert cfg.training.backbone_learning_rate == 1e-5
    assert cfg.training.lr_schedule == "constant"
    assert cfg.training.warmup_epochs == 0
    assert cfg.training.min_lr_ratio == 1.0
    assert cfg.training.train_backbone is True
    assert cfg.training.validation_inference_steps == 8
    assert cfg.training.validation_resize_to_fit is True
    assert cfg.training.lambda_vessel == 0.0
    assert cfg.training.vessel_checkpoint is None
    assert cfg.context.fusion == "additive"
    assert cfg.context.attention_dim == 256
    assert cfg.context.attention_heads == 8
    assert cfg.context.memory_grid == 16
    assert cfg.context.ffn_multiplier == 2


def test_config_accepts_multiscale_cross_attention(tmp_path: Path) -> None:
    payload = minimal_config(tmp_path)
    payload["context"]["fusion"] = "multiscale_cross_attention"

    config = ExperimentConfig.from_dict(payload, base_dir=tmp_path)

    assert config.context.fusion == "multiscale_cross_attention"


def test_config_accepts_cosine_schedule(tmp_path: Path) -> None:
    payload = minimal_config(tmp_path)
    payload["training"].update(
        lr_schedule="cosine",
        warmup_epochs=5,
        min_lr_ratio=0.05,
    )

    config = ExperimentConfig.from_dict(payload, base_dir=tmp_path)

    assert config.training.lr_schedule == "cosine"
    assert config.training.warmup_epochs == 5
    assert config.training.min_lr_ratio == 0.05


def test_config_accepts_optional_vessel_perception_loss(tmp_path: Path) -> None:
    payload = minimal_config(tmp_path)
    payload["training"].update(
        lambda_vessel=0.1,
        vessel_checkpoint="vessel/model.pth",
        vessel_feature_layers=[0, 1],
        vessel_feature_weights=[1.0, 2.0],
    )

    config = ExperimentConfig.from_dict(payload, base_dir=tmp_path)

    assert config.training.lambda_vessel == 0.1
    assert config.training.vessel_checkpoint == (
        tmp_path / "vessel/model.pth"
    ).resolve()
    assert config.training.vessel_feature_layers == (0, 1)
    assert config.training.vessel_feature_weights == (1.0, 2.0)


def test_multiscale_cross_attention_requires_trainable_backbone(
    tmp_path: Path,
) -> None:
    payload = minimal_config(tmp_path)
    payload["context"]["fusion"] = "multiscale_cross_attention"
    payload["training"]["train_backbone"] = False

    with pytest.raises(ValueError, match="train_backbone"):
        ExperimentConfig.from_dict(payload, base_dir=tmp_path)


def test_config_rejects_nonpositive_validation_batch_size(tmp_path: Path) -> None:
    payload = minimal_config(tmp_path)
    payload["training"]["validation_batch_size"] = 0
    with pytest.raises(ValueError, match="validation_batch_size"):
        ExperimentConfig.from_dict(payload, base_dir=tmp_path)


@pytest.mark.parametrize(
    "field",
    ["validation_inference_steps"],
)
def test_config_rejects_nonpositive_fast_validation_settings(
    tmp_path: Path,
    field: str,
) -> None:
    payload = minimal_config(tmp_path)
    payload["training"][field] = 0
    with pytest.raises(ValueError, match=field):
        ExperimentConfig.from_dict(payload, base_dir=tmp_path)


def test_config_rejects_wrong_backbone_contract(tmp_path: Path) -> None:
    payload = minimal_config(tmp_path)
    payload["interpolator"]["reduction_factor"] = 8
    with pytest.raises(ValueError, match="reduction_factor"):
        ExperimentConfig.from_dict(payload, base_dir=tmp_path)


def test_shared_four_gpu_config_uses_probed_validation_batch_size() -> None:
    config_path = (
        Path(__file__).parents[1] / "configs" / "vjepa_dense_4gpu_shared.json"
    )
    config = ExperimentConfig.from_json(config_path)
    assert config.training.validation_batch_size == 16
    assert config.training.validation_every == 5
    assert config.training.batch_size == 8
    assert config.training.train_backbone is True
    assert config.training.validation_inference_steps == 8
    assert config.training.validation_resize_to_fit is True
