from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .model import MotionDiffusionInterpolator
from .synthesis import SynthesisNet


SUPPORTED_DIMS = [256, 256, 512, 512, 1024]


def _load_args(path: str | Path) -> dict[str, Any]:
    args_path = Path(path).expanduser().resolve()
    with args_path.open(encoding="utf-8") as handle:
        args = json.load(handle)
    if not isinstance(args, dict):
        raise ValueError(f"interpolator args must be a JSON object: {args_path}")
    return args


def _validate_supported_args(args: dict[str, Any]) -> None:
    expected = {
        "dims": SUPPORTED_DIMS,
        "img_channels": 1,
        "gradual_stem": True,
        "reduction_factor": 4,
    }
    mismatches = [
        f"{name}={args.get(name)!r}, expected {value!r}"
        for name, value in expected.items()
        if args.get(name) != value
    ]
    if mismatches:
        details = "; ".join(mismatches)
        raise ValueError(f"Unsupported interpolator checkpoint architecture: {details}")


def load_state_strict(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    key: str = "model",
) -> None:
    path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or key not in checkpoint:
        raise RuntimeError(f"Checkpoint {path} does not contain state key {key!r}")
    state = checkpoint[key]
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint state {key!r} is not a state dictionary")

    incompatible = model.load_state_dict(state, strict=False)
    errors = []
    if incompatible.unexpected_keys:
        errors.append(f"Unexpected key(s): {', '.join(incompatible.unexpected_keys)}")
    if incompatible.missing_keys:
        errors.append(f"Missing key(s): {', '.join(incompatible.missing_keys)}")
    if errors:
        raise RuntimeError("; ".join(errors))


def load_interpolator(
    args_path: str | Path,
    checkpoint_path: str | Path,
    *,
    initialize_diffusion: bool = False,
) -> MotionDiffusionInterpolator:
    args = _load_args(args_path)
    _validate_supported_args(args)

    synth_model = SynthesisNet(
        latent_dim=args["s_dim"],
        recurrent_min_res=args["s_recurrent_min_res"],
        normalize_inputs=args["s_norm_in"],
        align_corners=args["align_corners"],
        padding=args["padding"],
        interpolation=args["interpolation"],
        img_channels=args["img_channels"],
    )
    model = MotionDiffusionInterpolator(
        synth_model=synth_model,
        dims=args["dims"],
        T=args["T"],
        flow_scaler=args["flow_scaler"],
        prediction_type=args["prediction_type"],
        align_corners=args["align_corners"],
        clip_sample=args["clip_sample"],
        max_rel_offset=args["max_rel_offset"],
        beta_schedule=args["beta_schedule"],
        use_attn=args["use_attn"],
        norm_in=args["m_norm_in"],
        padding=args["padding"],
        interpolation=args["interpolation"],
        train_res=args.get("train_res", args["crop_size"]),
        in_channels=args["img_channels"],
        layers_per_block=args["layers_per_block"],
        attention_head_dim=args["attention_head_dim"],
        gradual_stem=args["gradual_stem"],
        reduction_factor=args["reduction_factor"],
        stem_stage_channels=args["stem_stage_channels"],
        flow_stem_stage_channels=args["flow_stem_stage_channels"],
    )
    if initialize_diffusion:
        path = Path(checkpoint_path).expanduser().resolve()
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint["model"]
        synthesis_state = {
            key.removeprefix("synth_model."): value
            for key, value in state.items()
            if key.startswith("synth_model.")
        }
        synth_model.load_state_dict(synthesis_state, strict=True)
    else:
        load_state_strict(model, checkpoint_path, key="model")
    model.eval()
    return model
