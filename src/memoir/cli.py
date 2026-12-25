from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import torch

from memoir.backbones.motion_diffusion.checkpoint import load_interpolator
from memoir.config import ExperimentConfig
from memoir.evaluation.runner import evaluate
from memoir.training.runner import build_conditioned_model, train


TRAINABLE_CONTEXT_KINDS = (
    "raw_history",
    "vjepa_global",
    "vjepa_dense",
)
EVALUATION_CONTEXT_KINDS = ("none",) + TRAINABLE_CONTEXT_KINDS


def build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train causal history-conditioned MEMOIR.",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--context-kind",
        choices=TRAINABLE_CONTEXT_KINDS,
        required=True,
    )
    parser.add_argument("--run-directory", type=Path)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Continue from a training checkpoint using a fresh optimizer.",
    )
    return parser


def build_evaluate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the base interpolator and MEMOIR on the fixed video cohort.",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--context-kind",
        choices=EVALUATION_CONTEXT_KINDS,
        required=True,
    )
    parser.add_argument("--delta", type=Path)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--inference-steps", type=int)
    parser.add_argument("--resize-to-fit", action="store_true")
    return parser


def parse_evaluate_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = build_evaluate_parser()
    args = parser.parse_args(argv)
    if args.context_kind == "none" and args.delta is not None:
        parser.error("--delta is not allowed when --context-kind is none")
    if args.context_kind != "none" and args.delta is None:
        parser.error("--delta is required for conditioned evaluation")
    return args


def _override_context(
    config: ExperimentConfig,
    context_kind: str,
) -> ExperimentConfig:
    updated = replace(
        config,
        context=replace(config.context, kind=context_kind),
    )
    updated.validate()
    return updated


def _load_delta(model, path: Path, context_kind: str) -> None:
    checkpoint = torch.load(
        path.expanduser().resolve(),
        map_location="cpu",
        weights_only=False,
    )
    observed_hash = checkpoint.get("base_checkpoint_sha256")
    if observed_hash != model.base_checkpoint_sha256:
        raise RuntimeError(
            "Base checkpoint hash mismatch: "
            f"expected {model.base_checkpoint_sha256}, got {observed_hash}"
        )
    if checkpoint.get("context_kind") != context_kind:
        raise RuntimeError(
            "Delta context kind mismatch: "
            f"expected {context_kind}, got {checkpoint.get('context_kind')}"
        )
    model.adapter.load_state_dict(checkpoint["adapter"], strict=True)
    model.injector.load_state_dict(checkpoint["injector"], strict=True)
    if "backbone_model" in checkpoint:
        model.backbone.model.load_state_dict(
            checkpoint["backbone_model"],
            strict=True,
        )


def _default_evaluation_directory(context_kind: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Path("outputs") / f"{timestamp}_{context_kind}"


def load_evaluation_paths(list_path: str | Path) -> list[Path]:
    source = Path(list_path).expanduser().resolve()
    paths = []
    for line in source.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = source.parent / path
        paths.append(path.resolve())
    if not paths:
        raise ValueError(f"Evaluation list is empty: {source}")
    return paths


def _write_evaluation_result(output: Path, result) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(result.summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output / "frames.jsonl").open("w", encoding="utf-8") as handle:
        for row in result.frame_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _prepare_evaluation_models(
    config: ExperimentConfig,
    *,
    context_kind: str,
    delta: Path | None,
    device: torch.device,
):
    baseline = load_interpolator(config.interpolator.args, config.interpolator.checkpoint)
    for parameter in baseline.parameters():
        parameter.requires_grad = False
    baseline = baseline.to(device).eval()
    if context_kind == "none":
        return baseline, baseline

    if delta is None:
        raise ValueError("conditioned evaluation requires a delta checkpoint")
    conditioned = build_conditioned_model(config)
    _load_delta(conditioned, delta, context_kind)
    conditioned = conditioned.to(device).eval()
    return baseline, conditioned


def train_main(argv: Sequence[str] | None = None) -> int:
    args = build_train_parser().parse_args(argv)
    config = _override_context(
        ExperimentConfig.from_json(args.config),
        args.context_kind,
    )
    run_path = train(
        config,
        run_directory=args.run_directory,
        resume_checkpoint=args.resume,
    )
    print(run_path)
    return 0


def evaluate_main(argv: Sequence[str] | None = None) -> int:
    args = parse_evaluate_args(argv)
    config = _override_context(
        ExperimentConfig.from_json(args.config),
        args.context_kind,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline, conditioned = _prepare_evaluation_models(
        config,
        context_kind=args.context_kind,
        delta=args.delta,
        device=device,
    )

    video_paths = load_evaluation_paths(config.data.evaluation_list)
    output = (
        args.output_directory
        if args.output_directory is not None
        else _default_evaluation_directory(args.context_kind)
    ).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Evaluation output already exists: {output}")
    output.mkdir()
    result = evaluate(
        config,
        baseline,
        conditioned,
        video_paths,
        output_directory=output / "videos",
        bootstrap_draws=args.bootstrap_draws,
        batch_size=args.batch_size,
        inference_steps=args.inference_steps,
        resize_to_fit=args.resize_to_fit,
    )
    _write_evaluation_result(output, result)
    print(output)
    return 0
