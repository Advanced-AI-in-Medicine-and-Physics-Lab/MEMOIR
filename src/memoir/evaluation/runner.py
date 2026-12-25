from __future__ import annotations

import math
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import cv2
import numpy as np
import torch
from torch import nn

from .metrics import FrameMetrics
from .video import ComparisonVideoWriter


@dataclass(frozen=True)
class EvaluationResult:
    frame_rows: list[dict[str, Any]]
    summary: dict[str, Any]
    frame_count: int
    video_count: int
    video_paths: dict[str, str]


def classify_history_bin(valid_count: int) -> str:
    if valid_count == 1:
        return "cold_start"
    if 2 <= valid_count <= 3:
        return "history_2_3"
    if 4 <= valid_count <= 7:
        return "history_4_7"
    if valid_count == 8:
        return "history_8"
    raise ValueError(f"history count must be between 1 and 8, got {valid_count}")


def classify_high_motion(linear_error: float, threshold: float) -> bool:
    return float(linear_error) >= float(threshold)


def retain_recent_history(
    history_valid: torch.Tensor,
    visible_count: int,
) -> torch.Tensor:
    """Keep only the most recent valid history entries in each sample."""
    if history_valid.ndim != 2:
        raise ValueError("history_valid must have shape [B,T]")
    if not 0 <= visible_count <= history_valid.shape[1]:
        raise ValueError("visible_count must be between zero and history length")
    valid = history_valid.to(dtype=torch.bool)
    if visible_count == 0:
        return torch.zeros_like(valid)
    reverse_rank = valid.flip(1).cumsum(dim=1).flip(1)
    return valid & (reverse_rank <= visible_count)


def _decode_video(path: Path) -> torch.Tensor:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open evaluation video: {path}")
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(torch.from_numpy(gray.copy()).float().unsqueeze(0) / 255.0)
    finally:
        capture.release()
    if len(frames) < 3:
        raise ValueError(f"Evaluation video needs at least three frames: {path}")
    return torch.stack(frames)


def _model_device(model: nn.Module) -> torch.device:
    parameter = next(model.parameters(), None)
    return parameter.device if parameter is not None else torch.device("cpu")


def _seed_everything(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _run_timed(
    model: nn.Module,
    call,
    *,
    device: torch.device,
    mixed_precision: str = "no",
) -> tuple[torch.Tensor, float, int]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(device)
    started = time.perf_counter()
    if device.type == "cuda" and mixed_precision in {"bf16", "fp16"}:
        autocast = torch.autocast(
            device_type="cuda",
            dtype=(
                torch.bfloat16
                if mixed_precision == "bf16"
                else torch.float16
            ),
        )
    else:
        autocast = nullcontext()
    with torch.inference_mode(), autocast:
        output = call()
    _synchronize(device)
    elapsed = time.perf_counter() - started
    prediction = output[0] if isinstance(output, (tuple, list)) else output
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else 0
    )
    return prediction, elapsed, peak_memory


def _latent_generators(
    seeds: list[int],
    device: torch.device,
) -> list[torch.Generator]:
    return [torch.Generator(device=device).manual_seed(seed) for seed in seeds]


def _causal_inputs(
    frames: torch.Tensor,
    target_index: int,
    history_length: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    anchor_indices = list(range(0, target_index, 2))[-history_length:]
    valid_count = len(anchor_indices)
    pad_count = history_length - valid_count
    padded_indices = [anchor_indices[0]] * pad_count + anchor_indices
    history = frames[padded_indices].unsqueeze(0)
    history_valid = torch.tensor(
        [[False] * pad_count + [True] * valid_count],
        dtype=torch.bool,
    )
    offsets = [index - target_index for index in anchor_indices]
    history_offsets = torch.tensor(
        [[offsets[0]] * pad_count + offsets],
        dtype=torch.float32,
    )
    endpoints = torch.stack(
        [frames[target_index - 1], frames[target_index + 1]],
        dim=1,
    ).unsqueeze(0)
    return history, history_valid, history_offsets, endpoints


def _paired_difference(conditioned: float, baseline: float) -> float:
    if math.isinf(conditioned) and conditioned == baseline:
        return 0.0
    return conditioned - baseline


def paired_video_bootstrap(
    rows: Iterable[Mapping[str, Any]],
    *,
    draws: int = 10_000,
    seed: int = 20260724,
) -> dict[str, dict[str, float]]:
    rows = list(rows)
    if not rows:
        raise ValueError("cannot bootstrap empty frame rows")
    if draws < 1:
        raise ValueError("bootstrap draws must be positive")
    metric_names = sorted(
        key.removeprefix("baseline_")
        for key in rows[0]
        if key.startswith("baseline_")
        and f"conditioned_{key.removeprefix('baseline_')}" in rows[0]
    )
    by_video: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_video[str(row["video_id"])].append(row)
    video_ids = sorted(by_video)
    generator = np.random.default_rng(seed)
    result = {}
    for metric in metric_names:
        per_video = np.asarray(
            [
                np.mean(
                    [
                        _paired_difference(
                            float(row[f"conditioned_{metric}"]),
                            float(row[f"baseline_{metric}"]),
                        )
                        for row in by_video[video_id]
                    ]
                )
                for video_id in video_ids
            ],
            dtype=np.float64,
        )
        if not np.isfinite(per_video).all():
            raise ValueError(f"non-finite paired {metric} differences")
        sampled_indices = generator.integers(
            0,
            len(video_ids),
            size=(draws, len(video_ids)),
        )
        bootstrap_means = per_video[sampled_indices].mean(axis=1)
        result[metric] = {
            "mean": float(per_video.mean()),
            "lower": float(np.percentile(bootstrap_means, 2.5)),
            "upper": float(np.percentile(bootstrap_means, 97.5)),
        }
    return result


def _aggregate_model_metrics(
    rows: list[dict[str, Any]],
    prefix: str,
) -> dict[str, Any]:
    names = sorted(
        key.removeprefix(prefix)
        for key in rows[0]
        if key.startswith(prefix)
    )
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_video[row["video_id"]].append(row)

    def means(group: list[dict[str, Any]]) -> dict[str, float]:
        return {
            name: float(np.mean([row[f"{prefix}{name}"] for row in group]))
            for name in names
        }

    return {
        "pooled": means(rows),
        "videos": {
            video_id: means(group)
            for video_id, group in sorted(by_video.items())
        },
    }


def _mean_delta(rows: list[dict[str, Any]], metric: str) -> float | None:
    if not rows or f"baseline_{metric}" not in rows[0]:
        return None
    by_video: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_video[row["video_id"]].append(
            _paired_difference(
                row[f"conditioned_{metric}"],
                row[f"baseline_{metric}"],
            )
        )
    return float(
        np.mean([np.mean(values) for values in by_video.values()])
    )


def _parameter_summary(model: nn.Module) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }


def evaluate(
    config,
    baseline: nn.Module,
    conditioned: nn.Module,
    video_list: Iterable[str | Path],
    *,
    metrics: FrameMetrics | None = None,
    output_directory: str | Path | None = None,
    bootstrap_draws: int = 10_000,
    batch_size: int = 1,
    inference_steps: int | None = None,
    resize_to_fit: bool = False,
) -> EvaluationResult:
    if batch_size < 1:
        raise ValueError("evaluation batch_size must be positive")
    inference_steps = (
        config.interpolator.inference_steps
        if inference_steps is None
        else inference_steps
    )
    if inference_steps < 1:
        raise ValueError("evaluation inference_steps must be positive")
    paths = [Path(path).expanduser().resolve() for path in video_list]
    if not paths:
        raise ValueError("evaluation video list is empty")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing evaluation video(s): " + ", ".join(missing))
    metrics = FrameMetrics() if metrics is None else metrics
    baseline.eval()
    conditioned.eval()
    baseline_device = _model_device(baseline)
    conditioned_device = _model_device(conditioned)
    mixed_precision = getattr(
        getattr(config, "training", None),
        "mixed_precision",
        "no",
    )
    frame_rows: list[dict[str, Any]] = []
    total_source_frames = 0
    timing = {"baseline": [], "conditioned": []}
    peak_memory = {"baseline": 0, "conditioned": 0}
    cold_start_max_difference = 0.0
    written_videos: dict[str, str] = {}

    for video_position, path in enumerate(paths):
        frames = _decode_video(path)
        total_source_frames += frames.shape[0]
        video_id = path.stem
        baseline_reconstruction = frames.clone()
        conditioned_reconstruction = frames.clone()
        target_indices = list(range(1, frames.shape[0] - 1, 2))
        for batch_start in range(0, len(target_indices), batch_size):
            batch_indices = target_indices[batch_start : batch_start + batch_size]
            causal_inputs = [
                _causal_inputs(frames, target_index)
                for target_index in batch_indices
            ]
            history = torch.cat([inputs[0] for inputs in causal_inputs])
            valid = torch.cat([inputs[1] for inputs in causal_inputs])
            offsets = torch.cat([inputs[2] for inputs in causal_inputs])
            endpoints = torch.cat([inputs[3] for inputs in causal_inputs])
            target = torch.stack([frames[index] for index in batch_indices])
            frame_seeds = [
                config.seed + video_position * 100_000 + target_index
                for target_index in batch_indices
            ]

            baseline_endpoints = endpoints.to(baseline_device, non_blocking=True)
            _seed_everything(frame_seeds[0], baseline_device)
            baseline_prediction, elapsed, memory = _run_timed(
                baseline,
                lambda: baseline(
                    baseline_endpoints,
                    num_inference_steps=inference_steps,
                    resize_to_fit=resize_to_fit,
                    latent_generators=_latent_generators(
                        frame_seeds,
                        baseline_device,
                    ),
                ),
                device=baseline_device,
                mixed_precision=mixed_precision,
            )
            seconds_per_frame = elapsed / len(batch_indices)
            timing["baseline"].extend(
                [seconds_per_frame] * len(batch_indices)
            )
            peak_memory["baseline"] = max(peak_memory["baseline"], memory)

            if conditioned is baseline:
                conditioned_prediction = baseline_prediction
                conditioned_elapsed = elapsed
                conditioned_memory = memory
            else:
                conditioned_endpoints = endpoints.to(
                    conditioned_device,
                    non_blocking=True,
                )
                _seed_everything(frame_seeds[0], conditioned_device)
                conditioned_prediction, conditioned_elapsed, conditioned_memory = _run_timed(
                    conditioned,
                    lambda: conditioned(
                        history=history.to(conditioned_device, non_blocking=True),
                        history_valid=valid.to(
                            conditioned_device,
                            non_blocking=True,
                        ),
                        history_offsets=offsets.to(
                            conditioned_device,
                            non_blocking=True,
                        ),
                        endpoints=conditioned_endpoints,
                        num_inference_steps=inference_steps,
                        resize_to_fit=resize_to_fit,
                        latent_generators=_latent_generators(
                            frame_seeds,
                            conditioned_device,
                        ),
                    ),
                    device=conditioned_device,
                    mixed_precision=mixed_precision,
                )
            conditioned_seconds_per_frame = conditioned_elapsed / len(
                batch_indices
            )
            timing["conditioned"].extend(
                [conditioned_seconds_per_frame] * len(batch_indices)
            )
            peak_memory["conditioned"] = max(
                peak_memory["conditioned"],
                conditioned_memory,
            )

            baseline_prediction_cpu = baseline_prediction.detach().cpu()
            conditioned_prediction_cpu = conditioned_prediction.detach().cpu()
            baseline_scores = metrics.compute(
                baseline_prediction,
                target.to(baseline_device, non_blocking=True),
            )
            conditioned_scores = (
                baseline_scores
                if conditioned is baseline
                else metrics.compute(
                    conditioned_prediction,
                    target.to(conditioned_device, non_blocking=True),
                )
            )
            linear_prediction = endpoints.mean(dim=2)
            linear_errors = (
                (linear_prediction - target).square().flatten(1).mean(dim=1)
            )
            valid_counts = valid.sum(dim=1)
            for local_index, target_index in enumerate(batch_indices):
                baseline_reconstruction[target_index] = (
                    baseline_prediction_cpu[local_index]
                )
                conditioned_reconstruction[target_index] = (
                    conditioned_prediction_cpu[local_index]
                )
                valid_count = int(valid_counts[local_index])
                row: dict[str, Any] = {
                    "video_id": video_id,
                    "source_frame_index": target_index,
                    "history_valid_count": valid_count,
                    "history_bin": classify_history_bin(valid_count),
                    "linear_blend_mse": float(linear_errors[local_index]),
                }
                for name, values in baseline_scores.items():
                    row[f"baseline_{name}"] = float(values[local_index])
                for name, values in conditioned_scores.items():
                    row[f"conditioned_{name}"] = float(values[local_index])
                frame_rows.append(row)
                if valid_count == 1:
                    cold_start_max_difference = max(
                        cold_start_max_difference,
                        float(
                            (
                                conditioned_prediction_cpu[local_index]
                                - baseline_prediction_cpu[local_index]
                            ).abs().max()
                        ),
                    )

        if config.evaluation.save_videos and output_directory is not None:
            output_path = Path(output_directory) / f"{video_id}.mp4"
            ComparisonVideoWriter(fps=config.evaluation.fps).write(
                output_path,
                frames,
                baseline_reconstruction,
                conditioned_reconstruction,
                video_id=video_id,
            )
            written_videos[video_id] = str(output_path.resolve())
        print(
            f"[{video_position + 1}/{len(paths)}] evaluated {video_id}",
            flush=True,
        )

    threshold = float(
        np.percentile(
            [row["linear_blend_mse"] for row in frame_rows],
            75,
        )
    )
    for row in frame_rows:
        row["high_motion"] = classify_high_motion(
            row["linear_blend_mse"],
            threshold,
        )
    confidence_intervals = paired_video_bootstrap(
        frame_rows,
        draws=bootstrap_draws,
        seed=config.seed,
    )
    high_motion_rows = [row for row in frame_rows if row["high_motion"]]
    history_slices = {
        history_bin: {
            "count": len(group),
            "baseline": _aggregate_model_metrics(group, "baseline_")["pooled"],
            "conditioned": _aggregate_model_metrics(
                group,
                "conditioned_",
            )["pooled"],
        }
        for history_bin in (
            "cold_start",
            "history_2_3",
            "history_4_7",
            "history_8",
        )
        if (
            group := [
                row for row in frame_rows if row["history_bin"] == history_bin
            ]
        )
    }

    psnr_condition = (
        "psnr_float" in confidence_intervals
        and confidence_intervals["psnr_float"]["lower"]
        >= config.evaluation.psnr_floor_db
    )
    lpips_condition = (
        "lpips" in confidence_intervals
        and confidence_intervals["lpips"]["upper"] < 0
    )
    dists_condition = (
        "dists" in confidence_intervals
        and confidence_intervals["dists"]["upper"] < 0
    )
    full_lpips = _mean_delta(frame_rows, "lpips")
    full_dists = _mean_delta(frame_rows, "dists")
    high_lpips = _mean_delta(high_motion_rows, "lpips")
    high_dists = _mean_delta(high_motion_rows, "dists")
    high_lpips_condition = (
        full_lpips is not None
        and high_lpips is not None
        and high_lpips <= full_lpips
    )
    high_dists_condition = (
        full_dists is not None
        and high_dists is not None
        and high_dists <= full_dists
    )
    advancement_conditions = {
        "psnr_floor": bool(psnr_condition),
        "lpips_confidence": bool(lpips_condition),
        "dists_confidence": bool(dists_condition),
        "cold_start_parity": cold_start_max_difference == 0.0,
        "high_motion_lpips": bool(high_lpips_condition),
        "high_motion_dists": bool(high_dists_condition),
    }
    summary = {
        "baseline": _aggregate_model_metrics(frame_rows, "baseline_"),
        "conditioned": _aggregate_model_metrics(frame_rows, "conditioned_"),
        "confidence_intervals_conditioned_minus_baseline": confidence_intervals,
        "high_motion_threshold": threshold,
        "high_motion_count": len(high_motion_rows),
        "history_slices": history_slices,
        "cold_start_max_abs_difference": cold_start_max_difference,
        "parameters": {
            "baseline": _parameter_summary(baseline),
            "conditioned": _parameter_summary(conditioned),
        },
        "performance": {
            name: {
                "mean_seconds_per_interpolated_frame": float(
                    np.mean(timing[name])
                ),
                "peak_allocated_cuda_bytes": peak_memory[name],
            }
            for name in ("baseline", "conditioned")
        },
        "inference": {
            "batch_size": batch_size,
            "inference_steps": inference_steps,
            "resize_to_fit": resize_to_fit,
        },
        "advancement_conditions": advancement_conditions,
        "advancement_pass": all(advancement_conditions.values()),
        "frame_count": total_source_frames,
        "interpolated_frame_count": len(frame_rows),
        "video_count": len(paths),
    }
    return EvaluationResult(
        frame_rows=frame_rows,
        summary=summary,
        frame_count=total_source_frames,
        video_count=len(paths),
        video_paths=written_videos,
    )
