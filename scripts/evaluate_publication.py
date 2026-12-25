from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from memoir.backbones.motion_diffusion.checkpoint import load_interpolator
from memoir.cli import _load_delta
from memoir.config import ExperimentConfig
from memoir.evaluation.metrics import FrameMetrics, MetricAccumulator
from memoir.evaluation.runner import (
    _causal_inputs,
    _decode_video,
    _latent_generators,
    classify_history_bin,
)
from memoir.training.runner import build_conditioned_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export lossless predictions and flows for a MEMOIR variant."
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--delta", type=Path)
    parser.add_argument("--video-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--inference-steps", type=int, default=25)
    parser.add_argument("--resize-to-fit", action="store_true")
    parser.add_argument("--save-raw-flows", action="store_true")
    parser.add_argument("--limit-videos", type=int)
    return parser.parse_args()


def save_tensor(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = torch.round(tensor.detach().float().cpu().squeeze() * 255.0).clamp(0, 255)
    if not cv2.imwrite(str(path), image.to(torch.uint8).numpy()):
        raise RuntimeError(f"failed to write image: {path}")


def flow_color(flow: torch.Tensor, maximum_magnitude: float = 32.0) -> np.ndarray:
    array = flow.detach().float().cpu().numpy()
    magnitude, angle = cv2.cartToPolar(array[0], array[1], angleInDegrees=True)
    hsv = np.zeros((*magnitude.shape, 3), dtype=np.uint8)
    hsv[..., 0] = np.round(angle / 2.0).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.round(np.clip(magnitude / maximum_magnitude, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def save_flow_outputs(
    output: Path,
    video_id: str,
    frame_index: int,
    flow: torch.Tensor,
    save_raw: bool,
) -> None:
    root = output / "flows" / video_id
    root.mkdir(parents=True, exist_ok=True)
    for direction, channels in (("to_previous", flow[:2]), ("to_next", flow[2:4])):
        image_path = root / f"{frame_index:05d}_{direction}.png"
        if not cv2.imwrite(str(image_path), flow_color(channels)):
            raise RuntimeError(f"failed to write flow image: {image_path}")
    if save_raw:
        raw_root = output / "raw_flows" / video_id
        raw_root.mkdir(parents=True, exist_ok=True)
        np.save(raw_root / f"{frame_index:05d}.npy", flow.detach().float().cpu().numpy().astype(np.float16))


def load_model(
    config: ExperimentConfig,
    delta: Path | None,
    device: torch.device,
) -> torch.nn.Module:
    if delta is None:
        model = load_interpolator(config.interpolator.args, config.interpolator.checkpoint)
        for parameter in model.parameters():
            parameter.requires_grad = False
        return model.to(device).eval()
    model = build_conditioned_model(config)
    _load_delta(model, delta, config.context.kind)
    return model.to(device).eval()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = ExperimentConfig.from_json(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(config, args.delta, device)
    metrics = FrameMetrics(include_learned=True)
    accumulator = MetricAccumulator()
    frame_metadata: list[dict[str, object]] = []
    video_paths = [Path(line.strip()).resolve() for line in args.video_list.read_text().splitlines() if line.strip()]
    if args.limit_videos is not None:
        video_paths = video_paths[: args.limit_videos]
    missing = [str(path) for path in video_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing evaluation videos: {missing}")

    run_config = {
        "label": args.label,
        "config": str(args.config.resolve()),
        "delta": str(args.delta.resolve()) if args.delta else None,
        "video_list": str(args.video_list.resolve()),
        "batch_size": args.batch_size,
        "inference_steps": args.inference_steps,
        "resize_to_fit": args.resize_to_fit,
        "save_raw_flows": args.save_raw_flows,
        "limit_videos": args.limit_videos,
        "device": str(device),
    }
    (output / "run.json").write_text(json.dumps(run_config, indent=2) + "\n")
    elapsed_seconds = 0.0
    peak_memory = 0
    mixed_precision = config.training.mixed_precision

    for video_position, path in enumerate(video_paths):
        frames = _decode_video(path)
        video_id = path.stem
        indices = list(range(1, frames.shape[0] - 1, 2))
        print(f"[{video_position + 1}/{len(video_paths)}] {video_id}", flush=True)
        for batch_start in range(0, len(indices), args.batch_size):
            batch_indices = indices[batch_start : batch_start + args.batch_size]
            causal = [_causal_inputs(frames, index) for index in batch_indices]
            history = torch.cat([item[0] for item in causal]).to(device)
            valid = torch.cat([item[1] for item in causal]).to(device)
            offsets = torch.cat([item[2] for item in causal]).to(device)
            endpoints = torch.cat([item[3] for item in causal]).to(device)
            target = torch.stack([frames[index] for index in batch_indices]).to(device)
            seeds = [config.seed + video_position * 100_000 + index for index in batch_indices]
            generators = _latent_generators(seeds, device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            autocast = (
                torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16 if mixed_precision == "bf16" else torch.float16,
                )
                if device.type == "cuda" and mixed_precision in {"bf16", "fp16"}
                else nullcontext()
            )
            with torch.inference_mode(), autocast:
                if args.delta is None:
                    prediction, flows = model(
                        endpoints,
                        num_inference_steps=args.inference_steps,
                        resize_to_fit=args.resize_to_fit,
                        latent_generators=generators,
                    )
                else:
                    prediction, flows = model(
                        history=history,
                        history_valid=valid,
                        history_offsets=offsets,
                        endpoints=endpoints,
                        num_inference_steps=args.inference_steps,
                        resize_to_fit=args.resize_to_fit,
                        latent_generators=generators,
                    )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_memory = max(peak_memory, int(torch.cuda.max_memory_allocated(device)))
            elapsed_seconds += time.perf_counter() - started
            scores = metrics.compute(prediction, target)
            valid_counts = valid.sum(dim=1)
            for local_index, frame_index in enumerate(batch_indices):
                values = {key: value[local_index] for key, value in scores.items()}
                accumulator.update(video_id, str(frame_index), values)
                valid_count = int(valid_counts[local_index])
                frame_metadata.append(
                    {
                        "history_valid_count": valid_count,
                        "history_bin": classify_history_bin(valid_count),
                    }
                )
                save_tensor(output / "predictions" / video_id / f"{frame_index:05d}.png", prediction[local_index])
                save_tensor(output / "errors" / video_id / f"{frame_index:05d}.png", (prediction[local_index] - target[local_index]).abs())
                save_flow_outputs(
                    output,
                    video_id,
                    frame_index,
                    flows[local_index],
                    args.save_raw_flows,
                )

    summary = accumulator.summary()
    summary.update(
        {
            "method": args.label,
            "elapsed_inference_seconds": elapsed_seconds,
            "seconds_per_frame": elapsed_seconds / summary["num_frames"],
            "peak_memory_bytes": peak_memory,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        }
    )
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "frames.jsonl").open("w") as handle:
        for row, metadata in zip(accumulator.rows, frame_metadata, strict=True):
            handle.write(json.dumps(row | metadata, sort_keys=True) + "\n")
    print(json.dumps({key: summary[key] for key in ("method", "num_videos", "num_frames", "pooled", "seconds_per_frame", "peak_memory_bytes")}, indent=2))


if __name__ == "__main__":
    main()
