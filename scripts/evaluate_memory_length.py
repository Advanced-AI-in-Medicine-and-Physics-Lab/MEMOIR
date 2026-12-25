from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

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
    paired_video_bootstrap,
    retain_recent_history,
)
from memoir.training.runner import build_conditioned_model


DEFAULT_HISTORY_LENGTHS = tuple(range(9))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate MEMOIR history masking on targets with eight available "
            "causal frames."
        )
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--delta",
        type=Path,
        help="Conditioned checkpoint. Omit for the memory-free interpolator.",
    )
    parser.add_argument("--video-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history-lengths", type=int, nargs="+", default=DEFAULT_HISTORY_LENGTHS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--inference-steps", type=int, default=8)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument(
        "--seed",
        type=int,
        help="Override the config seed so all model variants use identical noise.",
    )
    parser.add_argument("--resize-to-fit", action="store_true")
    parser.add_argument("--limit-videos", type=int)
    return parser.parse_args()


def _validate_history_lengths(values: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    lengths = tuple(sorted(set(values)))
    if not lengths:
        raise ValueError("at least one history length is required")
    if any(length < 0 or length > 8 for length in lengths):
        raise ValueError("history lengths must be between zero and eight")
    if 0 not in lengths or 8 not in lengths:
        raise ValueError("history lengths must include zero and eight references")
    return lengths


def _video_paths(path: Path, limit: int | None) -> list[Path]:
    source = path.expanduser().resolve()
    paths = []
    for line in source.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        video = Path(value).expanduser()
        if not video.is_absolute():
            video = source.parent / video
        paths.append(video.resolve())
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise ValueError("video list is empty")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing evaluation videos: " + ", ".join(missing))
    return paths


def _autocast(device: torch.device, precision: str):
    if device.type != "cuda" or precision not in {"bf16", "fp16"}:
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _paired_rows(
    reference: list[dict[str, object]],
    candidate: list[dict[str, object]],
) -> list[dict[str, object]]:
    if len(reference) != len(candidate):
        raise ValueError("paired result lengths differ")
    rows = []
    for reference_row, candidate_row in zip(reference, candidate, strict=True):
        if (
            reference_row["video_id"] != candidate_row["video_id"]
            or reference_row["frame_id"] != candidate_row["frame_id"]
        ):
            raise ValueError("paired result identities differ")
        row: dict[str, object] = {
            "video_id": reference_row["video_id"],
            "frame_id": reference_row["frame_id"],
        }
        metric_names = reference_row.keys() - {"video_id", "frame_id"}
        for name in metric_names:
            row[f"baseline_{name}"] = reference_row[name]
            row[f"conditioned_{name}"] = candidate_row[name]
        rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    history_lengths = _validate_history_lengths(args.history_lengths)
    if args.batch_size < 1 or args.inference_steps < 1 or args.bootstrap_draws < 1:
        raise ValueError(
            "batch size, inference steps, and bootstrap draws must be positive"
        )

    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    output.mkdir(parents=True)

    config = ExperimentConfig.from_json(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.delta is None:
        model = load_interpolator(
            config.interpolator.args,
            config.interpolator.checkpoint,
        )
        for parameter in model.parameters():
            parameter.requires_grad = False
    else:
        model = build_conditioned_model(config)
        _load_delta(model, args.delta, config.context.kind)
    model = model.to(device).eval()
    metrics = FrameMetrics(include_learned=True)
    accumulators = {length: MetricAccumulator() for length in history_lengths}
    elapsed = {length: 0.0 for length in history_lengths}
    paths = _video_paths(args.video_list, args.limit_videos)
    evaluation_seed = config.seed if args.seed is None else args.seed

    run = {
        "label": args.label,
        "config": str(args.config.expanduser().resolve()),
        "delta": str(args.delta.expanduser().resolve()) if args.delta else None,
        "video_list": str(args.video_list.expanduser().resolve()),
        "history_lengths": history_lengths,
        "cohort_requirement": "eight_valid_history_frames",
        "mask_policy": "retain_most_recent",
        "batch_size": args.batch_size,
        "inference_steps": args.inference_steps,
        "bootstrap_draws": args.bootstrap_draws,
        "seed": evaluation_seed,
        "resize_to_fit": args.resize_to_fit,
        "limit_videos": args.limit_videos,
        "device": str(device),
    }
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

    frame_records: list[dict[str, object]] = []
    for video_position, path in enumerate(paths):
        frames = _decode_video(path)
        video_id = path.stem
        target_indices = [
            index
            for index in range(1, frames.shape[0] - 1, 2)
            if bool(_causal_inputs(frames, index)[1].all())
        ]
        print(
            f"[{video_position + 1}/{len(paths)}] {video_id}: "
            f"{len(target_indices)} full-history targets",
            flush=True,
        )
        for batch_start in range(0, len(target_indices), args.batch_size):
            batch_indices = target_indices[batch_start : batch_start + args.batch_size]
            causal = [_causal_inputs(frames, index) for index in batch_indices]
            history = torch.cat([item[0] for item in causal]).to(device)
            full_valid = torch.cat([item[1] for item in causal]).to(device)
            offsets = torch.cat([item[2] for item in causal]).to(device)
            endpoints = torch.cat([item[3] for item in causal]).to(device)
            target = torch.stack([frames[index] for index in batch_indices]).to(device)
            seeds = [
                evaluation_seed + video_position * 100_000 + index
                for index in batch_indices
            ]

            batch_scores: dict[int, dict[str, torch.Tensor]] = {}
            for length in history_lengths:
                if args.delta is None and batch_scores:
                    batch_scores[length] = next(iter(batch_scores.values()))
                    continue
                visible = retain_recent_history(full_valid, length)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                with torch.inference_mode(), _autocast(device, config.training.mixed_precision):
                    if args.delta is None:
                        prediction, _ = model(
                            endpoints,
                            num_inference_steps=args.inference_steps,
                            resize_to_fit=args.resize_to_fit,
                            latent_generators=_latent_generators(seeds, device),
                        )
                    else:
                        prediction, _ = model(
                            history=history,
                            history_valid=visible,
                            history_offsets=offsets,
                            endpoints=endpoints,
                            num_inference_steps=args.inference_steps,
                            resize_to_fit=args.resize_to_fit,
                            latent_generators=_latent_generators(seeds, device),
                        )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed[length] += time.perf_counter() - started
                batch_scores[length] = metrics.compute(prediction, target)

            for local_index, frame_index in enumerate(batch_indices):
                record: dict[str, object] = {
                    "video_id": video_id,
                    "frame_id": str(frame_index),
                    "source_frame_index": frame_index,
                    "available_history": 8,
                    "metrics": {},
                }
                for length in history_lengths:
                    values = {
                        name: float(scores[local_index])
                        for name, scores in batch_scores[length].items()
                    }
                    accumulators[length].update(video_id, str(frame_index), values)
                    record["metrics"][str(length)] = values
                frame_records.append(record)

    if not frame_records:
        raise RuntimeError("no targets have eight valid history frames")

    summaries = {}
    for length in history_lengths:
        result = accumulators[length].summary()
        summaries[str(length)] = {
            key: value
            for key, value in result.items()
            if key != "frames"
        }
    paired_vs_zero = {
        str(length): paired_video_bootstrap(
            _paired_rows(accumulators[0].rows, accumulators[length].rows),
            draws=args.bootstrap_draws,
            seed=evaluation_seed,
        )
        for length in history_lengths
        if length != 0
    }
    paired_vs_full = {
        str(length): paired_video_bootstrap(
            _paired_rows(accumulators[8].rows, accumulators[length].rows),
            draws=args.bootstrap_draws,
            seed=evaluation_seed,
        )
        for length in history_lengths
        if length != 8
    }
    summary = {
        "label": args.label,
        "num_videos": len({record["video_id"] for record in frame_records}),
        "num_frames": len(frame_records),
        "history_lengths": history_lengths,
        "absolute": summaries,
        "paired_vs_zero": paired_vs_zero,
        "paired_vs_full": paired_vs_full,
        "elapsed_inference_seconds": {str(key): value for key, value in elapsed.items()},
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output / "frames.jsonl").open("w", encoding="utf-8") as handle:
        for record in frame_records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    pooled = {
        length: summaries[str(length)]["pooled"]
        for length in history_lengths
    }
    print(json.dumps({"num_frames": len(frame_records), "pooled": pooled}, indent=2))


if __name__ == "__main__":
    main()
