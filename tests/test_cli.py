from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import memoir.cli as cli
from memoir.cli import (
    _prepare_evaluation_models,
    build_train_parser,
    load_evaluation_paths,
    parse_evaluate_args,
)


def test_train_cli_accepts_all_controls() -> None:
    for kind in ("raw_history", "vjepa_global", "vjepa_dense"):
        args = build_train_parser().parse_args(
            ["--config", "base.json", "--context-kind", kind]
        )
        assert args.context_kind == kind


def test_train_cli_accepts_resume_checkpoint() -> None:
    args = build_train_parser().parse_args(
        [
            "--config",
            "base.json",
            "--context-kind",
            "vjepa_dense",
            "--resume",
            "epoch-200.pt",
        ]
    )
    assert args.resume == Path("epoch-200.pt")


def test_eval_requires_delta_for_conditioned_model() -> None:
    with pytest.raises(SystemExit):
        parse_evaluate_args(
            [
                "--config",
                "base.json",
                "--context-kind",
                "vjepa_dense",
            ]
        )


def test_eval_allows_baseline_without_delta() -> None:
    args = parse_evaluate_args(
        ["--config", "base.json", "--context-kind", "none"]
    )
    assert args.delta is None
    assert args.batch_size == 8
    assert args.inference_steps is None
    assert args.resize_to_fit is False


def test_eval_rejects_delta_for_baseline(tmp_path: Path) -> None:
    delta = tmp_path / "delta.pt"
    delta.touch()
    with pytest.raises(SystemExit):
        parse_evaluate_args(
            [
                "--config",
                "base.json",
                "--context-kind",
                "none",
                "--delta",
                str(delta),
            ]
        )


def test_conditioned_evaluation_uses_independent_pretrained_baseline(
    monkeypatch,
    tmp_path: Path,
) -> None:
    original = nn.Linear(2, 2)

    class Conditioned(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Linear(2, 2)

    conditioned = Conditioned()
    monkeypatch.setattr(cli, "load_interpolator", lambda *args: original)
    monkeypatch.setattr(cli, "build_conditioned_model", lambda config: conditioned)
    monkeypatch.setattr(cli, "_load_delta", lambda *args: None)
    config = SimpleNamespace(
        interpolator=SimpleNamespace(args=tmp_path / "args", checkpoint=tmp_path / "model")
    )

    baseline, observed_conditioned = _prepare_evaluation_models(
        config,
        context_kind="vjepa_dense",
        delta=tmp_path / "delta.pt",
        device=torch.device("cpu"),
    )

    assert baseline is original
    assert observed_conditioned is conditioned
    assert baseline is not conditioned.backbone
    assert all(not parameter.requires_grad for parameter in baseline.parameters())


def test_evaluation_paths_are_relative_to_list_file(tmp_path: Path) -> None:
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    video = tmp_path / "data" / "case.mp4"
    video.parent.mkdir()
    video.touch()
    source = cohort / "videos.txt"
    source.write_text(
        "# fixed cohort\n../data/case.mp4\n" + str(video) + "\n",
        encoding="utf-8",
    )

    observed = load_evaluation_paths(source)

    assert observed == [video.resolve(), video.resolve()]
