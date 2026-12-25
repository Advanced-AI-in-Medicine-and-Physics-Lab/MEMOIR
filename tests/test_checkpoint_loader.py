import hashlib
from pathlib import Path

import pytest
import torch
from torch import nn

from memoir.backbones.motion_diffusion.checkpoint import load_state_strict
from memoir.manifests import sha256_file


def test_loader_rejects_unexpected_keys(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    state = dict(model.state_dict())
    state["wrong.weight"] = torch.ones(1)
    path = tmp_path / "bad.pth"
    torch.save({"model": state}, path)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_state_strict(model, path, key="model")


def test_loader_rejects_missing_keys(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    path = tmp_path / "bad.pth"
    torch.save({"model": {"weight": model.weight.detach().clone()}}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_state_strict(model, path, key="model")


def test_sha256_file_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"memoir")
    assert sha256_file(path) == hashlib.sha256(b"memoir").hexdigest()

