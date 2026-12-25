from pathlib import Path

import pytest

from memoir.backbones.motion_diffusion.checkpoint import load_interpolator


ROOT = Path(__file__).resolve().parents[2]
ARGS = ROOT / "checkpoints/memoir/diffusion/args.json"
CHECKPOINT = ROOT / "checkpoints/memoir/diffusion/model.pth"


@pytest.mark.integration
def test_selected_interpolator_checkpoint_loads_strictly() -> None:
    model = load_interpolator(ARGS, CHECKPOINT)
    assert not model.training
    assert model.model.R == 4
    assert model.dims == [256, 256, 512, 512, 1024]
