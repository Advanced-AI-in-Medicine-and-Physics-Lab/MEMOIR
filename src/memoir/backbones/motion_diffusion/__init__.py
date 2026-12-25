"""Checkpoint-compatible motion-diffusion interpolation components.

Adapted from third-party Apache-2.0 source; see ``NOTICE``.
"""

from .model import MotionDiffusionInterpolator
from .synthesis import SynthesisNet

__all__ = ["MotionDiffusionInterpolator", "SynthesisNet"]
