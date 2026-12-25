from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .types import VideoTokenBatch


DEFAULT_HUB_REPO = (
    "facebookresearch/vjepa2:"
    "45d025f636dfc58fc2426905fc4a1ab755b1c3e5"
)
DEFAULT_CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/vjepa2/"
    "vjepa2_1_vitb_dist_vitG_384.pt"
)
CHECKPOINT_URLS = {
    "vjepa2_1_vit_base_384": DEFAULT_CHECKPOINT_URL,
    "vjepa2_1_vit_large_384": (
        "https://dl.fbaipublicfiles.com/vjepa2/"
        "vjepa2_1_vitl_dist_vitG_384.pt"
    ),
}


@contextmanager
def _sdpa_key_padding_mask(token_valid: torch.Tensor):
    if token_valid.ndim != 2 or token_valid.dtype != torch.bool:
        raise ValueError("token_valid must be a boolean [B,N] tensor")
    original_sdpa = F.scaled_dot_product_attention

    def masked_sdpa(query, key, value, *args, **kwargs):
        if key.shape[-2] != token_valid.shape[1]:
            raise ValueError("V-JEPA attention token count does not match mask")
        key_mask = token_valid[:, None, None, :].to(device=query.device)
        attention_mask = kwargs.get("attn_mask")
        if attention_mask is None:
            kwargs["attn_mask"] = key_mask
        elif attention_mask.dtype == torch.bool:
            kwargs["attn_mask"] = attention_mask & key_mask
        else:
            padding_bias = torch.zeros_like(key_mask, dtype=query.dtype)
            padding_bias = padding_bias.masked_fill(~key_mask, float("-inf"))
            kwargs["attn_mask"] = attention_mask + padding_bias
        return original_sdpa(query, key, value, *args, **kwargs)

    F.scaled_dot_product_attention = masked_sdpa
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original_sdpa


def _extract_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, Mapping):
        for key in ("last_hidden_state", "tokens", "x"):
            if key in output:
                return _extract_tensor(output[key])
    for attribute in ("last_hidden_state", "tokens", "x"):
        if hasattr(output, attribute):
            return _extract_tensor(getattr(output, attribute))
    if isinstance(output, Sequence) and not isinstance(output, (str, bytes)):
        for item in output:
            try:
                return _extract_tensor(item)
            except TypeError:
                continue
    raise TypeError(f"Could not extract token tensor from {type(output).__name__}")


class VJEPAHistoryEncoder(nn.Module):
    def __init__(
        self,
        *,
        model: nn.Module,
        processor: Any,
        input_size: int = 384,
        patch_size: int = 16,
        tubelet_size: int = 2,
    ) -> None:
        super().__init__()
        if input_size % patch_size:
            raise ValueError("input_size must be divisible by patch_size")
        self.model = model
        self.processor = processor
        self.input_size = input_size
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.register_buffer(
            "normalization_mean",
            torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "normalization_std",
            torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1),
            persistent=False,
        )
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.model.eval()

    @classmethod
    def from_hub(
        cls,
        *,
        hub_repo: str = DEFAULT_HUB_REPO,
        hub_model: str = "vjepa2_1_vit_base_384",
        checkpoint_url: str | None = None,
        input_size: int = 384,
        patch_size: int = 16,
        tubelet_size: int = 2,
    ) -> "VJEPAHistoryEncoder":
        if checkpoint_url is None:
            try:
                checkpoint_url = CHECKPOINT_URLS[hub_model]
            except KeyError as error:
                raise ValueError(
                    f"No official checkpoint URL configured for {hub_model!r}"
                ) from error
        processor = torch.hub.load(
            hub_repo,
            "vjepa2_preprocessor",
            crop_size=input_size,
            skip_validation=True,
        )
        # The upstream release currently carries a localhost-only test URL.
        # Construct from its pinned source, then load the official CDN weights.
        loaded = torch.hub.load(
            hub_repo,
            hub_model,
            pretrained=False,
            skip_validation=True,
        )
        if isinstance(loaded, Sequence):
            if not loaded or not isinstance(loaded[0], nn.Module):
                raise TypeError("V-JEPA Hub result does not contain an encoder")
            model = loaded[0]
        elif isinstance(loaded, nn.Module):
            model = loaded
        else:
            raise TypeError(
                f"Unsupported V-JEPA Hub result: {type(loaded).__name__}"
            )
        checkpoint = torch.hub.load_state_dict_from_url(
            checkpoint_url,
            map_location="cpu",
        )
        if "ema_encoder" not in checkpoint:
            raise RuntimeError("V-JEPA checkpoint does not contain ema_encoder")
        state = {
            key.replace("module.", "").replace("backbone.", ""): value
            for key, value in checkpoint["ema_encoder"].items()
        }
        model.load_state_dict(state, strict=True)
        return cls(
            model=model,
            processor=processor,
            input_size=input_size,
            patch_size=patch_size,
            tubelet_size=tubelet_size,
        )

    def train(self, mode: bool = True) -> "VJEPAHistoryEncoder":
        super().train(mode)
        self.model.eval()
        return self

    def _preprocess_batch(self, history: torch.Tensor) -> torch.Tensor:
        batch, frames, _, height, width = history.shape
        images = history.expand(-1, -1, 3, -1, -1).reshape(
            batch * frames,
            3,
            height,
            width,
        )
        short_side = int(self.input_size * 256 / 224)
        images = F.interpolate(
            images,
            size=(short_side, short_side),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        crop_start = (short_side - self.input_size) // 2
        images = images[
            ...,
            crop_start : crop_start + self.input_size,
            crop_start : crop_start + self.input_size,
        ]
        images = (images - self.normalization_mean) / self.normalization_std
        return images.reshape(
            batch,
            frames,
            3,
            self.input_size,
            self.input_size,
        ).permute(0, 2, 1, 3, 4).contiguous()

    def forward(
        self,
        history: torch.Tensor,
        history_valid: torch.Tensor,
    ) -> VideoTokenBatch:
        if history.ndim != 5 or history.shape[2] != 1:
            raise ValueError("history must have shape [B,T,1,H,W]")
        batch, frames = history.shape[:2]
        if history_valid.shape != (batch, frames):
            raise ValueError("history_valid must have shape [B,T]")
        if frames % self.tubelet_size:
            raise ValueError("history length must be divisible by tubelet_size")

        history_valid = history_valid.to(device=history.device, dtype=torch.bool)
        history = history.masked_fill(
            ~history_valid[:, :, None, None, None],
            0.0,
        )
        clips = self._preprocess_batch(history)
        temporal_size = frames // self.tubelet_size
        spatial_axis = self.input_size // self.patch_size
        tubelet_valid = history_valid.reshape(
            batch,
            temporal_size,
            self.tubelet_size,
        ).all(dim=-1)
        context_valid = tubelet_valid.clone()
        context_valid[~context_valid.any(dim=1), -1] = True
        token_valid = context_valid[:, :, None].expand(
            -1,
            -1,
            spatial_axis * spatial_axis,
        ).reshape(batch, -1)
        self.model.eval()
        with torch.no_grad():
            with _sdpa_key_padding_mask(token_valid):
                output = self.model(clips)
            tokens = _extract_tensor(output).detach()
        if tokens.ndim != 3 or tokens.shape[0] != batch:
            raise ValueError("V-JEPA encoder tokens must have shape [B,N,D]")

        expected_tokens = temporal_size * spatial_axis * spatial_axis
        if tokens.shape[1] != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} V-JEPA tokens, got {tokens.shape[1]}"
            )
        tokens = tokens.reshape(
            batch,
            temporal_size,
            spatial_axis,
            spatial_axis,
            tokens.shape[-1],
        )
        return VideoTokenBatch(
            tokens=tokens,
            temporal_size=temporal_size,
            spatial_size=(spatial_axis, spatial_axis),
            valid_mask=context_valid,
        )
