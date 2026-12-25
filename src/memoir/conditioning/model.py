from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .injector import ContextInjector
from .types import VideoTokenBatch


class MEMOIR(nn.Module):
    def __init__(
        self,
        *,
        backbone: nn.Module,
        history_encoder: nn.Module | None,
        adapter: nn.Module,
        injector: ContextInjector,
        base_checkpoint_sha256: str,
        train_backbone: bool = False,
    ) -> None:
        super().__init__()
        if not base_checkpoint_sha256:
            raise ValueError("base_checkpoint_sha256 is required")
        self.backbone = backbone
        self.history_encoder = history_encoder
        self.adapter = adapter
        self.injector = injector
        self.base_checkpoint_sha256 = base_checkpoint_sha256
        self.train_backbone = train_backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        if train_backbone:
            diffusion_model = getattr(self.backbone, "model", None)
            if not isinstance(diffusion_model, nn.Module):
                raise ValueError("trainable backbone must expose its diffusion model")
            for parameter in diffusion_model.parameters():
                parameter.requires_grad = True
        self.backbone.eval()

    def train(self, mode: bool = True) -> "MEMOIR":
        super().train(mode)
        return self

    @staticmethod
    def compute_active_mask(history_valid: torch.Tensor) -> torch.Tensor:
        if history_valid.ndim != 2:
            raise ValueError("history_valid must have shape [B,T]")
        return history_valid.to(dtype=torch.bool).sum(dim=1) >= 2

    def forward(
        self,
        *,
        history: torch.Tensor,
        history_valid: torch.Tensor,
        history_offsets: torch.Tensor,
        endpoints: torch.Tensor,
        target: torch.Tensor | None = None,
        **backbone_kwargs: Any,
    ):
        active_mask = self.compute_active_mask(history_valid)
        if not active_mask.any():
            return self.backbone(
                endpoints,
                target=target,
                context=None,
                **backbone_kwargs,
            )

        if self.history_encoder is None:
            condition = self.adapter(
                history,
                history_valid,
                history_offsets,
            )
        else:
            token_batch = self.history_encoder(history, history_valid)
            if not isinstance(token_batch, VideoTokenBatch):
                raise TypeError("history_encoder must return VideoTokenBatch")
            condition = self.adapter(token_batch, history_offsets)
        context_target_hw = tuple(endpoints.shape[-2:])
        if backbone_kwargs.get("resize_to_fit", False) or backbone_kwargs.get(
            "pad_to_fit_unet", False
        ):
            context_target_hw = self.backbone.inference_resolution(
                context_target_hw,
                resize_to_fit=backbone_kwargs.get("resize_to_fit", False),
                pad_to_fit_unet=backbone_kwargs.get("pad_to_fit_unet", False),
            )
        context = self.injector(
            condition,
            target_hw=context_target_hw,
            active_mask=active_mask,
        )
        return self.backbone(
            endpoints,
            target=target,
            context=context,
            **backbone_kwargs,
        )

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        state = {}
        for prefix, module in (
            ("adapter", self.adapter),
            ("injector", self.injector),
        ):
            state.update(
                {
                    f"{prefix}.{key}": value.detach().cpu().clone()
                    for key, value in module.state_dict().items()
                }
            )
        if self.train_backbone:
            state.update(
                {
                    f"backbone_model.{key}": value.detach().cpu().clone()
                    for key, value in self.backbone.model.state_dict().items()
                }
            )
        return state

    def delta_state_dict(self) -> dict[str, Any]:
        return {
            "format_version": 2 if self.train_backbone else 1,
            "base_checkpoint_sha256": self.base_checkpoint_sha256,
            "state_dict": self.trainable_state_dict(),
        }

    def load_delta_state_dict(self, delta: Mapping[str, Any]) -> None:
        observed_hash = delta.get("base_checkpoint_sha256")
        if observed_hash != self.base_checkpoint_sha256:
            raise RuntimeError(
                "Base checkpoint hash mismatch: "
                f"expected {self.base_checkpoint_sha256}, got {observed_hash}"
            )
        state = delta.get("state_dict")
        if not isinstance(state, Mapping):
            raise RuntimeError("Delta does not contain a state dictionary")
        expected_keys = set(self.trainable_state_dict())
        observed_keys = set(state)
        if observed_keys != expected_keys:
            missing = sorted(expected_keys - observed_keys)
            unexpected = sorted(observed_keys - expected_keys)
            raise RuntimeError(
                f"Delta state mismatch; missing={missing}, unexpected={unexpected}"
            )
        adapter_state = {
            key.removeprefix("adapter."): value
            for key, value in state.items()
            if key.startswith("adapter.")
        }
        injector_state = {
            key.removeprefix("injector."): value
            for key, value in state.items()
            if key.startswith("injector.")
        }
        self.adapter.load_state_dict(adapter_state, strict=True)
        self.injector.load_state_dict(injector_state, strict=True)
        if self.train_backbone:
            backbone_state = {
                key.removeprefix("backbone_model."): value
                for key, value in state.items()
                if key.startswith("backbone_model.")
            }
            self.backbone.model.load_state_dict(backbone_state, strict=True)
