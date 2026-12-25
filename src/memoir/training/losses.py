from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


class VesselFeatureLoss(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        *,
        feature_layers: Sequence[int] | None = None,
        feature_weights: Sequence[float] | None = None,
        epsilon: float = 1e-3,
    ) -> None:
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.feature_layers = (
            tuple(feature_layers) if feature_layers is not None else None
        )
        self.feature_weights = (
            tuple(float(weight) for weight in feature_weights)
            if feature_weights is not None
            else None
        )
        self.epsilon = epsilon

    @staticmethod
    def _prepare(image: torch.Tensor) -> torch.Tensor:
        if image.shape[1] != 1:
            image = image.mean(dim=1, keepdim=True)
        return image.clamp(0.0, 1.0)

    def _select(self, features: Sequence[torch.Tensor]):
        selected = (
            list(features)
            if self.feature_layers is None
            else [features[index] for index in self.feature_layers]
        )
        weights = (
            [1.0] * len(selected)
            if self.feature_weights is None
            else list(self.feature_weights)
        )
        if len(weights) != len(selected):
            raise ValueError("vessel feature weights must match selected layers")
        return selected, weights

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prediction = self._prepare(prediction)
        target = self._prepare(target)
        _, prediction_features = self.backbone(prediction, return_features=True)
        with torch.no_grad():
            _, target_features = self.backbone(target, return_features=True)
        prediction_features, weights = self._select(prediction_features)
        target_features, _ = self._select(target_features)
        loss = prediction.new_zeros(())
        total_weight = 0.0
        for prediction_level, target_level, weight in zip(
            prediction_features,
            target_features,
            weights,
        ):
            level_loss = torch.sqrt(
                (prediction_level - target_level).square() + self.epsilon**2
            ).mean()
            loss = loss + weight * level_loss
            total_weight += weight
        return loss / max(total_weight, 1e-8)


@dataclass(frozen=True)
class LossBreakdown:
    total: torch.Tensor
    flow_l1: torch.Tensor
    charbonnier: torch.Tensor
    lpips: torch.Tensor
    vessel_perception: torch.Tensor
    weighted_flow: torch.Tensor
    weighted_charbonnier: torch.Tensor
    weighted_lpips: torch.Tensor
    weighted_vessel: torch.Tensor

    def detached_tensors(self) -> dict[str, torch.Tensor]:
        return {
            name: value.detach().to(dtype=torch.float64)
            for name, value in self.__dict__.items()
        }


class AdapterLoss(nn.Module):
    def __init__(
        self,
        lambda_flow: float,
        lambda_charbonnier: float,
        lambda_lpips: float,
        *,
        lambda_vessel: float = 0.0,
        charbonnier_epsilon: float = 1e-3,
        lpips_model: nn.Module | None = None,
        vessel_model: nn.Module | None = None,
        vessel_feature_layers: Sequence[int] | None = None,
        vessel_feature_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.lambda_flow = lambda_flow
        self.lambda_charbonnier = lambda_charbonnier
        self.lambda_lpips = lambda_lpips
        self.lambda_vessel = lambda_vessel
        self.charbonnier_epsilon = charbonnier_epsilon
        if lambda_lpips > 0:
            if lpips_model is None:
                import lpips

                lpips_model = lpips.LPIPS(net="alex")
            lpips_model.eval().requires_grad_(False)
        self.lpips_model = lpips_model
        if lambda_vessel > 0:
            if vessel_model is None:
                raise ValueError("lambda_vessel > 0 requires a vessel model")
            self.vessel_loss = VesselFeatureLoss(
                vessel_model,
                feature_layers=vessel_feature_layers,
                feature_weights=vessel_feature_weights,
                epsilon=charbonnier_epsilon,
            )
        else:
            self.vessel_loss = None

    @property
    def requires_image_prediction(self) -> bool:
        return (
            self.lambda_charbonnier > 0
            or self.lambda_lpips > 0
            or self.lambda_vessel > 0
        )

    def train(self, mode: bool = True) -> "AdapterLoss":
        super().train(mode)
        if self.lpips_model is not None:
            self.lpips_model.eval()
        if self.vessel_loss is not None:
            self.vessel_loss.eval()
        return self

    def forward(
        self,
        model_output: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> LossBreakdown:
        predicted_flows = model_output["pred_flows"]
        teacher_flow = batch["teacher_flow"]
        flow_l1 = F.l1_loss(predicted_flows, teacher_flow)
        zero = predicted_flows.new_zeros(())
        if self.lambda_charbonnier > 0:
            predicted_frame = model_output["pred_frame"]
            target = batch["target"]
            charbonnier = torch.sqrt(
                (predicted_frame - target).square() + self.charbonnier_epsilon**2
            ).mean()
        else:
            charbonnier = zero
        if self.lambda_lpips > 0:
            assert self.lpips_model is not None
            predicted_frame = model_output["pred_frame"]
            target = batch["target"]
            self.lpips_model.to(predicted_frame.device)
            lpips_value = self.lpips_model(
                predicted_frame.repeat(1, 3, 1, 1),
                target.repeat(1, 3, 1, 1),
                normalize=True,
            ).mean()
        else:
            lpips_value = zero
        if self.lambda_vessel > 0:
            assert self.vessel_loss is not None
            predicted_frame = model_output["pred_frame"]
            self.vessel_loss.to(predicted_frame.device)
            vessel_value = self.vessel_loss(predicted_frame, batch["target"])
        else:
            vessel_value = zero

        weighted_flow = self.lambda_flow * flow_l1
        weighted_charbonnier = self.lambda_charbonnier * charbonnier
        weighted_lpips = self.lambda_lpips * lpips_value
        weighted_vessel = self.lambda_vessel * vessel_value
        total = (
            weighted_flow
            + weighted_charbonnier
            + weighted_lpips
            + weighted_vessel
        )
        return LossBreakdown(
            total=total,
            flow_l1=flow_l1,
            charbonnier=charbonnier,
            lpips=lpips_value,
            vessel_perception=vessel_value,
            weighted_flow=weighted_flow,
            weighted_charbonnier=weighted_charbonnier,
            weighted_lpips=weighted_lpips,
            weighted_vessel=weighted_vessel,
        )
