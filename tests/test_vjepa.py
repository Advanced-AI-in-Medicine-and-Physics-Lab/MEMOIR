from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from memoir.conditioning.vjepa import (
    VJEPAHistoryEncoder,
    _sdpa_key_padding_mask,
)


class FakeProcessor:
    def __init__(self, output_size: int = 384) -> None:
        self.output_size = output_size

    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        frames = F.interpolate(
            frames,
            size=(self.output_size, self.output_size),
            mode="bilinear",
            align_corners=False,
        )
        return frames.permute(1, 0, 2, 3)


class FakeVJEPA(nn.Module):
    def __init__(self, hidden_size: int = 32, output_kind: str = "tensor") -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.output_kind = output_kind
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, video: torch.Tensor):
        self.last_video = video.detach().clone()
        batch, _, frames, height, width = video.shape
        token_count = (frames // 2) * (height // 16) * (width // 16)
        tokens = self.scale * torch.ones(
            batch,
            token_count,
            self.hidden_size,
            device=video.device,
        )
        if self.output_kind == "list":
            return [tokens]
        if self.output_kind == "wrapper":
            return SimpleNamespace(last_hidden_state=tokens)
        return tokens


def build_fake_encoder(output_kind: str = "tensor") -> VJEPAHistoryEncoder:
    return VJEPAHistoryEncoder(
        model=FakeVJEPA(hidden_size=32, output_kind=output_kind),
        processor=FakeProcessor(output_size=384),
        input_size=384,
        patch_size=16,
        tubelet_size=2,
    )


def test_vjepa_wrapper_shapes_dense_tokens() -> None:
    encoder = build_fake_encoder()
    batch = encoder(
        torch.rand(2, 8, 1, 64, 64),
        torch.ones(2, 8, dtype=torch.bool),
    )
    assert batch.tokens.shape == (2, 4, 24, 24, 32)
    assert batch.valid_mask.shape == (2, 4)


def test_vjepa_builds_tubelet_validity_from_frame_mask() -> None:
    encoder = build_fake_encoder()
    validity = torch.tensor(
        [[False, False, False, True, False, False, True, True]]
    )
    batch = encoder(torch.rand(1, 8, 1, 64, 64), validity)
    assert batch.valid_mask.tolist() == [[False, False, False, True]]


def test_vjepa_zeroes_padded_frames_before_encoding() -> None:
    encoder = build_fake_encoder()
    history = torch.full((1, 8, 1, 64, 64), 0.5)
    valid = torch.tensor([[False, False, True, True, True, True, True, True]])

    encoder(history, valid)

    black = -torch.tensor((0.485, 0.456, 0.406)) / torch.tensor(
        (0.229, 0.224, 0.225)
    )
    torch.testing.assert_close(
        encoder.model.last_video[0, :, 0, 0, 0],
        black,
    )


def test_sdpa_padding_mask_blocks_invalid_keys_and_values() -> None:
    query = torch.ones(1, 1, 2, 1)
    key = torch.ones(1, 1, 2, 1)
    value = torch.tensor([[[[1.0], [100.0]]]])
    token_valid = torch.tensor([[True, False]])

    with _sdpa_key_padding_mask(token_valid):
        output = F.scaled_dot_product_attention(query, key, value)

    torch.testing.assert_close(output, torch.ones_like(output))


def test_one_frame_history_uses_zero_sentinel_tubelet() -> None:
    encoder = build_fake_encoder()
    validity = torch.tensor(
        [[False, False, False, False, False, False, False, True]]
    )

    batch = encoder(torch.rand(1, 8, 1, 64, 64), validity)

    assert batch.valid_mask.tolist() == [[False, False, False, True]]


def test_vjepa_receives_batched_imagenet_normalized_inputs() -> None:
    encoder = build_fake_encoder()
    encoder(
        torch.full((2, 8, 1, 64, 64), 0.5),
        torch.ones(2, 8, dtype=torch.bool),
    )
    expected = (
        torch.full((3,), 0.5)
        - torch.tensor((0.485, 0.456, 0.406))
    ) / torch.tensor((0.229, 0.224, 0.225))
    torch.testing.assert_close(
        encoder.model.last_video[0, :, 0, 0, 0],
        expected,
    )


def test_vjepa_is_frozen_and_in_eval_mode() -> None:
    encoder = build_fake_encoder()
    encoder.train()
    assert not encoder.model.training
    assert all(not parameter.requires_grad for parameter in encoder.model.parameters())
    assert not encoder(torch.rand(1, 8, 1, 64, 64), torch.ones(1, 8)).tokens.requires_grad


def test_vjepa_normalizes_list_and_wrapper_outputs() -> None:
    history = torch.rand(1, 8, 1, 64, 64)
    valid = torch.ones(1, 8, dtype=torch.bool)
    assert build_fake_encoder("list")(history, valid).tokens.shape[-1] == 32
    assert build_fake_encoder("wrapper")(history, valid).tokens.shape[-1] == 32


def test_from_hub_bypasses_broken_upstream_checkpoint_url(
    monkeypatch,
) -> None:
    model = FakeVJEPA()

    def fake_hub_load(repo: str, name: str, **kwargs):
        if name == "vjepa2_preprocessor":
            assert kwargs["crop_size"] == 384
            return FakeProcessor()
        assert kwargs["pretrained"] is False
        return model, nn.Identity()

    def fake_checkpoint_load(url: str, **kwargs):
        assert url.startswith("https://dl.fbaipublicfiles.com/vjepa2/")
        return {
            "ema_encoder": {
                f"module.backbone.{key}": value
                for key, value in model.state_dict().items()
            }
        }

    monkeypatch.setattr(torch.hub, "load", fake_hub_load)
    monkeypatch.setattr(
        torch.hub,
        "load_state_dict_from_url",
        fake_checkpoint_load,
    )
    encoder = VJEPAHistoryEncoder.from_hub()
    assert encoder.model is model
    assert not encoder.model.training


def test_from_hub_selects_large_checkpoint(monkeypatch) -> None:
    model = FakeVJEPA()

    def fake_hub_load(_repo: str, name: str, **kwargs):
        if name == "vjepa2_preprocessor":
            return FakeProcessor()
        assert name == "vjepa2_1_vit_large_384"
        assert kwargs["pretrained"] is False
        return model, nn.Identity()

    def fake_checkpoint_load(url: str, **_kwargs):
        assert url.endswith("/vjepa2_1_vitl_dist_vitG_384.pt")
        return {
            "ema_encoder": {
                f"module.backbone.{key}": value
                for key, value in model.state_dict().items()
            }
        }

    monkeypatch.setattr(torch.hub, "load", fake_hub_load)
    monkeypatch.setattr(
        torch.hub,
        "load_state_dict_from_url",
        fake_checkpoint_load,
    )

    encoder = VJEPAHistoryEncoder.from_hub(
        hub_model="vjepa2_1_vit_large_384"
    )

    assert encoder.model is model


def test_vjepa_normalizes_official_processor_list_output() -> None:
    class ListProcessor(FakeProcessor):
        def __call__(self, frames: torch.Tensor):
            return [super().__call__(frames)]

    encoder = VJEPAHistoryEncoder(
        model=FakeVJEPA(),
        processor=ListProcessor(),
        input_size=384,
        patch_size=16,
        tubelet_size=2,
    )
    output = encoder(
        torch.rand(1, 8, 1, 64, 64),
        torch.ones(1, 8, dtype=torch.bool),
    )
    assert output.tokens.shape == (1, 4, 24, 24, 32)
