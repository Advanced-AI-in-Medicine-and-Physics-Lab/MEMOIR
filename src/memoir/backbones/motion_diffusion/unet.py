"""Flow U-Net adapted from Apache-2.0 source; see NOTICE."""

# modified from the diffusers library.

# Copyright 2022 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from dataclasses import dataclass
from collections.abc import Mapping
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import functional as F

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.utils import BaseOutput
from diffusers.models.embeddings import GaussianFourierProjection, TimestepEmbedding, Timesteps
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.unets.unet_2d_blocks import get_down_block
from diffusers import UNet2DModel
from diffusers.models.resnet import Upsample2D, ResnetBlock2D
import math


@dataclass
class UNet2DOutput(BaseOutput):
    """
    Args:
        sample (`torch.FloatTensor` of shape `(batch_size, num_channels, height, width)`):
            Hidden states output. Output of last layer of model.
    """

    sample: torch.FloatTensor


def _group_count(channels: int, maximum: int = 32) -> int:
    for groups in range(min(channels, maximum), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class TemporalCrossAttentionTransformer2D(nn.Module):
    def __init__(
        self,
        *,
        query_channels: int,
        context_channels: int,
        attention_dim: int = 256,
        num_heads: int = 8,
        max_memory_grid: int = 16,
        ffn_multiplier: int = 2,
    ) -> None:
        super().__init__()
        if attention_dim % num_heads:
            raise ValueError("attention_dim must be divisible by num_heads")
        if ffn_multiplier < 1:
            raise ValueError("ffn_multiplier must be positive")
        self.attention_dim = attention_dim
        self.num_heads = num_heads
        self.head_dim = attention_dim // num_heads
        self.max_memory_grid = max_memory_grid
        ffn_channels = max(
            query_channels,
            attention_dim * ffn_multiplier,
        )
        self.query_norm = nn.GroupNorm(
            _group_count(query_channels),
            query_channels,
        )
        self.context_norm = nn.GroupNorm(
            _group_count(context_channels),
            context_channels,
        )
        self.query_projection = nn.Conv2d(
            query_channels,
            attention_dim,
            kernel_size=1,
            bias=False,
        )
        self.key_projection = nn.Conv2d(
            context_channels,
            attention_dim,
            kernel_size=1,
            bias=False,
        )
        self.value_projection = nn.Conv2d(
            context_channels,
            attention_dim,
            kernel_size=1,
            bias=False,
        )
        self.output_projection = nn.Conv2d(
            attention_dim,
            query_channels,
            kernel_size=1,
        )
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.ffn_norm = nn.GroupNorm(
            _group_count(query_channels),
            query_channels,
        )
        self.ffn_input = nn.Conv2d(
            query_channels,
            ffn_channels * 2,
            kernel_size=1,
        )
        self.ffn_output = nn.Conv2d(
            ffn_channels,
            query_channels,
            kernel_size=1,
        )
        nn.init.zeros_(self.ffn_output.weight)
        nn.init.zeros_(self.ffn_output.bias)

    def _query_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = tensor.shape
        return tensor.reshape(
            batch,
            self.num_heads,
            self.head_dim,
            height * width,
        ).transpose(-1, -2)

    def _memory_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, temporal_size, _, height, width = tensor.shape
        return tensor.reshape(
            batch,
            temporal_size,
            self.num_heads,
            self.head_dim,
            height,
            width,
        ).permute(0, 2, 1, 4, 5, 3).reshape(
            batch,
            self.num_heads,
            temporal_size * height * width,
            self.head_dim,
        )

    def forward(
        self,
        features: torch.Tensor,
        context: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        memory = context["memory"]
        valid_mask = context["valid_mask"]
        active_mask = context["active_mask"]
        if memory.ndim != 5 or memory.shape[0] != features.shape[0]:
            raise ValueError("multiscale memory must have shape [B,T,C,H,W]")
        if valid_mask.shape != memory.shape[:2]:
            raise ValueError("multiscale validity must have shape [B,T]")
        if active_mask.shape != (features.shape[0],):
            raise ValueError("multiscale active mask must have shape [B]")

        memory_hw = (
            min(features.shape[-2], memory.shape[-2], self.max_memory_grid),
            min(features.shape[-1], memory.shape[-1], self.max_memory_grid),
        )
        batch, temporal_size, channels, height, width = memory.shape
        memory = F.adaptive_avg_pool2d(
            memory.reshape(batch * temporal_size, channels, height, width),
            output_size=memory_hw,
        )
        memory = self.context_norm(memory)
        key = self.key_projection(memory).reshape(
            batch,
            temporal_size,
            self.attention_dim,
            *memory_hw,
        )
        value = self.value_projection(memory).reshape(
            batch,
            temporal_size,
            self.attention_dim,
            *memory_hw,
        )
        query = self._query_heads(
            self.query_projection(self.query_norm(features))
        )
        key = self._memory_heads(key)
        value = self._memory_heads(value)
        spatial_tokens = memory_hw[0] * memory_hw[1]
        attention_mask = torch.zeros(
            batch,
            1,
            1,
            temporal_size * spatial_tokens,
            device=features.device,
            dtype=features.dtype,
        )
        invalid = (~valid_mask.to(device=features.device, dtype=torch.bool))
        invalid = invalid[:, :, None].expand(
            batch,
            temporal_size,
            spatial_tokens,
        ).reshape(batch, 1, 1, temporal_size * spatial_tokens)
        attention_mask.masked_fill_(invalid, torch.finfo(features.dtype).min)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
        )
        attended = attended.transpose(-1, -2).reshape(
            batch,
            self.attention_dim,
            features.shape[-2],
            features.shape[-1],
        )
        residual = self.output_projection(attended)
        active = active_mask[:, None, None, None].to(residual.dtype)
        features = features + active * residual
        values, gates = self.ffn_input(self.ffn_norm(features)).chunk(2, dim=1)
        ffn_residual = self.ffn_output(values * F.silu(gates))
        return features + active * ffn_residual


class ConvexUpUNet2DModel(ModelMixin, ConfigMixin):
    r"""
    UNet2DModel is a 2D UNet model that takes in a noisy sample and a timestep and returns sample shaped output.

    This model inherits from [`ModelMixin`]. Check the superclass documentation for the generic methods the library
    implements for all the model (such as downloading or saving, etc.)

    Parameters:
        sample_size (`int` or `Tuple[int, int]`, *optional*, defaults to `None`):
            Height and width of input/output sample.
        in_channels (`int`, *optional*, defaults to 3): Number of channels in the input image.
        out_channels (`int`, *optional*, defaults to 3): Number of channels in the output.
        center_input_sample (`bool`, *optional*, defaults to `False`): Whether to center the input sample.
        time_embedding_type (`str`, *optional*, defaults to `"positional"`): Type of time embedding to use.
        freq_shift (`int`, *optional*, defaults to 0): Frequency shift for fourier time embedding.
        flip_sin_to_cos (`bool`, *optional*, defaults to :
            obj:`True`): Whether to flip sin to cos for fourier time embedding.
        down_block_types (`Tuple[str]`, *optional*, defaults to :
            obj:`("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D")`): Tuple of downsample block
            types.
        mid_block_type (`str`, *optional*, defaults to `"UNetMidBlock2D"`):
            The mid block type. Choose from `UNetMidBlock2D` or `UnCLIPUNetMidBlock2D`.
        up_block_types (`Tuple[str]`, *optional*, defaults to :
            obj:`("AttnUpBlock2D", "AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D")`): Tuple of upsample block types.
        block_out_channels (`Tuple[int]`, *optional*, defaults to :
            obj:`(224, 448, 672, 896)`): Tuple of block output channels.
        layers_per_block (`int`, *optional*, defaults to `2`): The number of layers per block.
        mid_block_scale_factor (`float`, *optional*, defaults to `1`): The scale factor for the mid block.
        downsample_padding (`int`, *optional*, defaults to `1`): The padding for the downsample convolution.
        act_fn (`str`, *optional*, defaults to `"silu"`): The activation function to use.
        attention_head_dim (`int`, *optional*, defaults to `8`): The attention head dimension.
        norm_num_groups (`int`, *optional*, defaults to `32`): The number of groups for the normalization.
        norm_eps (`float`, *optional*, defaults to `1e-5`): The epsilon for the normalization.
        resnet_time_scale_shift (`str`, *optional*, defaults to `"default"`): Time scale shift config
            for resnet blocks, see [`~models.resnet.ResnetBlock2D`]. Choose from `default` or `scale_shift`.
        add_attention (`bool', defaults to `False'): Whether to use the self-attention layer in the U-Net.
        class_embed_type (`str`, *optional*, defaults to None): The type of class embedding to use which is ultimately
            summed with the time embeddings. Choose from `None`, `"timestep"`, or `"identity"`.
        num_class_embeds (`int`, *optional*, defaults to None):
            Input dimension of the learnable embedding matrix to be projected to `time_embed_dim`, when performing
            class conditioning with `class_embed_type` equal to `None`.
    """

    @register_to_config
    def __init__(
        self,
        sample_size: Optional[Union[int, Tuple[int, int]]] = None,
        in_channels: int = 3,
        out_channels: int = 4,
        center_input_sample: bool = False,
        time_embedding_type: str = "positional",
        freq_shift: int = 0,
        flip_sin_to_cos: bool = True,
        down_block_types: Tuple[str] = ("DownBlock2D", "DownBlock2D", "DownBlock2D"),
        up_block_types: Tuple[str] = ("UpBlock2D", "UpBlock2D", "UpBlock2D"),
        block_out_channels: Tuple[int] = (256, 256, 512),
        layers_per_block: int = 2,
        mid_block_scale_factor: float = 1,
        downsample_padding: int = 1,
        downsample_type: str = "conv",
        upsample_type: str = "conv",
        dropout: float = 0.0,
        act_fn: str = "silu",
        attention_head_dim: Optional[int] = 8,
        norm_num_groups: int = 32,
        attn_norm_num_groups: Optional[int] = None,
        norm_eps: float = 1e-5,
        resnet_time_scale_shift: str = "default",
        add_attention: bool = True,
        class_embed_type: Optional[str] = None,
        num_class_embeds: Optional[int] = None,
        num_train_timesteps: Optional[int] = None,
        gradual_stem: bool = False,
        reduction_factor: int = 8,
        stem_stage_channels: Optional[Tuple[int]] = None,
        flow_stem_stage_channels: Optional[Tuple[int]] = None,
    ):
        super().__init__()
        self.sample_size = sample_size
        time_embed_dim = block_out_channels[0] * 4

        # Check inputs
        if len(down_block_types) != len(up_block_types):
            raise ValueError(
                f"Must provide the same number of `down_block_types` as `up_block_types`. `down_block_types`: {down_block_types}. `up_block_types`: {up_block_types}."
            )

        if len(block_out_channels) != len(down_block_types):
            raise ValueError(
                f"Must provide the same number of `block_out_channels` as `down_block_types`. `block_out_channels`: {block_out_channels}. `down_block_types`: {down_block_types}."
            )

        # input front-end. `gradual_stem=False` reproduces the original x8 patchify
        # bit-identically (same module names) for reversibility; `gradual_stem=True`
        # replaces it with a learned stride-2 encoder reaching H/reduction_factor.
        self.gradual_stem = gradual_stem
        self.R = reduction_factor if gradual_stem else 8
        if not gradual_stem:
            # downsampling images
            self.down_patch = nn.Sequential(
                nn.Conv2d(in_channels, int(block_out_channels[0] / 2), 8, 8),
                nn.SiLU(),
            )
            # downsampling flows
            self.down_latent = nn.Sequential(
                nn.Conv2d(out_channels, block_out_channels[0], 8, 8),
                nn.SiLU(),
            )
            proj_in_ch = block_out_channels[0] * 2
        else:
            assert reduction_factor in (2, 4, 8), 'reduction_factor must be one of 2, 4, 8'
            n_stem = int(math.log2(reduction_factor))
            if stem_stage_channels is None:
                stem_stage_channels = [block_out_channels[0]] * (n_stem - 1) + [block_out_channels[0] // 2]
            if flow_stem_stage_channels is None:
                flow_stem_stage_channels = [block_out_channels[0]] * n_stem
            assert len(stem_stage_channels) == n_stem and len(flow_stem_stage_channels) == n_stem, \
                f'stem stage channels must have length log2(reduction_factor)={n_stem}'
            self.frame_encoder = GradualEncoder2D(in_channels, list(stem_stage_channels), norm_num_groups, act_fn)
            self.flow_encoder = GradualEncoder2D(out_channels, list(flow_stem_stage_channels), norm_num_groups, act_fn)
            proj_in_ch = 2 * stem_stage_channels[-1] + flow_stem_stage_channels[-1]
        # projection of downsampled images & flows to one representation
        self.proj_inputs = nn.Conv2d(proj_in_ch, block_out_channels[0], kernel_size=1)
            
        # time
        if time_embedding_type == "fourier":
            self.time_proj = GaussianFourierProjection(embedding_size=block_out_channels[0], scale=16, log=False)
            timestep_input_dim = 2 * block_out_channels[0]
        elif time_embedding_type == "positional":
            self.time_proj = Timesteps(block_out_channels[0], flip_sin_to_cos, freq_shift)
            timestep_input_dim = block_out_channels[0]

        self.time_embedding = TimestepEmbedding(timestep_input_dim, time_embed_dim)

        # class embedding
        if class_embed_type is None and num_class_embeds is not None:
            self.class_embedding = nn.Embedding(num_class_embeds, time_embed_dim)
        elif class_embed_type == "timestep":
            self.class_embedding = TimestepEmbedding(timestep_input_dim, time_embed_dim)
        elif class_embed_type == "identity":
            self.class_embedding = nn.Identity(time_embed_dim, time_embed_dim)
        else:
            self.class_embedding = None

        # first residual block
        self.first_block = get_down_block(
            down_block_types[0],
            num_layers=layers_per_block,
            in_channels=block_out_channels[0],
            out_channels=block_out_channels[0],
            temb_channels=time_embed_dim,
            add_downsample=False,
            resnet_eps=norm_eps,
            resnet_act_fn=act_fn,
            resnet_groups=norm_num_groups,
            attention_head_dim=attention_head_dim,
            downsample_padding=downsample_padding,
            resnet_time_scale_shift=resnet_time_scale_shift,
        )

        # main middle model which outputs the coarsest flow map
        self.mid_model = UNet2DModel(
            sample_size=None,
            in_channels=block_out_channels[0],
            out_channels=out_channels,
            down_block_types=down_block_types[1:],
            up_block_types=up_block_types[:-1],
            block_out_channels=block_out_channels[1:],
            add_attention=add_attention,
            class_embed_type=None,
        )

        mask_w = self.R * self.R * 9 * 2
        self.out_up = UpMaskBlock2D(
            num_layers=layers_per_block + 1,
            in_channels=block_out_channels[0],
            out_channels=mask_w,
            prev_output_channel=out_channels,
            temb_channels=time_embed_dim,
            add_upsample=False,
            resnet_eps=norm_eps,
            resnet_act_fn=act_fn,
            resnet_groups=norm_num_groups,
            resnet_time_scale_shift=resnet_time_scale_shift,
        )
        self.multiscale_down_fusions = nn.ModuleList()
        self.multiscale_up_fusions = nn.ModuleList()
        self.multiscale_mid_fusion = None

    def enable_multiscale_context(
        self,
        *,
        context_channels: int,
        attention_dim: int = 256,
        num_heads: int = 8,
        max_memory_grid: int = 16,
        ffn_multiplier: int = 2,
    ) -> None:
        if self.multiscale_mid_fusion is not None:
            raise RuntimeError("multiscale context is already enabled")
        channels = tuple(self.mid_model.config.block_out_channels)
        common = {
            "context_channels": context_channels,
            "attention_dim": attention_dim,
            "num_heads": num_heads,
            "max_memory_grid": max_memory_grid,
            "ffn_multiplier": ffn_multiplier,
        }
        self.multiscale_down_fusions = nn.ModuleList(
            [
                TemporalCrossAttentionTransformer2D(
                    query_channels=query_channels,
                    **common,
                )
                for query_channels in channels[:-1]
            ]
        )
        self.multiscale_mid_fusion = TemporalCrossAttentionTransformer2D(
            query_channels=channels[-1],
            **common,
        )
        self.multiscale_up_fusions = nn.ModuleList(
            [
                TemporalCrossAttentionTransformer2D(
                    query_channels=query_channels,
                    **common,
                )
                for query_channels in tuple(reversed(channels))[
                    : max(len(channels) - 2, 0)
                ]
            ]
        )

    def _forward_mid_model_with_context(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor | float | int,
        context: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        model = self.mid_model
        if model.config.center_input_sample:
            sample = 2 * sample - 1.0

        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor(
                [timesteps],
                dtype=torch.long,
                device=sample.device,
            )
        elif timesteps.ndim == 0:
            timesteps = timesteps[None].to(sample.device)
        timesteps = timesteps * torch.ones(
            sample.shape[0],
            dtype=timesteps.dtype,
            device=timesteps.device,
        )
        time_embedding = model.time_proj(timesteps).to(dtype=model.dtype)
        embedding = model.time_embedding(time_embedding)

        skip_sample = sample
        sample = model.conv_in(sample)
        down_block_res_samples = (sample,)
        for index, downsample_block in enumerate(model.down_blocks):
            if hasattr(downsample_block, "skip_conv"):
                sample, residuals, skip_sample = downsample_block(
                    hidden_states=sample,
                    temb=embedding,
                    skip_sample=skip_sample,
                )
            else:
                sample, residuals = downsample_block(
                    hidden_states=sample,
                    temb=embedding,
                )
            down_block_res_samples += residuals
            if index < len(self.multiscale_down_fusions):
                sample = self.multiscale_down_fusions[index](sample, context)

        if model.mid_block is not None:
            sample = model.mid_block(sample, embedding)
        if self.multiscale_mid_fusion is None:
            raise RuntimeError("multiscale context modules are not initialized")
        sample = self.multiscale_mid_fusion(sample, context)

        skip_sample = None
        for index, upsample_block in enumerate(model.up_blocks):
            residuals = down_block_res_samples[-len(upsample_block.resnets) :]
            down_block_res_samples = down_block_res_samples[
                : -len(upsample_block.resnets)
            ]
            if hasattr(upsample_block, "skip_conv"):
                sample, skip_sample = upsample_block(
                    sample,
                    residuals,
                    embedding,
                    skip_sample,
                )
            else:
                sample = upsample_block(sample, residuals, embedding)
            if index < len(self.multiscale_up_fusions):
                sample = self.multiscale_up_fusions[index](sample, context)

        sample = model.conv_norm_out(sample)
        sample = model.conv_act(sample)
        sample = model.conv_out(sample)
        if skip_sample is not None:
            sample += skip_sample
        if model.config.time_embedding_type == "fourier":
            timesteps = timesteps.reshape(
                (sample.shape[0], *([1] * len(sample.shape[1:])))
            )
            sample = sample / timesteps
        return sample

    def convex_upsampling(self, flow, mask):
        # RAFT-style convex-upsampling by factor self.R
        R = self.R
        b, _, h, w = flow.shape
        mask = mask.view(b, 2, 1, 9, R, R, h, w)
        mask = torch.softmax(mask, dim=3)
        up_flow = torch.nn.functional.unfold(flow, kernel_size=3, padding=1).view(b, 2, 2, 9, 1, 1, h, w)
        up_flow = torch.sum(mask * up_flow, dim=3)
        up_flow = up_flow.permute(0, 1, 2, 5, 3, 6, 4).reshape(b, self.config.out_channels, h * R, w * R)
        up_flow = up_flow * R
        return up_flow

    def forward(
        self,
        sample: torch.FloatTensor,
        timestep: Union[torch.Tensor, float, int],
        context: Optional[
            Union[torch.FloatTensor, Mapping[str, torch.Tensor]]
        ] = None,
        class_labels: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Union[UNet2DOutput, Tuple]:
        r"""
        Args:
            sample (`torch.FloatTensor`): (batch, channel, height, width) noisy inputs tensor
            timestep (`torch.FloatTensor` or `float` or `int): (batch) timesteps
            class_labels (`torch.FloatTensor`, *optional*, defaults to `None`):
                Optional class labels for conditioning. Their embeddings will be summed with the timestep embeddings.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~models.unet_2d.UNet2DOutput`] instead of a plain tuple.

        Returns:
            [`~models.unet_2d.UNet2DOutput`] or `tuple`: [`~models.unet_2d.UNet2DOutput`] if `return_dict` is True,
            otherwise a `tuple`. When returning a tuple, the first element is the sample tensor.
        """

        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)

        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps * torch.ones(sample.shape[0], dtype=timesteps.dtype, device=timesteps.device)

        t_emb = self.time_proj(timesteps)

        # timesteps does not contain any weights and will always return f32 tensors
        # but time_embedding might actually be running in fp16. so we need to cast here.
        # there might be better ways to encapsulate this.
        t_emb = t_emb.to(dtype=self.dtype)
        emb = self.time_embedding(t_emb)

        if self.class_embedding is not None:
            if class_labels is None:
                raise ValueError("class_labels should be provided when doing class conditioning")

            if self.config.class_embed_type == "timestep":
                class_labels = self.time_proj(class_labels)

            class_emb = self.class_embedding(class_labels).to(dtype=self.dtype)
            emb = emb + class_emb

        # 2. pre-process
        latents, x0, x1 = sample.split([self.config.out_channels, self.config.in_channels, self.config.in_channels], dim=1)

        # 3. front-end downsampling to H/R
        if self.gradual_stem:
            dx0, dx1 = self.frame_encoder(torch.cat([x0, x1], dim=0)).chunk(2, dim=0)
            dl = self.flow_encoder(latents)
        else:
            dx0, dx1 = self.down_patch(torch.cat([x0, x1], dim=0)).chunk(2, dim=0)
            dl = self.down_latent(latents)
        sample = torch.cat([dx0, dx1, dl], dim=1)
        sample = self.proj_inputs(sample)
        if isinstance(context, torch.Tensor):
            if context.shape != sample.shape:
                raise ValueError(
                    f"context shape {tuple(context.shape)} must equal "
                    f"projected MEMOIR shape {tuple(sample.shape)}"
                )
            sample = sample + context
        elif context is not None and not isinstance(context, Mapping):
            raise TypeError("context must be a tensor or multiscale mapping")
        down_block_res_samples = (sample,)

        # 4. first residual block
        sample, res_samples = self.first_block(hidden_states=sample, temb=emb)
        down_block_res_samples += res_samples

        # 5. mid
        if isinstance(context, Mapping):
            mid_out = self._forward_mid_model_with_context(
                sample,
                timesteps,
                context,
            )
        else:
            mid_out = self.mid_model(sample, timesteps).sample

        # 6. x8 upsampling
        res_samples = down_block_res_samples[-len(self.out_up.resnets):]
        down_block_res_samples = down_block_res_samples[:-len(self.out_up.resnets)]
        up_mask = self.out_up(mid_out, res_samples, emb)
        sample = self.convex_upsampling(mid_out, up_mask)

        if self.config.time_embedding_type == "fourier":
            timesteps = timesteps.reshape((sample.shape[0], *([1] * len(sample.shape[1:]))))
            sample = sample / timesteps

        if not return_dict:
            return (sample,)

        return UNet2DOutput(sample=sample)


class UpMaskBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        prev_output_channel: int,  # mask weights
        out_channels: int,  # bidirectional flow: defaults to 4.
        temb_channels: int,
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_time_scale_shift: str = "default",
        resnet_act_fn: str = "swish",
        resnet_groups: int = 32,
        resnet_pre_norm: bool = True,
        output_scale_factor=1.0,
        add_upsample: bool = False,
        groups=32,
        eps=1e-6,
    ):
        super().__init__()
        resnets = []

        self.proj_in = nn.Identity()
        hidden_dim = int(math.ceil((prev_output_channel + in_channels) / resnet_groups) * resnet_groups)
        if hidden_dim != prev_output_channel + in_channels:
            self.proj_in = nn.Conv2d(prev_output_channel + in_channels, hidden_dim, 3, 1, 1)
        for i in range(num_layers):
            resnet_in_channels = hidden_dim if i == 0 else in_channels * 2
            resnets.append(
                ResnetBlock2D(
                    in_channels=resnet_in_channels,
                    out_channels=in_channels,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )

        self.resnets = nn.ModuleList(resnets)

        if add_upsample:
            self.upsamplers = nn.ModuleList([Upsample2D(in_channels, use_conv=True, out_channels=out_channels)])
        else:
            self.upsamplers = None
            self.proj_out = nn.Sequential(
                nn.GroupNorm(num_groups=groups, num_channels=in_channels, eps=eps, affine=True),
                nn.SiLU(),
                nn.Conv2d(in_channels, out_channels, 3, 1, 1),
            )

        self.gradient_checkpointing = False

    def forward(self, hidden_states, res_hidden_states_tuple, temb=None, upsample_size=None):
        for i, resnet in enumerate(self.resnets):
            # pop res hidden states
            res_hidden_states = res_hidden_states_tuple[-1]
            res_hidden_states_tuple = res_hidden_states_tuple[:-1]

            hidden_states = torch.cat([hidden_states, res_hidden_states], dim=1)
            if i == 0:
                hidden_states = self.proj_in(hidden_states)  # match number of dimensions

            if self.training and self.gradient_checkpointing:

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs)

                    return custom_forward

                hidden_states = torch.utils.checkpoint.checkpoint(create_custom_forward(resnet), hidden_states, temb)
            else:
                hidden_states = resnet(hidden_states, temb)

        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                hidden_states = upsampler(hidden_states, upsample_size)
        else:
            hidden_states = self.proj_out(hidden_states)

        return hidden_states


class GradualEncoder2D(nn.Module):
    """Detail-preserving front-end: a full-res lift, then `len(stage_channels)` stride-2
    stages, each extracting features with a resblock BEFORE halving. Replaces the naive
    single stride-8 patchify so fine structure survives the downsampling. Timestep-free."""

    def __init__(self, in_channels, stage_channels, norm_num_groups=32, act_fn="silu", layers_per_stage=1):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_channels, stage_channels[0], kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
        )
        stages = []
        prev = stage_channels[0]
        for c in stage_channels:
            blocks = nn.ModuleList([
                ResnetBlock2D(
                    in_channels=(prev if i == 0 else c),
                    out_channels=c,
                    temb_channels=None,
                    groups=norm_num_groups,
                    non_linearity=act_fn,
                )
                for i in range(layers_per_stage)
            ])
            downsample = nn.Sequential(
                nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
            )
            stages.append(nn.ModuleList([blocks, downsample]))
            prev = c
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        x = self.in_proj(x)
        for blocks, downsample in self.stages:
            for block in blocks:
                x = block(x, None)
            x = downsample(x)
        return x
