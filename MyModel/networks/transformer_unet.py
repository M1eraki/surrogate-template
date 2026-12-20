#!/bin/env python
# -*- coding: utf-8 -*-

r'''Same-arch transformer with a two-resolution U-Net token backbone.'''

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
from einops import rearrange

from .geoarches_archesweather_layers import DownSample, UpSample
from .geoarches_spherical_rope import build_stage_mesh_features
from .transformer import (
    MLPLayer,
    MixedPrecisionRMSNorm,
    RandomFourierEmbedding,
    Tokenizer,
    self_attention,
)
from .transformer_conv_pixelshuffle import ConvPixelShuffleHead

__all__ = [
    "ConvBilinearHead",
    "MeshSphericalRopeLayer",
    "StageSelfAttentionLayer",
    "StageTransformerBlock",
    "TransformerUNet",
    "get_net",
]


TOKEN_GRID_W = 32
TOKEN_GRID_H = 16


def _normalize_decoder_upsampling(decoder_upsampling: str) -> str:
    value = str(decoder_upsampling).lower().replace("_", "-")
    if value in {"pixelshuffle", "pixel-shuffle", "subpixel", "sub-pixel"}:
        return "pixelshuffle"
    if value in {"bilinear", "interp", "interpolate"}:
        return "bilinear"
    raise ValueError(
        "decoder_upsampling must be 'pixelshuffle' or 'bilinear', "
        f"got {decoder_upsampling!r}."
    )


class MeshSphericalRopeLayer(nn.Module):
    r'''Apply spherical RoPE using precomputed stage mesh features.'''

    def __init__(
            self,
            head_dim: int,
            n_heads: int,
            mesh_features: torch.Tensor,
            alpha: float = 1.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}.")
        self.head_dim = int(head_dim)
        self.n_heads = int(n_heads)
        self.alpha = float(alpha)
        mesh_features = mesh_features.float()
        self.register_buffer("mesh_features", mesh_features)
        self.weights = nn.Parameter(
            torch.randn(
                self.n_heads,
                mesh_features.shape[-1],
                self.head_dim // 2,
            )
        )

    def _angles(
            self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        angles = torch.einsum(
            "tm,hmd->thd",
            self.mesh_features,
            self.weights,
        )
        angles = angles * self.alpha
        return torch.cos(angles), torch.sin(angles)

    def forward(
            self,
            tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''Rotate a ``(B, tokens, heads, head_dim)`` tensor.'''
        if tensor.shape[-1] != self.head_dim:
            raise ValueError(
                f"Expected last dim {self.head_dim}, got {tensor.shape[-1]}."
            )
        if tensor.shape[-2] != self.n_heads:
            raise ValueError(
                f"Expected head dim {self.n_heads}, got {tensor.shape[-2]}."
            )
        if tensor.shape[1] != self.mesh_features.shape[0]:
            raise ValueError(
                f"Expected token dim {self.mesh_features.shape[0]}, "
                f"got {tensor.shape[1]}."
            )

        cos, sin = self._angles()
        cos = cos.to(dtype=tensor.dtype, device=tensor.device).unsqueeze(0)
        sin = sin.to(dtype=tensor.dtype, device=tensor.device).unsqueeze(0)
        x_even = tensor[..., 0::2]
        x_odd = tensor[..., 1::2]
        r_even = x_even * cos - x_odd * sin
        r_odd = x_even * sin + x_odd * cos
        return torch.stack([r_even, r_odd], dim=-1).reshape_as(tensor)


class StageSelfAttentionLayer(nn.Module):
    r'''Self-attention with stage-specific spherical RoPE.'''

    def __init__(
            self,
            n_features: int,
            n_heads: int,
            mesh_features: torch.Tensor,
            rope_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        if n_features % n_heads != 0:
            raise ValueError(
                f"n_features={n_features} must be divisible by "
                f"n_heads={n_heads}."
            )
        self.n_features = int(n_features)
        self.n_heads = int(n_heads)
        self.n_features_head = self.n_features // self.n_heads
        self.qkv_layer = nn.Linear(
            self.n_features,
            self.n_features * 3,
            bias=False,
        )
        self.q_norm = MixedPrecisionRMSNorm(self.n_features_head)
        self.k_norm = MixedPrecisionRMSNorm(self.n_features_head)
        self.rope_layer = MeshSphericalRopeLayer(
            head_dim=self.n_features_head,
            n_heads=self.n_heads,
            mesh_features=mesh_features,
            alpha=rope_alpha,
        )
        self.out_layer = nn.Linear(
            self.n_features,
            self.n_features,
            bias=False,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, n_tokens, _ = in_tensor.shape
        qkv_proj = self.qkv_layer(in_tensor)
        qkv_proj = qkv_proj.view(
            batch_size,
            n_tokens,
            3,
            self.n_heads,
            self.n_features_head,
        )
        q_proj, k_proj, v_proj = qkv_proj.unbind(dim=2)
        q_proj = self.rope_layer(self.q_norm(q_proj))
        k_proj = self.rope_layer(self.k_norm(k_proj))
        out_tensor = self_attention(q_proj, k_proj, v_proj)
        out_tensor = out_tensor.reshape(batch_size, n_tokens, -1)
        return self.out_layer(out_tensor)


class StageTransformerBlock(nn.Module):
    r'''Use a local gate or accept the stage's precomputed gate vector.'''

    def __init__(
            self,
            n_features: int,
            n_heads: int,
            n_embedding: int,
            mesh_features: torch.Tensor,
            mult: int = 2,
            rope_alpha: float = 1.0,
            external_gate: bool = False,
    ) -> None:
        super().__init__()
        self.gate_layer = (
            None if external_gate else nn.Linear(n_embedding, n_features * 2)
        )
        self.attn_norm = MixedPrecisionRMSNorm(n_features)
        self.attn = StageSelfAttentionLayer(
            n_features=n_features,
            n_heads=n_heads,
            mesh_features=mesh_features,
            rope_alpha=rope_alpha,
        )
        self.ffn_norm = MixedPrecisionRMSNorm(n_features)
        self.ffn = MLPLayer(n_features=n_features, mult=mult)
        self.gamma_attn = nn.Parameter(torch.zeros(n_features))
        self.gamma_ffn = nn.Parameter(torch.zeros(n_features))

    def forward(
            self,
            in_tensor: torch.Tensor,
            embedding: torch.Tensor,
    ) -> torch.Tensor:
        if self.gate_layer is not None:
            embedding = self.gate_layer(embedding)
        gate_tensor = embedding.unsqueeze(1)
        gate_attn, gate_ffn = gate_tensor.chunk(2, dim=-1)
        attn_input = self.attn_norm(in_tensor) * gate_attn
        out_tensor = in_tensor + self.gamma_attn * self.attn(attn_input)
        ffn_input = self.ffn_norm(out_tensor) * gate_ffn
        return out_tensor + self.gamma_ffn * self.ffn(ffn_input)


class ConvBilinearHead(nn.Module):
    r'''Decode high-resolution tokens with bilinear upsampling.'''

    def __init__(
            self,
            n_features: int,
            n_output: int,
            n_embedding: int = 256,
            hidden_channels: Optional[int] = None,
            up_factor: int = 2,
    ) -> None:
        super().__init__()
        self.map_w = TOKEN_GRID_W
        self.map_h = TOKEN_GRID_H
        hidden = int(hidden_channels or n_features)
        self.gate_layer = nn.Linear(n_embedding, n_features, bias=True)
        self.in_norm = MixedPrecisionRMSNorm(n_features)
        self.pre = nn.Sequential(
            nn.Conv2d(n_features, hidden, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
        )
        self.upsample = nn.Upsample(
            scale_factor=up_factor,
            mode="bilinear",
            align_corners=False,
        )
        self.up = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=True)
        self.out = nn.Conv2d(hidden, n_output, kernel_size=3, padding=1, bias=True)

    def forward(
            self,
            in_tensor: torch.Tensor,
            embedding: torch.Tensor,
    ) -> torch.Tensor:
        gate_tensor = self.gate_layer(embedding).unsqueeze(1)
        in_normed = self.in_norm(in_tensor) * gate_tensor
        lowres_map = rearrange(
            in_normed,
            "b (w h) c -> b c w h",
            w=self.map_w,
            h=self.map_h,
        )
        out_tensor = self.pre(lowres_map)
        out_tensor = self.upsample(out_tensor)
        out_tensor = self.up(out_tensor)
        return self.out(out_tensor)


def _make_stage(
        depth: int,
        n_features: int,
        n_heads: int,
        n_embedding: int,
        mesh_features: torch.Tensor,
        mult: int,
        rope_alpha: float,
        external_gate: bool = False,
) -> nn.ModuleList:
    return nn.ModuleList(
        [
            StageTransformerBlock(
                n_features=n_features,
                n_heads=n_heads,
                n_embedding=n_embedding,
                mesh_features=mesh_features,
                mult=mult,
                rope_alpha=rope_alpha,
                external_gate=external_gate,
            )
            for _ in range(int(depth))
        ]
    )


class TransformerUNet(nn.Module):
    r'''Four-stage same-arch token U-Net transformer.'''

    def __init__(
            self,
            n_input: int = 3,
            n_output: int = 3,
            n_features: int = 512,
            stage_depths: Sequence[int] = (2, 6, 6, 2),
            n_heads: int = 8,
            n_embedding: int = 256,
            mult: int = 2,
            rope_max_l: int = 7,
            rope_alpha: float = 1.0,
            wave_length: float = 0.1,
            use_time: bool = True,
            head_hidden_channels: Optional[int] = None,
            decoder_upsampling: str = "pixelshuffle",
            raw_spatial_size: Sequence[int] = (32, 64),
    ) -> None:
        super().__init__()
        if len(tuple(stage_depths)) != 4:
            raise ValueError(
                f"stage_depths must contain four values, got {stage_depths}."
            )
        self.n_embedding = int(n_embedding)
        self.n_features = int(n_features)
        self.low_features = 2 * self.n_features
        self.skip_features = 2 * self.n_features
        self.stage_depths = tuple(int(v) for v in stage_depths)
        self.token_shape = (TOKEN_GRID_W, TOKEN_GRID_H)
        self.low_token_shape = (TOKEN_GRID_W // 2, TOKEN_GRID_H // 2)
        self.decoder_upsampling = _normalize_decoder_upsampling(
            decoder_upsampling,
        )

        stage1_mesh, stage2_mesh = build_stage_mesh_features(
            raw_spatial_size=tuple(int(v) for v in raw_spatial_size),
            max_l=int(rope_max_l),
            spatial_order="lon_lat",
        )

        self.tokenizer = Tokenizer(
            n_channels=n_input,
            n_features=self.n_features,
        )
        self.stage1_blocks = _make_stage(
            self.stage_depths[0],
            self.n_features,
            n_heads,
            self.n_embedding,
            stage1_mesh,
            mult,
            rope_alpha,
        )
        self.downsample = DownSample(
            in_dim=self.n_features,
            input_resolution=(1, *self.token_shape),
            output_resolution=(1, *self.low_token_shape),
        )
        self.stage2_blocks = _make_stage(
            self.stage_depths[1],
            self.low_features,
            n_heads,
            self.n_embedding,
            stage2_mesh,
            mult,
            rope_alpha,
        )
        self.stage3_blocks = _make_stage(
            self.stage_depths[2],
            self.low_features,
            n_heads,
            self.n_embedding,
            stage2_mesh,
            mult,
            rope_alpha,
        )
        self.upsample = UpSample(
            in_dim=self.low_features,
            out_dim=self.n_features,
            input_resolution=(1, *self.low_token_shape),
            output_resolution=(1, *self.token_shape),
        )
        self.stage4_blocks = _make_stage(
            self.stage_depths[3],
            self.skip_features,
            n_heads,
            self.n_embedding,
            stage1_mesh,
            mult,
            rope_alpha,
        )
        head_cls = (
            ConvPixelShuffleHead
            if self.decoder_upsampling == "pixelshuffle"
            else ConvBilinearHead
        )
        self.head = head_cls(
            n_features=self.skip_features,
            n_output=n_output,
            n_embedding=self.n_embedding,
            hidden_channels=head_hidden_channels,
        )
        if use_time:
            self.embedding = RandomFourierEmbedding(
                self.n_embedding,
                self.n_features,
                wave_length,
            )
        else:
            self.embedding = None

    def _embedding(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.embedding is not None and pseudo_time is not None:
            return self.embedding(pseudo_time)
        return torch.zeros(
            in_tensor.shape[0],
            self.n_embedding,
            device=in_tensor.device,
            dtype=in_tensor.dtype,
        )

    @staticmethod
    def _apply_blocks(
            blocks: nn.ModuleList,
            in_tensor: torch.Tensor,
            embedding: torch.Tensor,
    ) -> torch.Tensor:
        out_tensor = in_tensor
        for block in blocks:
            out_tensor = block(out_tensor, embedding)
        return out_tensor

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embedding = self._embedding(in_tensor, pseudo_time)
        out_tensor = self.tokenizer(in_tensor)
        out_tensor = self._apply_blocks(self.stage1_blocks, out_tensor, embedding)
        skip = out_tensor
        out_tensor = self.downsample(out_tensor)
        out_tensor = self._apply_blocks(self.stage2_blocks, out_tensor, embedding)
        out_tensor = self._apply_blocks(self.stage3_blocks, out_tensor, embedding)
        out_tensor = self.upsample(out_tensor)
        out_tensor = torch.cat([out_tensor, skip], dim=-1)
        out_tensor = self._apply_blocks(self.stage4_blocks, out_tensor, embedding)
        return self.head(out_tensor, embedding)


def get_net(
        n_input=7,
        n_output=7,
        n_blocks=None,
        stage_depths=(2, 6, 6, 2),
        n_features=512,
        n_heads=8,
        mult=2,
        rope_max_l=7,
        rope_alpha=0.025,
        use_time=False,
        n_embedding=256,
        wave_length=0.1,
        head_hidden_channels=None,
        decoder_upsampling="pixelshuffle",
        raw_spatial_size=(32, 64),
        device=None,
        dtype=torch.float32,
):
    if n_blocks is not None and stage_depths is None:
        stage_depths = (2, max(1, n_blocks // 2 - 2), max(1, n_blocks // 2 - 2), 2)
    transformer = TransformerUNet(
        n_input=n_input,
        n_output=n_output,
        n_features=n_features,
        stage_depths=stage_depths,
        n_heads=n_heads,
        n_embedding=n_embedding,
        mult=mult,
        rope_max_l=rope_max_l,
        rope_alpha=rope_alpha,
        wave_length=wave_length,
        use_time=use_time,
        head_hidden_channels=head_hidden_channels,
        decoder_upsampling=decoder_upsampling,
        raw_spatial_size=raw_spatial_size,
    )
    if device is None:
        device = torch.device("cpu")
    return transformer.to(device=device, dtype=dtype)
