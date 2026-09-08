#!/bin/env python
# -*- coding: utf-8 -*-

r'''ConvPixelShuffle decoder with periodic longitude boundaries.'''

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .transformer import (
    MixedPrecisionRMSNorm,
    Transformer as BaseTransformer,
)
from .transformer_conv_pixelshuffle import ICNR_init


__all__ = [
    "LongitudeCircularConv2d",
    "ConvPixelShuffleHead",
    "Transformer",
    "get_net",
]


TOKEN_GRID_W = 32
TOKEN_GRID_H = 16


class LongitudeCircularConv2d(nn.Conv2d):
    r'''Conv2d for fields laid out as [B, C, longitude, latitude].'''

    def __init__(self, *args, **kwargs) -> None:
        requested_padding = kwargs.pop("padding", 1)
        if requested_padding not in (1, (1, 1)):
            raise ValueError(
                "LongitudeCircularConv2d requires one-cell padding for "
                f"a 3x3 kernel, got padding={requested_padding}."
            )
        kwargs["padding"] = (0, 1)
        kwargs["padding_mode"] = "zeros"
        super().__init__(*args, **kwargs)

    def forward(self, in_tensor: torch.Tensor) -> torch.Tensor:
        if in_tensor.ndim != 4:
            raise ValueError(
                "LongitudeCircularConv2d expects "
                "[B, C, longitude, latitude], "
                f"got shape {tuple(in_tensor.shape)}."
            )
        in_tensor = F.pad(
            in_tensor,
            (0, 0, 1, 1),
            mode="circular",
        )
        return super().forward(in_tensor)


class ConvPixelShuffleHead(nn.Module):
    r'''Decode tokens with circular longitude and zero latitude padding.'''

    def __init__(
            self,
            n_features: int,
            n_output: int,
            n_embedding: int = 256,
            hidden_channels: Optional[int] = None,
            up_factor: int = 2,
            token_grid_shape: Sequence[int] = (
                TOKEN_GRID_W,
                TOKEN_GRID_H,
            ),
    ) -> None:
        super().__init__()
        token_grid_shape = tuple(int(value) for value in token_grid_shape)
        if len(token_grid_shape) != 2 or any(
                size <= 0 for size in token_grid_shape
        ):
            raise ValueError(
                "token_grid_shape must contain two positive values, "
                f"got {token_grid_shape}."
            )
        self.n_features = n_features
        self.n_output = n_output
        self.map_w, self.map_h = token_grid_shape

        hidden = int(hidden_channels or n_features)
        self.gate_layer = nn.Linear(n_embedding, n_features, bias=True)
        self.in_norm = MixedPrecisionRMSNorm(n_features)
        self.pre = nn.Sequential(
            LongitudeCircularConv2d(
                n_features,
                hidden,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GELU(),
        )
        self.up = LongitudeCircularConv2d(
            hidden,
            hidden * (up_factor ** 2),
            kernel_size=3,
            padding=1,
            bias=True,
        )
        ICNR_init(
            self.up.weight,
            initializer=nn.init.kaiming_normal_,
            upscale_factor=up_factor,
        )
        nn.init.zeros_(self.up.bias)
        self.pixelshuffle = nn.PixelShuffle(up_factor)
        self.out = LongitudeCircularConv2d(
            hidden,
            n_output,
            kernel_size=3,
            padding=1,
            bias=True,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if embedding is None:
            embedding = torch.zeros(
                in_tensor.shape[0],
                self.gate_layer.in_features,
                device=in_tensor.device,
                dtype=in_tensor.dtype,
            )
        else:
            embedding = embedding.to(
                device=in_tensor.device,
                dtype=in_tensor.dtype,
            )

        gate_tensor = self.gate_layer(embedding).unsqueeze(1)
        in_normed = self.in_norm(in_tensor) * gate_tensor
        expected_tokens = self.map_w * self.map_h
        if in_normed.shape[1] != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} tokens for grid "
                f"{(self.map_w, self.map_h)}, got {in_normed.shape[1]}."
            )
        lowres_map = rearrange(
            in_normed,
            "b (w h) c -> b c w h",
            w=self.map_w,
            h=self.map_h,
        )
        out_tensor = self.pre(lowres_map)
        out_tensor = self.up(out_tensor)
        out_tensor = self.pixelshuffle(out_tensor)
        return self.out(out_tensor)


class Transformer(BaseTransformer):
    def __init__(
            self,
            n_input: int = 3,
            n_output: int = 3,
            n_features: int = 512,
            n_blocks: int = 4,
            n_heads: int = 8,
            n_embedding: int = 256,
            mult: int = 2,
            rope_max_l: int = 7,
            rope_alpha: float = 1.0,
            wave_length: float = 0.1,
            use_time: bool = True,
            head_hidden_channels: Optional[int] = None,
    ) -> None:
        super().__init__(
            n_input=n_input,
            n_output=n_output,
            n_features=n_features,
            n_blocks=n_blocks,
            n_heads=n_heads,
            n_embedding=n_embedding,
            mult=mult,
            rope_max_l=rope_max_l,
            rope_alpha=rope_alpha,
            wave_length=wave_length,
            use_time=use_time,
        )
        self.head = ConvPixelShuffleHead(
            n_features=n_features,
            n_output=n_output,
            n_embedding=n_embedding,
            hidden_channels=head_hidden_channels,
        )


def get_net(
        n_input=7,
        n_output=7,
        n_blocks=8,
        n_features=512,
        n_heads=8,
        mult=2,
        rope_max_l=7,
        rope_alpha=0.025,
        use_time=False,
        n_embedding=256,
        wave_length=0.1,
        head_hidden_channels=None,
        device=None,
        dtype=torch.float32,
):
    transformer = Transformer(
        n_input=n_input,
        n_output=n_output,
        n_blocks=n_blocks,
        n_features=n_features,
        n_heads=n_heads,
        mult=mult,
        rope_max_l=rope_max_l,
        rope_alpha=rope_alpha,
        use_time=use_time,
        n_embedding=n_embedding,
        wave_length=wave_length,
        head_hidden_channels=head_hidden_channels,
    )
    if device is None:
        device = torch.device("cpu")
    return transformer.to(device=device, dtype=dtype)
