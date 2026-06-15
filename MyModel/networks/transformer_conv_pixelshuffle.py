#!/bin/env python
# -*- coding: utf-8 -*-

"""
Transformer variant that keeps the backbone from transformer.py and replaces the
linear decoder head with a Conv2d + PixelShuffle decoder initialized via ICNR.
"""

from __future__ import annotations

from typing import Optional
from typing import Sequence

import torch
import torch.nn as nn
from einops import rearrange

from .transformer import (
    MixedPrecisionRMSNorm,
    Transformer as BaseTransformer,
)

__all__ = [
    "Transformer",
    "ConvPixelShuffleHead",
    "ICNR_init",
    "get_net",
]


TOKEN_GRID_W = 32
TOKEN_GRID_H = 16


def ICNR_init(
    tensor: torch.Tensor,
    initializer,
    upscale_factor: int = 2,
    *args,
    **kwargs,
) -> None:
    """
    ICNR initialization for sub-pixel convolution weights.
    """
    upscale_factor_squared = upscale_factor * upscale_factor
    if tensor.shape[0] % upscale_factor_squared != 0:
        raise ValueError(
            "The size of the first dimension must be divisible by upscale_factor^2, "
            f"got tensor.shape[0]={tensor.shape[0]}, upscale_factor={upscale_factor}"
        )

    sub_kernel = torch.empty(
        tensor.shape[0] // upscale_factor_squared,
        *tensor.shape[1:],
        device=tensor.device,
        dtype=tensor.dtype,
    )
    sub_kernel = initializer(sub_kernel, *args, **kwargs)
    tensor.data.copy_(sub_kernel.repeat_interleave(upscale_factor_squared, dim=0))


class ConvPixelShuffleHead(nn.Module):
    """
    Decode tokens by first restoring the low-resolution token map, then applying
    Conv2d + PixelShuffle to recover the full-resolution field.
    """

    def __init__(
        self,
        n_features: int,
        n_output: int,
        n_embedding: int = 256,
        hidden_channels: Optional[int] = None,
        up_factor: int = 2,
        token_shape: Sequence[int] = (TOKEN_GRID_W, TOKEN_GRID_H),
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_output = n_output
        self.map_w, self.map_h = tuple(int(v) for v in token_shape)

        hidden = int(hidden_channels or n_features)
        self.gate_layer = nn.Linear(n_embedding, n_features, bias=True)
        self.in_norm = MixedPrecisionRMSNorm(n_features)

        self.pre = nn.Sequential(
            nn.Conv2d(n_features, hidden, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
        )
        self.up = nn.Conv2d(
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
        self.out = nn.Conv2d(hidden, n_output, kernel_size=3, padding=1, bias=True)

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
            embedding = embedding.to(device=in_tensor.device, dtype=in_tensor.dtype)

        gate_tensor = self.gate_layer(embedding).unsqueeze(1)
        in_normed = self.in_norm(in_tensor) * gate_tensor
        lowres_map = rearrange(
            in_normed,
            "b (w h) c -> b c w h",
            w=self.map_w,
            h=self.map_h,
        )
        out_tensor = self.pre(lowres_map)
        out_tensor = self.up(out_tensor)
        out_tensor = self.pixelshuffle(out_tensor)
        out_tensor = self.out(out_tensor)
        return out_tensor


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
        raw_spatial_size: Sequence[int] = (32, 64),
        coord_source_path: str | None = None,
        drop_last_latitude: bool = False,
        final_interpolation: bool = False,
        window_size: Sequence[int] | None = None,
        use_shift: bool = False,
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
            raw_spatial_size=raw_spatial_size,
            coord_source_path=coord_source_path,
            drop_last_latitude=drop_last_latitude,
            final_interpolation=final_interpolation,
            window_size=window_size,
            use_shift=use_shift,
        )
        self.head = ConvPixelShuffleHead(
            n_features=n_features,
            n_output=n_output,
            n_embedding=n_embedding,
            hidden_channels=head_hidden_channels,
            token_shape=self.token_shape,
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
    raw_spatial_size=(32, 64),
    coord_source_path=None,
    drop_last_latitude=False,
    final_interpolation=False,
    window_size=None,
    use_shift=False,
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
        raw_spatial_size=raw_spatial_size,
        coord_source_path=coord_source_path,
        drop_last_latitude=drop_last_latitude,
        final_interpolation=final_interpolation,
        window_size=window_size,
        use_shift=use_shift,
    )
    if device is None:
        device = torch.device("cpu")
    transformer = transformer.to(device=device, dtype=dtype)
    return transformer
