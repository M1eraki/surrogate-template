#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Horizontal Swin attention for the GeoArches 3D backbone.'''

import torch
import torch.nn.functional as F

from .geoarches_archesweather_layers import (
    CondBasicLayer,
    EarthSpecificBlock,
)
from .swin_2d_layers import (
    _validate_window_config,
    build_lat_shift_mask,
    window_partition_2d,
    window_reverse_2d,
)


class GeoArchesSwinBlock(EarthSpecificBlock):
    r'''Keep the original column attention, AdaLN, residuals and MLP.'''

    def __init__(self, **kwargs) -> None:
        z, width, height = kwargs["window_size"]
        if z != 1:
            raise ValueError("Horizontal attention requires window depth 1.")
        if kwargs.get("spatial_pos_encoding") != "spherical_rope":
            raise ValueError("GeoArches Swin requires spherical_rope.")
        shift = (0, 0)
        if kwargs.get("roll_type", 0):
            shift = (width // 2, height // 2)
        _validate_window_config(
            kwargs["input_resolution"][1:], (width, height), shift,
        )
        kwargs["shift_size"] = (0, *shift)
        super().__init__(**kwargs)
        # Longitude is cyclic. Only the two latitude edges need a mask.
        mask = None
        if shift[1]:
            mask = build_lat_shift_mask(
                self.input_resolution[2], (width, height), shift[1],
            )
        self.register_buffer("lat_mask", mask, persistent=False)

    def _horizontal_attention(self, x: torch.Tensor) -> torch.Tensor:
        r'''Rotate before shifting so geographic coordinates follow tokens.'''
        batch, length, channels = x.shape
        levels, n_lon, n_lat = self.input_resolution
        heads = self.num_heads
        head_dim = channels // heads
        window = self.window_size[1:]
        shift = self.shift_size[1:]
        # GeoArches RoPE expects (batch, heads, levels, lon*lat, dim).
        query, key, value = self.attn.qkv(x).reshape(
            batch, levels, n_lon * n_lat, 3, heads, head_dim,
        ).permute(3, 0, 4, 1, 2, 5).unbind(0)
        query = self.attn.rope(query)
        key = self.attn.rope(key)
        qkv = torch.stack(
            [t.movedim(1, 3) for t in (query, key, value)], dim=3,
        ).view(batch * levels, n_lon, n_lat, 3, heads, head_dim)
        if self.roll:
            qkv = torch.roll(qkv, (-shift[0], -shift[1]), dims=(1, 2))
        windows = window_partition_2d(qkv, window)
        nx, ny, tokens = windows.shape[1:4]
        query, key, value = windows.reshape(
            -1, tokens, 3, heads, head_dim,
        ).permute(2, 0, 3, 1, 4).unbind(0)
        mask = None
        if self.lat_mask is not None:
            mask = self.lat_mask.expand(
                batch * levels * nx, -1, -1, -1,
            ).reshape(-1, 1, tokens, tokens)
        out = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=mask,
            dropout_p=self.attn.attn_drop.p if self.training else 0.0,
            scale=self.attn.scale,
        )
        out = out.transpose(1, 2).reshape(
            batch * levels, nx, ny, tokens, channels,
        )
        out = window_reverse_2d(out, window)
        if self.roll:
            out = torch.roll(out, shift, dims=(1, 2))
        out = self.attn.proj(out.reshape(batch, length, channels))
        return self.attn.proj_drop(out)


class GeoArchesSwinStage(CondBasicLayer):
    r'''Alternate ordinary and half-shifted horizontal windows.'''

    block_cls = GeoArchesSwinBlock
