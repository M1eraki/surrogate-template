#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Longitude-RoPE transformer with a Conv+PixelShuffle decoder.'''

# System modules
from typing import Sequence

# External modules
import torch

# Internal modules
from .transformer_conv_pixelshuffle import ConvPixelShuffleHead
from .transformer_lon_rope_lat_pe import (
    TOKEN_GRID_SHAPE,
    Transformer as BaseTransformer,
)


__all__ = ["Transformer", "get_net"]


class Transformer(BaseTransformer):
    r'''Replace the linear decoder with the same-arch convolutional head.'''

    def __init__(
            self,
            n_input: int = 3,
            n_output: int = 3,
            n_features: int = 512,
            n_blocks: int = 4,
            n_heads: int = 8,
            n_embedding: int = 256,
            mult: int = 2,
            token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
            longitude_max_wavenumber: int = 16,
            latitude_embedding_std: float = 0.02,
            wave_length: float = 0.1,
            use_time: bool = True,
            head_hidden_channels: int | None = None,
    ) -> None:
        super().__init__(
            n_input=n_input,
            n_output=n_output,
            n_features=n_features,
            n_blocks=n_blocks,
            n_heads=n_heads,
            n_embedding=n_embedding,
            mult=mult,
            token_grid_shape=token_grid_shape,
            longitude_max_wavenumber=longitude_max_wavenumber,
            latitude_embedding_std=latitude_embedding_std,
            wave_length=wave_length,
            use_time=use_time,
        )
        self.head = ConvPixelShuffleHead(
            n_features=n_features,
            n_output=n_output,
            n_embedding=n_embedding,
            hidden_channels=head_hidden_channels,
            token_grid_shape=token_grid_shape,
        )


def get_net(
        n_input: int = 7,
        n_output: int = 7,
        n_blocks: int = 8,
        n_features: int = 512,
        n_heads: int = 8,
        mult: int = 2,
        token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
        longitude_max_wavenumber: int = 16,
        latitude_embedding_std: float = 0.02,
        use_time: bool = False,
        n_embedding: int = 256,
        wave_length: float = 0.1,
        head_hidden_channels: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
) -> Transformer:
    r'''Construct the Conv+PixelShuffle positional transformer.'''
    transformer = Transformer(
        n_input=n_input,
        n_output=n_output,
        n_blocks=n_blocks,
        n_features=n_features,
        n_heads=n_heads,
        mult=mult,
        token_grid_shape=token_grid_shape,
        longitude_max_wavenumber=longitude_max_wavenumber,
        latitude_embedding_std=latitude_embedding_std,
        use_time=use_time,
        n_embedding=n_embedding,
        wave_length=wave_length,
        head_hidden_channels=head_hidden_channels,
    )
    if device is None:
        device = torch.device("cpu")
    return transformer.to(device=device, dtype=dtype)
