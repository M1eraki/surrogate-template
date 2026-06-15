#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Thin wrapper around the vendored same-arch transformer with Conv+PixelShuffle head.'''

# System modules
import logging
from typing import Sequence

# External modules
import torch

# Internal modules
from .transformer_conv_pixelshuffle import get_net


main_logger = logging.getLogger(__name__)


__all__ = ["SameArchTransformer"]


_load_same_arch_factory = lambda: get_net


class SameArchTransformer(torch.nn.Module):
    r'''Instantiate the vendored same-arch transformer with Conv+PixelShuffle decoder head.'''

    def __init__(
            self,
            n_input: int | None = None,
            n_output: int | None = None,
            level_variable_indices: Sequence[int] = (
                0, 1, 2, 3, 4, 5,
            ),
            surface_variable_indices: Sequence[int] = (
                6, 7, 8, 9,
            ),
            level_count: int = 13,
            n_blocks: int = 16,
            n_features: int = 1024,
            n_heads: int = 8,
            mult: int = 2,
            rope_max_l: int = 7,
            rope_alpha: float = 0.025,
            use_time: bool = False,
            n_embedding: int = 256,
            wave_length: float = 0.1,
            head_hidden_channels: int | None = None,
            raw_spatial_size: Sequence[int] = (32, 64),
            coord_source_path: str | None = None,
            drop_last_latitude: bool = False,
            final_interpolation: bool = False,
            window_size: Sequence[int] | None = None,
            use_shift: bool = False,
    ) -> None:
        super().__init__()
        self.level_variable_indices = tuple(level_variable_indices)
        self.surface_variable_indices = tuple(surface_variable_indices)
        self.level_count = int(level_count)
        if n_input is None:
            n_input = (
                len(self.level_variable_indices)
                * self.level_count
                + len(self.surface_variable_indices)
            )
        if n_output is None:
            n_output = n_input
        self.n_input = int(n_input)
        self.n_output = int(n_output)
        self.n_blocks = int(n_blocks)
        self.n_features = int(n_features)
        self.n_heads = int(n_heads)
        self.use_time = bool(use_time)
        self.n_embedding = int(n_embedding)
        factory = _load_same_arch_factory()

        self.model = factory(
            n_input=self.n_input,
            n_output=self.n_output,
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
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r'''Forward to the wrapped vendored transformer.'''
        return self.model(
            in_tensor,
            pseudo_time=pseudo_time,
        )
