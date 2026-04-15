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
    ) -> None:
        super().__init__()
        if n_input is None:
            n_input = (
                len(tuple(level_variable_indices))
                * int(level_count)
                + len(tuple(surface_variable_indices))
            )
        if n_output is None:
            n_output = n_input

        self.model = get_net(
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
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''Forward to the wrapped vendored transformer.'''
        return self.model(in_tensor)
