#!/bin/env python
# -*- coding: utf-8 -*-

r'''Wrapper for the same-arch four-stage token U-Net transformer.'''

from __future__ import annotations

import logging
from typing import Sequence

import torch

from .transformer_unet import get_net


main_logger = logging.getLogger(__name__)


__all__ = ["SameArchTransformerUNet"]


class SameArchTransformerUNet(torch.nn.Module):
    r'''Same-arch transformer with down/up-sampling token stages.'''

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
            n_blocks: int | None = None,
            stage_depths: Sequence[int] = (2, 6, 6, 2),
            n_features: int = 1024,
            n_heads: int = 8,
            mult: int = 2,
            rope_max_l: int = 7,
            rope_alpha: float = 0.025,
            use_time: bool = False,
            n_embedding: int = 256,
            wave_length: float = 0.1,
            head_hidden_channels: int | None = None,
            decoder_upsampling: str = "pixelshuffle",
            raw_spatial_size: Sequence[int] = (32, 64),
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
        self.n_blocks = (
            sum(int(v) for v in stage_depths)
            if n_blocks is None else int(n_blocks)
        )
        self.stage_depths = tuple(int(v) for v in stage_depths)
        self.n_features = int(n_features)
        self.n_heads = int(n_heads)
        self.use_time = bool(use_time)
        self.n_embedding = int(n_embedding)

        self.model = get_net(
            n_input=self.n_input,
            n_output=self.n_output,
            n_blocks=n_blocks,
            stage_depths=self.stage_depths,
            n_features=n_features,
            n_heads=n_heads,
            mult=mult,
            rope_max_l=rope_max_l,
            rope_alpha=rope_alpha,
            use_time=use_time,
            n_embedding=n_embedding,
            wave_length=wave_length,
            head_hidden_channels=head_hidden_channels,
            decoder_upsampling=decoder_upsampling,
            raw_spatial_size=raw_spatial_size,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.decoder_upsampling = self.model.decoder_upsampling

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r'''Forward to the wrapped token U-Net transformer.'''
        return self.model(
            in_tensor,
            pseudo_time=pseudo_time,
        )
