#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Thin wrapper around the bilinear-upsampling same-arch transformer.

Drop-in replacement for ``SameArchTransformer`` that uses bilinear
interpolation instead of PixelShuffle in the decoder head.
All constructor parameters are identical, so experiment configs
only need to change the ``_target_`` and ``/network`` override.
'''

# System modules
import logging
from typing import Sequence

# External modules
import torch

# Internal modules
from .transformer_conv_bilinear import get_net


main_logger = logging.getLogger(__name__)


__all__ = ["SameArchTransformerBilinear"]


class SameArchTransformerBilinear(torch.nn.Module):
    r'''Same-arch transformer with bilinear decoder head.

    Wraps ``TransformerBilinear`` with the same interface as
    ``SameArchTransformer``, exposing ``n_input``,
    ``n_output``, and the variable-index attributes required
    by training and forecast modules.

    Parameters
    ----------
    n_input : int or None, optional
        Network input channels.  If ``None``, computed from
        ``level_variable_indices``, ``surface_variable_indices``
        and ``level_count``.
    n_output : int or None, optional
        Network output channels.  Defaults to ``n_input``.
    level_variable_indices : Sequence[int], optional
        Variable indices treated as multi-level fields.
    surface_variable_indices : Sequence[int], optional
        Variable indices treated as surface fields.
    level_count : int, optional
        Number of vertical levels.
    n_blocks : int, optional
        Number of transformer blocks.
    n_features : int, optional
        Transformer hidden dimension.
    n_heads : int, optional
        Number of attention heads.
    mult : int, optional
        FFN expansion factor.
    rope_max_l : int, optional
        RoPE max sequence length.
    rope_alpha : float, optional
        RoPE alpha.
    use_time : bool, optional
        Whether to use pseudo-time conditioning.
    n_embedding : int, optional
        Embedding dimension.
    wave_length : float, optional
        Fourier embedding wave length.
    head_hidden_channels : int or None, optional
        Hidden channels in the bilinear decoder head.

    Attributes
    ----------
    n_input : int
        Effective input channel count.
    n_output : int
        Effective output channel count.
    level_variable_indices : tuple[int, ...]
        Level variable indices.
    surface_variable_indices : tuple[int, ...]
        Surface variable indices.
    level_count : int
        Number of vertical levels.
    model : TransformerBilinear
        Underlying network.
    '''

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
        r'''
        Parameters
        ----------
        See class docstring.
        '''
        super().__init__()
        self.level_variable_indices = tuple(
            level_variable_indices
        )
        self.surface_variable_indices = tuple(
            surface_variable_indices
        )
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

        self.model = get_net(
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
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r'''Forward pass to the wrapped bilinear transformer.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Input field, shape ``(B, n_input, H, W)``.
        pseudo_time : torch.Tensor or None, optional
            Pseudo-time tensor, shape ``(B, 1)``.

        Returns
        -------
        torch.Tensor
            Output field, shape ``(B, n_output, H, W)``.
        '''
        return self.model(
            in_tensor,
            pseudo_time=pseudo_time,
        )
