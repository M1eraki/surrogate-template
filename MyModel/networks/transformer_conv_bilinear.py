#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Transformer with bilinear-upsampling decoder head.

Identical backbone to ``transformer_conv_pixelshuffle.py``
but replaces ``Conv2d(hidden→hidden×4) + PixelShuffle(2)``
with ``Upsample(bilinear, ×2) + Conv2d(hidden→hidden)``.

Bilinear interpolation has no sub-pixel independence, so
it cannot develop the 2-pixel-period (Nyquist) checkerboard
artefacts that PixelShuffle produces under CRPS diversity
gradients or long autoregressive rollouts.
'''

# System modules
from __future__ import annotations
from typing import Optional

# External modules
import torch
import torch.nn as nn
from einops import rearrange

# Internal modules
from .transformer import (
    MixedPrecisionRMSNorm,
    Transformer as BaseTransformer,
)


__all__ = [
    "ConvBilinearHead",
    "TransformerBilinear",
    "get_net",
]


TOKEN_GRID_W = 32
TOKEN_GRID_H = 16


class ConvBilinearHead(nn.Module):
    r'''Decode tokens with bilinear upsampling + Conv2d refinement.

    Drop-in replacement for ``ConvPixelShuffleHead``.  The
    pipeline is::

        pre(3×3) → Upsample(bilinear ×2) → up(3×3) → out(3×3)

    whereas ``ConvPixelShuffleHead`` uses::

        pre(3×3) → up(3×3, ×4 ch) → PixelShuffle → out(3×3)

    Parameters
    ----------
    n_features : int
        Transformer token feature dimension.
    n_output : int
        Number of output channels.
    n_embedding : int, optional
        Conditioning embedding dimension.
    hidden_channels : int or None, optional
        Hidden channel count; defaults to ``n_features``.
    up_factor : int, optional
        Spatial upsampling factor.  Default is 2.

    Attributes
    ----------
    gate_layer : nn.Linear
        Projects embedding to feature-space gate.
    in_norm : MixedPrecisionRMSNorm
        RMS-norm on transformer tokens.
    pre : nn.Sequential
        Conv2d(3×3) + GELU at low resolution.
    upsample : nn.Upsample
        Bilinear ×2 upsampling (no learnable parameters).
    up : nn.Conv2d
        Refinement Conv2d(3×3) at full resolution.
    out : nn.Conv2d
        Final projection to ``n_output`` channels.
    '''

    def __init__(
            self,
            n_features: int,
            n_output: int,
            n_embedding: int = 256,
            hidden_channels: Optional[int] = None,
            up_factor: int = 2,
    ) -> None:
        r'''
        Parameters
        ----------
        n_features : int
            Transformer feature dimension.
        n_output : int
            Number of output channels.
        n_embedding : int, optional
            Embedding dimension.
        hidden_channels : int or None, optional
            Intermediate channel count.
        up_factor : int, optional
            Upsampling factor (spatial).

        Raises
        ------
        ValueError
            If ``up_factor < 1``.
        '''
        if up_factor < 1:
            raise ValueError(
                f"up_factor must be >= 1, got {up_factor}."
            )
        super().__init__()
        self.n_features = n_features
        self.n_output = n_output
        self.map_w = TOKEN_GRID_W
        self.map_h = TOKEN_GRID_H

        hidden = int(hidden_channels or n_features)
        self.gate_layer = nn.Linear(
            n_embedding, n_features, bias=True
        )
        self.in_norm = MixedPrecisionRMSNorm(n_features)
        self.pre = nn.Sequential(
            nn.Conv2d(
                n_features, hidden,
                kernel_size=3, padding=1, bias=False,
            ),
            nn.GELU(),
        )
        # Bilinear upsampling: no sub-pixel independence,
        # no checkerboard-producing channel structure.
        self.upsample = nn.Upsample(
            scale_factor=up_factor,
            mode="bilinear",
            align_corners=False,
        )
        self.up = nn.Conv2d(
            hidden, hidden,
            kernel_size=3, padding=1, bias=True,
        )
        self.out = nn.Conv2d(
            hidden, n_output,
            kernel_size=3, padding=1, bias=True,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r'''Forward pass.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Transformer output, shape ``(B, N_tokens, C)``.
        embedding : torch.Tensor or None, optional
            Conditioning embedding, shape ``(B, n_embedding)``.
            If ``None``, a zero tensor is used.

        Returns
        -------
        torch.Tensor
            Predicted field, shape
            ``(B, n_output,
            map_w * up_factor, map_h * up_factor)``.
        '''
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
        lowres_map = rearrange(
            in_normed,
            "b (w h) c -> b c w h",
            w=self.map_w,
            h=self.map_h,
        )
        out_tensor = self.pre(lowres_map)
        out_tensor = self.upsample(out_tensor)
        out_tensor = self.up(out_tensor)
        out_tensor = self.out(out_tensor)
        return out_tensor


class TransformerBilinear(BaseTransformer):
    r'''Same-arch transformer with bilinear decoder head.

    Subclasses ``BaseTransformer`` and replaces its head
    with ``ConvBilinearHead``.  All other parameters are
    identical to the PixelShuffle variant.

    Parameters
    ----------
    n_input : int, optional
        Input channel count.
    n_output : int, optional
        Output channel count.
    n_features : int, optional
        Transformer hidden dimension.
    n_blocks : int, optional
        Number of transformer blocks.
    n_heads : int, optional
        Number of attention heads.
    n_embedding : int, optional
        Embedding dimension.
    mult : int, optional
        FFN expansion factor.
    rope_max_l : int, optional
        RoPE maximum sequence length.
    rope_alpha : float, optional
        RoPE alpha scaling factor.
    wave_length : float, optional
        Fourier embedding wave length.
    use_time : bool, optional
        Whether to use pseudo-time embedding.
    head_hidden_channels : int or None, optional
        Hidden channel count in the decoder head.
    '''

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
        r'''
        Parameters
        ----------
        See class docstring for parameter descriptions.
        '''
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
        self.head = ConvBilinearHead(
            n_features=n_features,
            n_output=n_output,
            n_embedding=n_embedding,
            hidden_channels=head_hidden_channels,
        )


def get_net(
        n_input: int = 7,
        n_output: int = 7,
        n_blocks: int = 8,
        n_features: int = 512,
        n_heads: int = 8,
        mult: int = 2,
        rope_max_l: int = 7,
        rope_alpha: float = 0.025,
        use_time: bool = False,
        n_embedding: int = 256,
        wave_length: float = 0.1,
        head_hidden_channels: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
) -> TransformerBilinear:
    r'''Build a ``TransformerBilinear`` and move to device.

    Parameters
    ----------
    n_input : int, optional
        Input channel count.
    n_output : int, optional
        Output channel count.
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
        Whether to use pseudo-time embedding.
    n_embedding : int, optional
        Embedding dimension.
    wave_length : float, optional
        Fourier embedding wave length.
    head_hidden_channels : int or None, optional
        Hidden channels in the decoder head.
    device : torch.device or None, optional
        Target device; defaults to CPU.
    dtype : torch.dtype, optional
        Target dtype; defaults to float32.

    Returns
    -------
    TransformerBilinear
        Network on ``device`` in ``dtype``.
    '''
    transformer = TransformerBilinear(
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
