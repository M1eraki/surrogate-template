#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Swin U-Net transformer for high-resolution global grids.

Layout for the 1.5 degree grid without its south-pole row
(240 lon x 120 lat, tokens longitude-major):

1. ``Tokenizer``: 2x2 patches -> 120 x 60 tokens, width ``d``.
2. Encoder: Swin window blocks at 120 x 60.
3. ``DownSample``: 2x2 token merge -> 60 x 30 tokens, width
   ``2d``.
4. Bottleneck: global attention blocks (``StageTransformerBlock``)
   over all 1800 tokens.
5. ``UpSample`` back to 120 x 60, width ``d``; the encoder output is
   concatenated and projected back to ``d``.
6. Decoder: Swin window blocks at 120 x 60.
7. ``ConvPixelShuffleHead``: 2x upsampling to the 240 x 120 grid.

Both resolutions use spherical rotary embeddings evaluated at the
token centroids on the sphere. The optional time embedding follows
the same-arch transformer: with ``use_time=False`` every gate sees
a zero embedding, so the deterministic network keeps the structure
of the flow-matching one.
'''

# System modules
import logging
from typing import Optional, Sequence

# External modules
import torch
from torch.utils.checkpoint import checkpoint

# Internal modules
from .geoarches_archesweather_layers import DownSample, UpSample
from .swin_2d_layers import SwinBlock2D
from .token_coords import build_token_mesh_features
from .transformer import RandomFourierEmbedding, Tokenizer
from .transformer_conv_pixelshuffle import ConvPixelShuffleHead
from .transformer_unet import StageTransformerBlock


main_logger = logging.getLogger(__name__)

__all__ = ["TransformerSwinUNet"]


PATCH_SIZE = 2
GRID_DIVISOR = 4


class TransformerSwinUNet(torch.nn.Module):
    r'''
    Swin encoder/decoder around a global-attention bottleneck.

    Parameters
    ----------
    n_input : int
        Number of input channels.
    n_output : int
        Number of output channels.
    lat_deg : sequence of float
        Latitudes of the network grid in data order (pole row
        already removed); length must be divisible by 4.
    lon_deg : sequence of float
        Longitudes of the network grid; length must be divisible
        by 4.
    hires_features : int, optional, default = 512
        Token width at the patch-2 resolution. The bottleneck uses
        twice this width.
    n_heads : int, optional, default = 8
        Attention heads at both resolutions.
    encoder_depth : int, optional, default = 2
        Swin blocks before the down-sampling.
    bottleneck_depth : int, optional, default = 12
        Global attention blocks at the low resolution.
    decoder_depth : int, optional, default = 2
        Swin blocks after the up-sampling.
    window_size : sequence of int, optional, default = (12, 12)
        Swin window as ``(window_lon, window_lat)`` in tokens.
    shift_size : sequence of int, optional, default = (6, 6)
        Roll of every second Swin block as ``(lon, lat)``.
    mult : int, optional, default = 2
        Hidden width multiplier of the SwiGLU MLPs.
    hires_rope_max_l : int, optional, default = 26
        Highest harmonic degree of the high-resolution RoPE.
    lowres_rope_max_l : int, optional, default = 13
        Highest harmonic degree of the bottleneck RoPE.
    rope_alpha : float, optional, default = 0.025
        Scale of the rotary angles.
    use_time : bool, optional, default = False
        If True, embed ``pseudo_time`` with random Fourier
        features; otherwise every gate sees a zero embedding.
    n_embedding : int, optional, default = 256
        Width of the time embedding.
    wave_length : float, optional, default = 0.1
        Wave length of the Fourier features.
    head_hidden_channels : int, optional, default = 256
        Hidden channels of the pixel-shuffle head.
    use_checkpoint : bool, optional, default = False
        If True, recompute block activations in the backward pass
        during training to save memory.

    Attributes
    ----------
    grid_shape : Tuple[int, int]
        Network grid as ``(n_lon, n_lat)``.
    token_shape : Tuple[int, int]
        Patch-2 token grid.
    low_token_shape : Tuple[int, int]
        Bottleneck token grid.
    embedding : RandomFourierEmbedding or None
        Time embedding, None when ``use_time`` is False.

    Raises
    ------
    ValueError
        If a grid size is not divisible by 4, a depth is negative,
        or a layer rejects its configuration.

    Examples
    --------
    >>> lat = np.linspace(-88.5, 90.0, 120)
    >>> lon = np.arange(240) * 1.5
    >>> net = TransformerSwinUNet(82, 82, lat, lon)
    >>> net(torch.randn(1, 82, 240, 120)).shape
    torch.Size([1, 82, 240, 120])
    '''

    def __init__(
            self,
            n_input: int,
            n_output: int,
            lat_deg: Sequence[float],
            lon_deg: Sequence[float],
            hires_features: int = 512,
            n_heads: int = 8,
            encoder_depth: int = 2,
            bottleneck_depth: int = 12,
            decoder_depth: int = 2,
            window_size: Sequence[int] = (12, 12),
            shift_size: Sequence[int] = (6, 6),
            mult: int = 2,
            hires_rope_max_l: int = 26,
            lowres_rope_max_l: int = 13,
            rope_alpha: float = 0.025,
            use_time: bool = False,
            n_embedding: int = 256,
            wave_length: float = 0.1,
            head_hidden_channels: int = 256,
            use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self._validate_config(
            lat_deg, lon_deg,
            (encoder_depth, bottleneck_depth, decoder_depth),
        )
        self.n_input = int(n_input)
        self.n_output = int(n_output)
        self.n_embedding = int(n_embedding)
        self.hires_features = int(hires_features)
        self.lowres_features = 2 * self.hires_features
        self.use_checkpoint = bool(use_checkpoint)
        self.grid_shape = (len(lon_deg), len(lat_deg))
        self.token_shape = (
            self.grid_shape[0] // PATCH_SIZE,
            self.grid_shape[1] // PATCH_SIZE,
        )
        self.low_token_shape = (
            self.token_shape[0] // 2, self.token_shape[1] // 2,
        )
        hires_mesh = build_token_mesh_features(
            lat_deg, lon_deg, n_pool=1, max_l=hires_rope_max_l,
        )
        lowres_mesh = build_token_mesh_features(
            lat_deg, lon_deg, n_pool=2, max_l=lowres_rope_max_l,
        )

        self.tokenizer = Tokenizer(
            n_channels=self.n_input, n_features=self.hires_features,
        )
        swin_kwargs = {
            "n_features": self.hires_features,
            "n_heads": n_heads,
            "n_embedding": self.n_embedding,
            "grid_shape": self.token_shape,
            "window_size": window_size,
            "mesh_features": hires_mesh,
            "mult": mult,
            "rope_alpha": rope_alpha,
        }
        self.encoder_blocks = self._make_swin_stage(
            encoder_depth, shift_size, swin_kwargs,
        )
        self.downsample = DownSample(
            in_dim=self.hires_features,
            input_resolution=(1, *self.token_shape),
            output_resolution=(1, *self.low_token_shape),
        )
        self.bottleneck_blocks = torch.nn.ModuleList([
            StageTransformerBlock(
                n_features=self.lowres_features,
                n_heads=n_heads,
                n_embedding=self.n_embedding,
                mesh_features=lowres_mesh,
                mult=mult,
                rope_alpha=rope_alpha,
            )
            for _ in range(int(bottleneck_depth))
        ])
        self.upsample = UpSample(
            in_dim=self.lowres_features,
            out_dim=self.hires_features,
            input_resolution=(1, *self.low_token_shape),
            output_resolution=(1, *self.token_shape),
        )
        self.skip_fusion = torch.nn.Linear(
            2 * self.hires_features, self.hires_features, bias=False,
        )
        self.decoder_blocks = self._make_swin_stage(
            decoder_depth, shift_size, swin_kwargs,
        )
        self.head = ConvPixelShuffleHead(
            n_features=self.hires_features,
            n_output=self.n_output,
            n_embedding=self.n_embedding,
            hidden_channels=head_hidden_channels,
            up_factor=PATCH_SIZE,
            token_grid_shape=self.token_shape,
        )
        self.embedding: Optional[RandomFourierEmbedding] = (
            RandomFourierEmbedding(
                self.n_embedding, self.lowres_features, wave_length,
            )
            if use_time else None
        )

    @staticmethod
    def _validate_config(
            lat_deg: Sequence[float],
            lon_deg: Sequence[float],
            depths: Sequence[int],
    ) -> None:
        r'''
        Check the grid divisibility and the stage depths.

        Parameters
        ----------
        lat_deg : sequence of float
            Network latitudes.
        lon_deg : sequence of float
            Network longitudes.
        depths : sequence of int
            Encoder, bottleneck and decoder depths.

        Raises
        ------
        ValueError
            If a grid size is not a positive multiple of 4 or a
            depth is negative.

        Examples
        --------
        >>> TransformerSwinUNet._validate_config(lat, lon, (2, 12, 2))
        '''
        for name, values in (("lat_deg", lat_deg), ("lon_deg", lon_deg)):
            size = len(values)
            if size < GRID_DIVISOR or size % GRID_DIVISOR != 0:
                raise ValueError(
                    f"{name} has {size} values; the grid must be a "
                    f"positive multiple of {GRID_DIVISOR} for the "
                    "patch and the 2x down-sampling."
                )
        if any(int(depth) < 0 for depth in depths):
            raise ValueError(
                f"Stage depths must be >= 0, got {tuple(depths)}."
            )

    @staticmethod
    def _make_swin_stage(
            depth: int,
            shift_size: Sequence[int],
            swin_kwargs: dict,
    ) -> torch.nn.ModuleList:
        r'''
        Build a Swin stage whose odd blocks use shifted windows.

        Parameters
        ----------
        depth : int
            Number of blocks.
        shift_size : sequence of int
            Roll of the shifted blocks.
        swin_kwargs : dict
            Keyword arguments shared by all blocks.

        Returns
        -------
        torch.nn.ModuleList
            The stage blocks.

        Examples
        --------
        >>> stage = TransformerSwinUNet._make_swin_stage(2, (6, 6), kw)
        '''
        return torch.nn.ModuleList([
            SwinBlock2D(
                shift_size=(0, 0) if idx % 2 == 0 else shift_size,
                **swin_kwargs,
            )
            for idx in range(int(depth))
        ])

    def _embedding(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: Optional[torch.Tensor],
    ) -> torch.Tensor:
        r'''
        Return the time embedding or zeros, as in the same-arch net.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Network input, used for batch size, device and dtype.
        pseudo_time : torch.Tensor or None
            Flow-matching time of shape ``(B, 1)``.

        Returns
        -------
        torch.Tensor
            Embedding of shape ``(B, n_embedding)``.

        Examples
        --------
        >>> net._embedding(x, None).abs().sum()
        tensor(0.)
        '''
        if self.embedding is not None and pseudo_time is not None:
            return self.embedding(pseudo_time)
        return torch.zeros(
            in_tensor.shape[0],
            self.n_embedding,
            device=in_tensor.device,
            dtype=in_tensor.dtype,
        )

    def _apply_blocks(
            self,
            blocks: torch.nn.ModuleList,
            tokens: torch.Tensor,
            embedding: torch.Tensor,
    ) -> torch.Tensor:
        r'''
        Run blocks in order, with optional activation checkpointing.

        Parameters
        ----------
        blocks : torch.nn.ModuleList
            Blocks taking ``(tokens, embedding)``.
        tokens : torch.Tensor
            Input tokens.
        embedding : torch.Tensor
            Time embedding.

        Returns
        -------
        torch.Tensor
            Output tokens.

        Examples
        --------
        >>> out = net._apply_blocks(net.encoder_blocks, tokens, emb)
        '''
        recompute = (
            self.use_checkpoint
            and self.training
            and torch.is_grad_enabled()
        )
        for block in blocks:
            if recompute:
                tokens = checkpoint(
                    block, tokens, embedding, use_reentrant=False,
                )
            else:
                tokens = block(tokens, embedding)
        return tokens

    def _validate_input(
            self,
            in_tensor: torch.Tensor,
    ) -> None:
        r'''
        Check the input layout ``(B, n_input, n_lon, n_lat)``.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Network input.

        Raises
        ------
        ValueError
            If the shape does not match the configured grid.

        Examples
        --------
        >>> net._validate_input(torch.zeros(1, 82, 240, 120))
        '''
        expected = (self.n_input, *self.grid_shape)
        if in_tensor.ndim != 4 or tuple(in_tensor.shape[1:]) != expected:
            raise ValueError(
                f"Expected input (B, {expected[0]}, {expected[1]}, "
                f"{expected[2]}), got {tuple(in_tensor.shape)}. "
                "The pole row must be removed before the network."
            )

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r'''
        Predict the output field from the input field.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Input of shape ``(B, n_input, n_lon, n_lat)``.
        pseudo_time : torch.Tensor, optional, default = None
            Flow-matching time of shape ``(B, 1)``; ignored when
            ``use_time`` is False.

        Returns
        -------
        torch.Tensor
            Output of shape ``(B, n_output, n_lon, n_lat)``.

        Raises
        ------
        ValueError
            If the input shape does not match the grid.

        Examples
        --------
        >>> net(torch.randn(1, 82, 240, 120)).shape
        torch.Size([1, 82, 240, 120])
        '''
        self._validate_input(in_tensor)
        embedding = self._embedding(in_tensor, pseudo_time)
        tokens = self.tokenizer(in_tensor)
        tokens = self._apply_blocks(
            self.encoder_blocks, tokens, embedding,
        )
        skip = tokens
        tokens = self.downsample(tokens)
        tokens = self._apply_blocks(
            self.bottleneck_blocks, tokens, embedding,
        )
        tokens = self.upsample(tokens)
        tokens = self.skip_fusion(torch.cat((tokens, skip), dim=-1))
        tokens = self._apply_blocks(
            self.decoder_blocks, tokens, embedding,
        )
        return self.head(tokens, embedding)
