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
4. Stages 2 and 3 attend globally over all 1800 tokens. Each
   stage can share one gate projection among its own blocks.
5. Concatenate the upsampled and encoder tokens at 120 x 60.
6. Decode at width ``2d`` or use the legacy projection to ``d``.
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
from .transformer_unet import _make_stage


main_logger = logging.getLogger(__name__)

__all__ = ["TransformerSwinUNet"]


PATCH_SIZE = 2
GRID_DIVISOR = 4


def _apply_blocks(
        blocks: torch.nn.ModuleList,
        tokens: torch.Tensor,
        conditioning: torch.Tensor,
        use_checkpoint: bool,
) -> torch.Tensor:
    r'''Apply each block to tokens with the same embedding or gate vector.'''
    recompute = use_checkpoint and torch.is_grad_enabled()
    for block in blocks:
        if recompute:
            tokens = checkpoint(
                block, tokens, conditioning, use_reentrant=False,
            )
        else:
            tokens = block(tokens, conditioning)
    return tokens


class _GlobalStage(torch.nn.Module):
    r'''Global blocks with a single optional gate projection per stage.'''

    def __init__(
            self,
            depth: int,
            n_features: int,
            n_embedding: int,
            share_stage_gates: bool,
            **kwargs,
    ) -> None:
        super().__init__()
        self.gate_layer = (
            torch.nn.Linear(n_embedding, 2 * n_features)
            if share_stage_gates and depth > 0 else None
        )
        self.blocks = _make_stage(
            depth=depth,
            n_features=n_features,
            n_embedding=n_embedding,
            external_gate=share_stage_gates,
            **kwargs,
        )

    def forward(
            self,
            tokens: torch.Tensor,
            embedding: torch.Tensor,
            use_checkpoint: bool,
    ) -> torch.Tensor:
        if self.gate_layer is not None:
            embedding = self.gate_layer(embedding)
        return _apply_blocks(self.blocks, tokens, embedding, use_checkpoint)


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
    bottleneck_depth : int, optional
        Legacy single bottleneck depth (12 by default). Old configs
        retain their per-block gates and checkpoint keys.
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
    stage1_depth, stage4_depth : int, optional
        Override encoder and decoder depths in the four-stage layout.
    stage2_depth, stage3_depth : int, optional
        Supply both to split the global bottleneck into two stages.
    share_stage_gates : bool, optional, default = False
        Project the embedding once per low-resolution stage.
    use_skip_fusion : bool, optional, default = True
        Keep the linear skip projection for older saved configs.
        Set False to pass both branches directly to the decoder.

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
            bottleneck_depth: Optional[int] = None,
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
            stage1_depth: Optional[int] = None,
            stage2_depth: Optional[int] = None,
            stage3_depth: Optional[int] = None,
            stage4_depth: Optional[int] = None,
            share_stage_gates: bool = False,
            use_skip_fusion: bool = True,
    ) -> None:
        super().__init__()
        if stage1_depth is not None:
            encoder_depth = stage1_depth
        if stage4_depth is not None:
            decoder_depth = stage4_depth
        if stage2_depth is None and stage3_depth is None:
            if share_stage_gates:
                raise ValueError(
                    "Shared gates require stage2_depth and stage3_depth."
                )
            if bottleneck_depth is None:
                bottleneck_depth = 12
            low_depths = (bottleneck_depth,)
        else:
            if stage2_depth is None or stage3_depth is None:
                raise ValueError("Set both stage2_depth and stage3_depth.")
            if bottleneck_depth is not None:
                raise ValueError(
                    "bottleneck_depth conflicts with split stage depths."
                )
            low_depths = (stage2_depth, stage3_depth)
        self._validate_config(
            lat_deg, lon_deg,
            (encoder_depth, *low_depths, decoder_depth),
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
        global_kwargs = dict(
            n_features=self.lowres_features,
            n_heads=n_heads,
            n_embedding=self.n_embedding,
            mesh_features=lowres_mesh,
            mult=mult,
            rope_alpha=rope_alpha,
        )
        if bottleneck_depth is not None:
            self.bottleneck_blocks = _make_stage(
                depth=bottleneck_depth, **global_kwargs,
            )
        else:
            self.bottleneck_blocks = None
            self.stage2 = _GlobalStage(
                stage2_depth, share_stage_gates=share_stage_gates,
                **global_kwargs,
            )
            self.stage3 = _GlobalStage(
                stage3_depth, share_stage_gates=share_stage_gates,
                **global_kwargs,
            )
        self.upsample = UpSample(
            in_dim=self.lowres_features,
            out_dim=self.hires_features,
            input_resolution=(1, *self.low_token_shape),
            output_resolution=(1, *self.token_shape),
        )
        concat_width = 2 * self.hires_features
        decoder_width = self.hires_features if use_skip_fusion else concat_width
        self.skip_fusion = (
            torch.nn.Linear(concat_width, decoder_width, bias=False)
            if use_skip_fusion else None
        )
        self.decoder_blocks = self._make_swin_stage(
            decoder_depth, shift_size,
            {**swin_kwargs, "n_features": decoder_width},
        )
        self.head = ConvPixelShuffleHead(
            n_features=decoder_width,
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
        recompute = self.use_checkpoint and self.training
        tokens = _apply_blocks(
            self.encoder_blocks, tokens, embedding, recompute,
        )
        skip = tokens
        tokens = self.downsample(tokens)
        if self.bottleneck_blocks is not None:
            tokens = _apply_blocks(
                self.bottleneck_blocks, tokens, embedding, recompute,
            )
        else:
            tokens = self.stage2(tokens, embedding, recompute)
            tokens = self.stage3(tokens, embedding, recompute)
        tokens = self.upsample(tokens)
        tokens = torch.cat((tokens, skip), dim=-1)
        if self.skip_fusion is not None:
            tokens = self.skip_fusion(tokens)
        tokens = _apply_blocks(
            self.decoder_blocks, tokens, embedding, recompute,
        )
        return self.head(tokens, embedding)
