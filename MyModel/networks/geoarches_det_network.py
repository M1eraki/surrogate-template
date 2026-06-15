#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Geoarches deterministic network adapted to MyModel.'''

from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
import torch.utils.checkpoint as gradient_checkpoint

from .geoarches_archesweather_layers import (
    CondBasicLayer,
    Conv3dSimple,
    DownSample,
    ICNR_init,
    LinVert,
    Mlp,
    SwiGLU,
    UpSample,
)
from .geoarches_spherical_rope import (
    build_stage_mesh_features,
    resolve_raw_spatial_size,
)


DEFAULT_CONSTANT_MASKS_PATH = (
    "/net/libre/camelot/chaopeng.ji/geoarches-32-64/"
    "geoarches/geoarches/stats/archesweather_constant_masks.pt"
)


__all__ = [
    "ArchesWeatherCondBackbone",
    "GeoArchesDetNetwork",
    "WeatherEncodeDecodeLayer",
]


def _load_constant_masks(
        path: str,
) -> torch.Tensor:
    r'''Load the static geoarches constant masks.'''
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Constant masks file not found: {path}"
        )
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        ).float()
    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        ).float()


class WeatherEncodeDecodeLayer(nn.Module):
    r'''Encoder/decoder pair for grouped surface and level fields.'''

    def __init__(
            self,
            img_size: Sequence[int] = (13, 64, 32),
            emb_dim: int = 192,
            out_emb_dim: int = 384,
            patch_size: Sequence[int] = (2, 2, 2),
            surface_ch: int = 4,
            level_ch: int = 6,
            n_concatenated_states: int = 0,
            final_interpolation: bool = False,
            auto_move_to_device: bool = True,
            use_constant_masks: bool = True,
            constant_masks_path: str = DEFAULT_CONSTANT_MASKS_PATH,
            drop_last_latitude: bool = False,
    ) -> None:
        super().__init__()
        self.img_size = tuple(int(v) for v in img_size)
        self.emb_dim = int(emb_dim)
        self.out_emb_dim = int(out_emb_dim)
        self.patch_size = tuple(int(v) for v in patch_size)
        self.surface_ch = int(surface_ch)
        self.level_ch = int(level_ch)
        self.n_concatenated_states = int(n_concatenated_states)
        self.final_interpolation = bool(final_interpolation)
        self.auto_move_to_device = bool(auto_move_to_device)
        self.use_constant_masks = bool(use_constant_masks)
        self.constant_masks_path = str(constant_masks_path)
        self.drop_last_latitude = bool(drop_last_latitude)

        if self.use_constant_masks:
            constant_masks = _load_constant_masks(
                self.constant_masks_path
            )
            if tuple(constant_masks.shape[-2:]) != self.img_size[1:]:
                if tuple(constant_masks.shape[-2:]) == (
                    self.img_size[2],
                    self.img_size[1],
                ):
                    constant_masks = constant_masks.transpose(
                        -1, -2,
                    ).contiguous()
                else:
                    raise ValueError(
                        "Constant masks spatial shape does not match "
                        f"img_size[1:]: got "
                        f"{tuple(constant_masks.shape[-2:])}, expected "
                        f"{self.img_size[1:]}."
                    )
            self.register_buffer(
                "constant_masks",
                constant_masks,
            )
            constant_dims = int(constant_masks.shape[0])
        else:
            self.register_buffer(
                "constant_masks",
                torch.empty(0),
            )
            constant_dims = 0

        surface_ch_in = (
            constant_dims
            + self.surface_ch
            + self.n_concatenated_states * self.surface_ch
        )
        level_ch_in = (
            self.level_ch
            + self.n_concatenated_states * self.level_ch
        )

        if torch.backends.mps.is_available():
            self.level_proj = Conv3dSimple(
                level_ch_in,
                self.emb_dim,
                kernel_size=self.patch_size,
                stride=self.patch_size,
            )
        else:
            self.level_proj = nn.Conv3d(
                level_ch_in,
                self.emb_dim,
                kernel_size=self.patch_size,
                stride=self.patch_size,
            )
        self.surface_proj = nn.Conv2d(
            surface_ch_in,
            self.emb_dim,
            kernel_size=self.patch_size[1:],
            stride=self.patch_size[1:],
        )

        level_pad = self.patch_size[0] - (
            self.img_size[0] % self.patch_size[0]
        )
        level_pads = (
            level_pad // 2,
            level_pad - level_pad // 2,
        )
        self.level_padder = nn.ZeroPad3d(
            (0, 0, 0, 0, *level_pads)
        )

        self.surface_deconv = nn.Conv2d(
            self.out_emb_dim,
            self.surface_ch * self.patch_size[-1] ** 2,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.level_deconv = nn.Conv2d(
            self.out_emb_dim // 2,
            self.level_ch * self.patch_size[-1] ** 2,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.pixelshuffle = nn.PixelShuffle(
            self.patch_size[-1]
        )
        ICNR_init(
            self.surface_deconv.weight,
            initializer=nn.init.kaiming_normal_,
            upscale_factor=self.patch_size[-1],
        )
        ICNR_init(
            self.level_deconv.weight,
            initializer=nn.init.kaiming_normal_,
            upscale_factor=self.patch_size[-1],
        )

    def encode(
            self,
            surface: torch.Tensor,
            level: torch.Tensor,
            prev_surface: Optional[torch.Tensor] = None,
            prev_level: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r'''Encode grouped weather states into latent tokens.'''
        batch_size = surface.shape[0]
        device = surface.device
        if (
            self.use_constant_masks
            and self.auto_move_to_device
            and self.constant_masks.device != device
        ):
            self.constant_masks = self.constant_masks.to(device)

        surface_in = surface.squeeze(-3)
        level_in = level

        if self.drop_last_latitude and surface_in.shape[-1] % 2:
            surface_in = surface_in[..., :-1]
            level_in = level_in[..., :-1]
        elif surface_in.shape[-2] % 2:
            surface_in = surface_in[..., :-1, :]
            level_in = level_in[..., :-1, :]

        if self.use_constant_masks:
            constant = self.constant_masks[:, 0].unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
                -1,
            )
            surface_in = torch.cat(
                [surface_in, constant], dim=1,
            )

        if prev_surface is not None and prev_level is not None:
            cond_surface = prev_surface.squeeze(-3)
            cond_level = prev_level
            if self.drop_last_latitude and cond_surface.shape[-1] % 2:
                cond_surface = cond_surface[..., :-1]
                cond_level = cond_level[..., :-1]
            elif cond_surface.shape[-2] % 2:
                cond_surface = cond_surface[..., :-1, :]
                cond_level = cond_level[..., :-1, :]
            surface_in = torch.cat(
                [surface_in, cond_surface],
                dim=1,
            )
            level_in = torch.cat(
                [level_in, cond_level],
                dim=1,
            )

        surface_emb = self.surface_proj(surface_in)
        level_emb = self.level_proj(
            self.level_padder(level_in)
        )
        return torch.cat(
            [surface_emb.unsqueeze(2), level_emb],
            dim=2,
        )

    def decode(
            self,
            x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Decode latent tokens back to grouped weather states.'''
        surface_tokens = x[:, :, 0]
        level_tokens = x[:, :, 1:]

        out_surface = self.surface_deconv(surface_tokens)
        out_surface = self.pixelshuffle(out_surface)
        out_surface = out_surface.unsqueeze(-3)

        level_tokens = level_tokens.reshape(
            level_tokens.shape[0],
            level_tokens.shape[1] // 2,
            2,
            *level_tokens.shape[2:],
        ).flatten(2, 3)[:, :, 1:]
        level_tokens = level_tokens.movedim(-3, 1).flatten(0, 1)

        out_level = self.level_deconv(level_tokens)
        out_level = self.pixelshuffle(out_level)
        out_level = out_level.reshape(
            -1,
            self.img_size[0],
            *out_level.shape[1:],
        ).movedim(1, -3)

        if self.final_interpolation:
            batch_size = out_surface.shape[0]
            out_level = F.interpolate(
                out_level.flatten(0, 1),
                size=self.img_size[1:],
                mode="bilinear",
            ).reshape(
                batch_size,
                self.level_ch,
                self.img_size[0],
                *self.img_size[1:],
            )
            out_surface = F.interpolate(
                out_surface.flatten(0, 1),
                size=self.img_size[1:],
                mode="bilinear",
            ).reshape(
                batch_size,
                self.surface_ch,
                1,
                *self.img_size[1:],
            )
        elif self.drop_last_latitude and self.img_size[-1] % 2:
            out_surface = torch.cat(
                [out_surface, out_surface[..., -1:]],
                dim=-1,
            )
            out_level = torch.cat(
                [out_level, out_level[..., -1:]],
                dim=-1,
            )
        elif self.img_size[1] % 2:
            out_surface = torch.cat(
                [out_surface, out_surface[..., -1:, :]],
                dim=-2,
            )
            out_level = torch.cat(
                [out_level, out_level[..., -1:, :]],
                dim=-2,
            )

        return out_surface.contiguous(), out_level.contiguous()


class ArchesWeatherCondBackbone(nn.Module):
    r'''Geoarches conditional backbone with local dependencies vendored.'''

    def __init__(
            self,
            tensor_size: Sequence[int] = (8, 32, 16),
            emb_dim: int = 192,
            cond_dim: int = 256,
            num_heads: Sequence[int] = (6, 12, 12, 6),
            window_size_stage1: Optional[Sequence[int]] = None,
            window_size_stage2: Optional[Sequence[int]] = None,
            window_size_stage3: Optional[Sequence[int]] = None,
            window_size_stage4: Optional[Sequence[int]] = None,
            use_shift: bool = False,
            droppath_coeff: float = 0.2,
            depth_multiplier: int = 2,
            dropout: float = 0.0,
            mlp_ratio: float = 4.0,
            use_skip: bool = True,
            first_interaction_layer: str = "linear",
            gradient_checkpointing: bool = False,
            mlp_layer: str = "mlp",
            spatial_pos_encoding: str = "earth_bias",
            rope_max_l: int = 7,
            rope_alpha: float = 1.0,
            raw_spatial_size: Optional[Sequence[int]] = None,
            coord_source_path: Optional[str] = None,
            drop_last_latitude: bool = False,
            axis_attn: bool = True,
            **kwargs,
    ) -> None:
        super().__init__()
        self.tensor_size = tuple(int(v) for v in tensor_size)
        self.emb_dim = int(emb_dim)
        self.cond_dim = int(cond_dim)
        self.num_heads = tuple(int(v) for v in num_heads)
        self.use_skip = bool(use_skip)
        self.first_interaction_layer = str(first_interaction_layer)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.mlp_layer = str(mlp_layer)
        self.spatial_pos_encoding = str(spatial_pos_encoding)
        self.rope_max_l = int(rope_max_l)
        self.rope_alpha = float(rope_alpha)
        self.drop_last_latitude = bool(drop_last_latitude)
        self.axis_attn = bool(axis_attn)

        drop_path = np.linspace(
            0.0,
            float(droppath_coeff) / int(depth_multiplier),
            8 * int(depth_multiplier),
        ).tolist()
        self.zdim = self.tensor_size[0]
        self.layer1_shape = self.tensor_size[1:]
        self.layer2_shape = (
            self.layer1_shape[0] // 2,
            self.layer1_shape[1] // 2,
        )

        if self.first_interaction_layer == "linear":
            self.interaction_layer = LinVert(
                in_features=self.emb_dim,
                zdim=self.zdim,
            )
        else:
            self.interaction_layer = nn.Identity()

        if window_size_stage1 is None:
            window_size_stage1 = (1, *self.layer1_shape)
        if window_size_stage2 is None:
            window_size_stage2 = (1, *self.layer2_shape)
        if window_size_stage3 is None:
            window_size_stage3 = (1, *self.layer2_shape)
        if window_size_stage4 is None:
            window_size_stage4 = (1, *self.layer1_shape)

        stage1_rope_mesh = None
        stage2_rope_mesh = None
        if self.spatial_pos_encoding == "spherical_rope":
            if coord_source_path is None:
                raise ValueError(
                    "coord_source_path must be provided when "
                    "spatial_pos_encoding='spherical_rope'."
                )
            resolved_raw_spatial_size = resolve_raw_spatial_size(
                raw_spatial_size=(
                    (32, 64) if raw_spatial_size is None
                    else tuple(int(v) for v in raw_spatial_size)
                ),
                coord_source_path=coord_source_path,
            )
            stage1_rope_mesh, stage2_rope_mesh = (
                build_stage_mesh_features(
                    raw_spatial_size=resolved_raw_spatial_size,
                    max_l=self.rope_max_l,
                    spatial_order="lon_lat",
                    coord_source_path=coord_source_path,
                    drop_last_latitude=self.drop_last_latitude,
                )
            )

        layer_args = dict(
            cond_dim=self.cond_dim,
            act_layer=nn.GELU,
            drop=float(dropout),
            mlp_layer=Mlp,
            mlp_ratio=float(mlp_ratio),
            use_shift=bool(use_shift),
            axis_attn=self.axis_attn,
        )
        if self.mlp_layer == "swiglu":
            layer_args["mlp_ratio"] = float(mlp_ratio) * 2.0 / 3.0
            layer_args["mlp_layer"] = SwiGLU

        self.layer1 = CondBasicLayer(
            dim=self.emb_dim,
            input_resolution=(self.zdim, *self.layer1_shape),
            depth=2 * int(depth_multiplier),
            num_heads=self.num_heads[0],
            window_size=window_size_stage1,
            drop_path=drop_path[:2 * int(depth_multiplier)],
            spatial_pos_encoding=self.spatial_pos_encoding,
            rope_mesh_features=stage1_rope_mesh,
            rope_alpha=self.rope_alpha,
            **layer_args,
            **kwargs,
        )
        self.downsample = DownSample(
            in_dim=self.emb_dim,
            input_resolution=(self.zdim, *self.layer1_shape),
            output_resolution=(self.zdim, *self.layer2_shape),
        )
        self.layer2 = CondBasicLayer(
            dim=self.emb_dim * 2,
            input_resolution=(self.zdim, *self.layer2_shape),
            depth=6 * int(depth_multiplier),
            num_heads=self.num_heads[1],
            window_size=window_size_stage2,
            drop_path=drop_path[2 * int(depth_multiplier):],
            spatial_pos_encoding=self.spatial_pos_encoding,
            rope_mesh_features=stage2_rope_mesh,
            rope_alpha=self.rope_alpha,
            **layer_args,
            **kwargs,
        )
        self.layer3 = CondBasicLayer(
            dim=self.emb_dim * 2,
            input_resolution=(self.zdim, *self.layer2_shape),
            depth=6 * int(depth_multiplier),
            num_heads=self.num_heads[2],
            window_size=window_size_stage3,
            drop_path=drop_path[2 * int(depth_multiplier):],
            spatial_pos_encoding=self.spatial_pos_encoding,
            rope_mesh_features=stage2_rope_mesh,
            rope_alpha=self.rope_alpha,
            **layer_args,
            **kwargs,
        )
        self.upsample = UpSample(
            self.emb_dim * 2,
            self.emb_dim,
            (self.zdim, *self.layer2_shape),
            (self.zdim, *self.layer1_shape),
        )
        out_dim = self.emb_dim if not self.use_skip else 2 * self.emb_dim
        self.layer4 = CondBasicLayer(
            dim=out_dim,
            input_resolution=(self.zdim, *self.layer1_shape),
            depth=2 * int(depth_multiplier),
            num_heads=self.num_heads[3],
            window_size=window_size_stage4,
            drop_path=drop_path[:2 * int(depth_multiplier)],
            spatial_pos_encoding=self.spatial_pos_encoding,
            rope_mesh_features=stage1_rope_mesh,
            rope_alpha=self.rope_alpha,
            **layer_args,
            **kwargs,
        )

    def forward(
            self,
            x: torch.Tensor,
            cond_emb: torch.Tensor,
            **kwargs,
    ) -> torch.Tensor:
        batch_size, channels, n_levels, n_lat, n_lon = x.shape
        x = x.reshape(
            batch_size,
            channels,
            -1,
        ).transpose(1, 2)
        x = self.interaction_layer(x)
        x = self.layer1(x, cond_emb)

        skip = x
        x = self.downsample(x)
        x = self.layer2(x, cond_emb)
        if self.gradient_checkpointing and self.training:
            x = gradient_checkpoint.checkpoint(
                self.layer3,
                x,
                cond_emb,
                use_reentrant=False,
            )
        else:
            x = self.layer3(x, cond_emb)
        x = self.upsample(x)
        if self.use_skip:
            x = torch.cat([x, skip], dim=-1)
        x = self.layer4(x, cond_emb)
        return x.transpose(1, 2).reshape(
            x.shape[0],
            -1,
            self.zdim,
            *self.layer1_shape,
        )


class GeoArchesDetNetwork(nn.Module):
    r'''End-to-end geoarches deterministic network with grouped I/O.'''

    def __init__(
            self,
            img_size: Sequence[int] = (13, 64, 32),
            tensor_size: Sequence[int] = (8, 32, 16),
            emb_dim: int = 192,
            out_emb_dim: Optional[int] = None,
            cond_dim: int = 256,
            num_heads: Sequence[int] = (6, 12, 12, 6),
            patch_size: Sequence[int] = (2, 2, 2),
            surface_ch: int = 4,
            level_ch: int = 6,
            n_concatenated_states: int = 0,
            final_interpolation: bool = False,
            use_constant_masks: bool = True,
            constant_masks_path: str = DEFAULT_CONSTANT_MASKS_PATH,
            window_size_stage1: Optional[Sequence[int]] = None,
            window_size_stage2: Optional[Sequence[int]] = None,
            window_size_stage3: Optional[Sequence[int]] = None,
            window_size_stage4: Optional[Sequence[int]] = None,
            use_shift: bool = False,
            droppath_coeff: float = 0.2,
            dropout: float = 0.0,
            depth_multiplier: int = 2,
            mlp_ratio: float = 4.0,
            use_skip: bool = True,
            first_interaction_layer: str = "linear",
            gradient_checkpointing: bool = False,
            mlp_layer: str = "swiglu",
            spatial_pos_encoding: str = "earth_bias",
            rope_max_l: int = 7,
            rope_alpha: float = 0.025,
            raw_spatial_size: Sequence[int] = (32, 64),
            coord_source_path: Optional[str] = None,
            drop_last_latitude: bool = False,
            axis_attn: bool = True,
    ) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.n_concatenated_states = int(
            n_concatenated_states
        )
        if out_emb_dim is None:
            out_emb_dim = (
                2 * int(emb_dim)
                if use_skip else int(emb_dim)
            )

        self.embedder = WeatherEncodeDecodeLayer(
            img_size=img_size,
            emb_dim=emb_dim,
            out_emb_dim=out_emb_dim,
            patch_size=patch_size,
            surface_ch=surface_ch,
            level_ch=level_ch,
            n_concatenated_states=n_concatenated_states,
            final_interpolation=final_interpolation,
            use_constant_masks=use_constant_masks,
            constant_masks_path=constant_masks_path,
            drop_last_latitude=drop_last_latitude,
        )
        self.backbone = ArchesWeatherCondBackbone(
            tensor_size=tensor_size,
            emb_dim=emb_dim,
            cond_dim=cond_dim,
            num_heads=num_heads,
            window_size_stage1=window_size_stage1,
            window_size_stage2=window_size_stage2,
            window_size_stage3=window_size_stage3,
            window_size_stage4=window_size_stage4,
            use_shift=use_shift,
            droppath_coeff=droppath_coeff,
            dropout=dropout,
            depth_multiplier=depth_multiplier,
            mlp_ratio=mlp_ratio,
            use_skip=use_skip,
            first_interaction_layer=first_interaction_layer,
            gradient_checkpointing=gradient_checkpointing,
            mlp_layer=mlp_layer,
            spatial_pos_encoding=spatial_pos_encoding,
            rope_max_l=rope_max_l,
            rope_alpha=rope_alpha,
            raw_spatial_size=raw_spatial_size,
            coord_source_path=coord_source_path,
            drop_last_latitude=drop_last_latitude,
            axis_attn=axis_attn,
        )

    def forward(
            self,
            surface: torch.Tensor,
            level: torch.Tensor,
            prev_surface: Optional[torch.Tensor] = None,
            prev_level: Optional[torch.Tensor] = None,
            cond_emb: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Predict the next grouped normalized weather state.'''
        if (
            (prev_surface is not None or prev_level is not None)
            and self.n_concatenated_states < 1
        ):
            raise ValueError(
                "Previous states were provided but "
                "n_concatenated_states < 1."
            )
        if cond_emb is None:
            cond_emb = surface.new_zeros(
                surface.shape[0],
                self.cond_dim,
            )
        latent = self.embedder.encode(
            surface=surface,
            level=level,
            prev_surface=prev_surface,
            prev_level=prev_level,
        )
        latent = self.backbone(
            latent,
            cond_emb=cond_emb,
        )
        return self.embedder.decode(latent)
