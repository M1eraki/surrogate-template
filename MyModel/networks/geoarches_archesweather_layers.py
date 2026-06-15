#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Local archesweather layers vendored from geoarches.

This file removes optional third-party dependencies such as ``timm``
and ``axial_attention`` so the geoarches-style backbone can run inside
the current MyModel template.
'''

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from .geoarches_spherical_rope import SphericalRopeLayer


__all__ = [
    "CondBasicLayer",
    "Conv3dSimple",
    "DownSample",
    "ICNR_init",
    "LinVert",
    "Mlp",
    "UpSample",
]


def trunc_normal_(
        tensor: torch.Tensor,
        std: float = 0.02,
) -> torch.Tensor:
    r'''Apply truncated normal initialization.'''
    return nn.init.trunc_normal_(
        tensor,
        mean=0.0,
        std=std,
        a=-2.0 * std,
        b=2.0 * std,
    )


def drop_path(
        x: torch.Tensor,
        drop_prob: float = 0.0,
        training: bool = False,
) -> torch.Tensor:
    r'''Drop residual paths per sample.'''
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(
        shape,
        dtype=x.dtype,
        device=x.device,
    )
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    r'''Module wrapper for stochastic depth.'''

    def __init__(
            self,
            drop_prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(
            self,
            x: torch.Tensor,
    ) -> torch.Tensor:
        return drop_path(
            x,
            drop_prob=self.drop_prob,
            training=self.training,
        )


class SwiGLU(nn.Module):
    r'''Small local replacement for timm.layers.mlp.SwiGLU.'''

    def __init__(
            self,
            in_features: int,
            hidden_features: Optional[int] = None,
            out_features: Optional[int] = None,
            drop: float = 0.0,
            **kwargs,
    ) -> None:
        super().__init__()
        out_features = in_features if out_features is None else out_features
        hidden_features = (
            in_features if hidden_features is None
            else hidden_features
        )
        self.fc1 = nn.Linear(
            in_features,
            2 * hidden_features,
        )
        self.fc2 = nn.Linear(
            hidden_features,
            out_features,
        )
        self.drop = nn.Dropout(drop)

    def forward(
            self,
            x: torch.Tensor,
    ) -> torch.Tensor:
        value, gate = self.fc1(x).chunk(2, dim=-1)
        x = value * F.silu(gate)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def crop3d(
        x: torch.Tensor,
        resolution: Sequence[int],
) -> torch.Tensor:
    r'''Crop padded 3D tensors back to the requested resolution.'''
    _, _, pl_size, lat_size, lon_size = x.shape
    pl_pad = pl_size - int(resolution[0])
    lat_pad = lat_size - int(resolution[1])
    lon_pad = lon_size - int(resolution[2])

    front = pl_pad // 2
    back = pl_pad - front
    top = lat_pad // 2
    bottom = lat_pad - top
    left = lon_pad // 2
    right = lon_pad - left
    return x[
        :,
        :,
        front:pl_size - back,
        top:lat_size - bottom,
        left:lon_size - right,
    ]


def get_pad3d(
        input_resolution: Sequence[int],
        window_size: Sequence[int],
) -> tuple[int, int, int, int, int, int]:
    r'''Return symmetric padding so each dimension matches the window size.'''
    pl_size, lat_size, lon_size = (
        int(input_resolution[0]),
        int(input_resolution[1]),
        int(input_resolution[2]),
    )
    win_pl, win_lat, win_lon = (
        int(window_size[0]),
        int(window_size[1]),
        int(window_size[2]),
    )

    left = right = top = bottom = front = back = 0
    pl_remainder = pl_size % win_pl
    lat_remainder = lat_size % win_lat
    lon_remainder = lon_size % win_lon

    if pl_remainder:
        pl_pad = win_pl - pl_remainder
        front = pl_pad // 2
        back = pl_pad - front
    if lat_remainder:
        lat_pad = win_lat - lat_remainder
        top = lat_pad // 2
        bottom = lat_pad - top
    if lon_remainder:
        lon_pad = win_lon - lon_remainder
        left = lon_pad // 2
        right = lon_pad - left
    return left, right, top, bottom, front, back


def window_partition(
        x: torch.Tensor,
        window_size: Sequence[int],
) -> torch.Tensor:
    r'''Partition a `(B, Pl, Lat, Lon, C)` tensor into local windows.'''
    batch_size, pl_size, lat_size, lon_size, channels = x.shape
    win_pl, win_lat, win_lon = (
        int(window_size[0]),
        int(window_size[1]),
        int(window_size[2]),
    )
    x = x.view(
        batch_size,
        pl_size // win_pl,
        win_pl,
        lat_size // win_lat,
        win_lat,
        lon_size // win_lon,
        win_lon,
        channels,
    )
    return (
        x.permute(0, 5, 1, 3, 2, 4, 6, 7)
        .contiguous()
        .view(
            -1,
            (pl_size // win_pl) * (lat_size // win_lat),
            win_pl,
            win_lat,
            win_lon,
            channels,
        )
    )


def window_reverse(
        windows: torch.Tensor,
        window_size: Sequence[int],
        pl_size: int,
        lat_size: int,
        lon_size: int,
) -> torch.Tensor:
    r'''Undo :func:`window_partition`.'''
    win_pl, win_lat, win_lon = (
        int(window_size[0]),
        int(window_size[1]),
        int(window_size[2]),
    )
    batch_size = int(
        windows.shape[0] / (lon_size / win_lon)
    )
    x = windows.view(
        batch_size,
        lon_size // win_lon,
        pl_size // win_pl,
        lat_size // win_lat,
        win_pl,
        win_lat,
        win_lon,
        -1,
    )
    return (
        x.permute(0, 2, 4, 3, 5, 1, 6, 7)
        .contiguous()
        .view(batch_size, pl_size, lat_size, lon_size, -1)
    )


def get_earth_position_index(
        window_size: Sequence[int],
) -> torch.Tensor:
    r'''Build the reusable earth-bias position index.'''
    win_pl, win_lat, win_lon = (
        int(window_size[0]),
        int(window_size[1]),
        int(window_size[2]),
    )
    coords_zi = torch.arange(win_pl)
    coords_zj = -torch.arange(win_pl) * win_pl
    coords_hi = torch.arange(win_lat)
    coords_hj = -torch.arange(win_lat) * win_lat
    coords_w = torch.arange(win_lon)

    coords_1 = torch.stack(
        torch.meshgrid(
            [coords_zi, coords_hi, coords_w],
            indexing="ij",
        )
    )
    coords_2 = torch.stack(
        torch.meshgrid(
            [coords_zj, coords_hj, coords_w],
            indexing="ij",
        )
    )
    coords_flatten_1 = torch.flatten(coords_1, 1)
    coords_flatten_2 = torch.flatten(coords_2, 1)
    coords = (
        coords_flatten_1[:, :, None]
        - coords_flatten_2[:, None, :]
    )
    coords = coords.permute(1, 2, 0).contiguous()
    coords[:, :, 2] += win_lon - 1
    coords[:, :, 1] *= 2 * win_lon - 1
    coords[:, :, 0] *= (2 * win_lon - 1) * win_lat * win_lat
    return coords.sum(-1)


class Conv3dSimple(nn.Module):
    r'''MPS-friendly 3D convolution fallback from geoarches.'''

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: Sequence[int],
            stride: Sequence[int],
    ) -> None:
        super().__init__()
        self.kernel_size = tuple(int(v) for v in kernel_size)
        self.stride = tuple(int(v) for v in stride)
        if self.stride != self.kernel_size:
            raise ValueError(
                "Conv3dSimple expects stride == kernel_size."
            )
        scale = (
            in_channels
            * self.kernel_size[0]
            * self.kernel_size[1]
            * self.kernel_size[2]
        ) ** -0.5 / 2.0
        self.weight = nn.Parameter(
            torch.randn(
                out_channels,
                in_channels,
                *self.kernel_size,
            ) * scale
        )
        self.bias = nn.Parameter(
            torch.randn(out_channels) * scale
        )

    def forward(
            self,
            x: torch.Tensor,
    ) -> torch.Tensor:
        x = x.view(
            x.shape[0],
            x.shape[1],
            x.shape[2] // self.kernel_size[0],
            self.kernel_size[0],
            x.shape[3] // self.kernel_size[1],
            self.kernel_size[1],
            x.shape[4] // self.kernel_size[2],
            self.kernel_size[2],
        )
        x = x.permute(
            0, 2, 4, 6, 3, 5, 7, 1,
        )[..., None]
        x = (
            x * self.weight.permute(2, 3, 4, 1, 0)
        ).sum(dim=(-5, -4, -3, -2))
        x = x + self.bias
        return x.movedim(-1, 1)


def ICNR_init(
        tensor: torch.Tensor,
        initializer,
        upscale_factor: int = 2,
        *args,
        **kwargs,
) -> None:
    r'''Initialize sub-pixel convolution kernels with ICNR.'''
    upscale_factor = int(upscale_factor)
    upscale_factor_squared = upscale_factor * upscale_factor
    if tensor.shape[0] % upscale_factor_squared != 0:
        raise ValueError(
            "Tensor first dimension must be divisible by "
            "upscale_factor**2."
        )
    sub_kernel = torch.empty(
        tensor.shape[0] // upscale_factor_squared,
        *tensor.shape[1:],
        device=tensor.device,
        dtype=tensor.dtype,
    )
    sub_kernel = initializer(
        sub_kernel,
        *args,
        **kwargs,
    )
    new_tensor = sub_kernel.repeat_interleave(
        upscale_factor_squared, dim=0,
    )
    tensor.data.copy_(new_tensor)


class UpSample(nn.Module):
    r'''Spatial up-sampling block from Pangu/geoarches.'''

    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            input_resolution: Sequence[int],
            output_resolution: Sequence[int],
    ) -> None:
        super().__init__()
        self.linear1 = nn.Linear(
            in_dim,
            out_dim * 4,
            bias=False,
        )
        self.linear2 = nn.Linear(
            out_dim,
            out_dim,
            bias=False,
        )
        self.norm = nn.LayerNorm(out_dim)
        self.input_resolution = tuple(
            int(v) for v in input_resolution
        )
        self.output_resolution = tuple(
            int(v) for v in output_resolution
        )

    def forward(
            self,
            x: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, channels = x.shape
        in_pl, in_lat, in_lon = self.input_resolution
        out_pl, out_lat, out_lon = self.output_resolution

        x = self.linear1(x)
        x = x.reshape(
            batch_size,
            in_pl,
            in_lat,
            in_lon,
            2,
            2,
            channels // 2,
        ).permute(0, 1, 2, 4, 3, 5, 6)
        x = x.reshape(
            batch_size,
            in_pl,
            in_lat * 2,
            in_lon * 2,
            -1,
        )
        if in_pl != out_pl:
            raise ValueError(
                "Pressure dimension should stay unchanged."
            )

        pad_h = in_lat * 2 - out_lat
        pad_w = in_lon * 2 - out_lon
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        x = x[
            :,
            :out_pl,
            pad_top:2 * in_lat - pad_bottom,
            pad_left:2 * in_lon - pad_right,
            :,
        ]
        x = x.reshape(
            batch_size,
            x.shape[1] * x.shape[2] * x.shape[3],
            x.shape[4],
        )
        x = self.norm(x)
        return self.linear2(x)


class DownSample(nn.Module):
    r'''Spatial down-sampling block from Pangu/geoarches.'''

    def __init__(
            self,
            in_dim: int,
            input_resolution: Sequence[int],
            output_resolution: Sequence[int],
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(
            in_dim * 4,
            in_dim * 2,
            bias=False,
        )
        self.norm = nn.LayerNorm(4 * in_dim)
        self.input_resolution = tuple(
            int(v) for v in input_resolution
        )
        self.output_resolution = tuple(
            int(v) for v in output_resolution
        )

        in_pl, in_lat, in_lon = self.input_resolution
        out_pl, out_lat, out_lon = self.output_resolution
        if in_pl != out_pl:
            raise ValueError(
                "Pressure dimension should stay unchanged."
            )
        h_pad = out_lat * 2 - in_lat
        w_pad = out_lon * 2 - in_lon
        pad_top = h_pad // 2
        pad_bottom = h_pad - pad_top
        pad_left = w_pad // 2
        pad_right = w_pad - pad_left
        self.pad = nn.ZeroPad3d(
            (pad_left, pad_right, pad_top, pad_bottom, 0, 0)
        )

    def forward(
            self,
            x: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, channels = x.shape
        in_pl, in_lat, in_lon = self.input_resolution
        out_pl, out_lat, out_lon = self.output_resolution
        x = x.reshape(
            batch_size, in_pl, in_lat, in_lon, channels,
        )
        x = self.pad(
            x.permute(0, 4, 1, 2, 3)
        ).permute(0, 2, 3, 4, 1)
        x = x.reshape(
            batch_size,
            in_pl,
            out_lat,
            2,
            out_lon,
            2,
            channels,
        ).permute(0, 1, 2, 4, 3, 5, 6)
        x = x.reshape(
            batch_size,
            out_pl * out_lat * out_lon,
            4 * channels,
        )
        x = self.norm(x)
        return self.linear(x)


class Mlp(nn.Module):
    r'''Standard transformer MLP block.'''

    def __init__(
            self,
            in_features: int,
            hidden_features: Optional[int] = None,
            out_features: Optional[int] = None,
            act_layer=nn.GELU,
            drop: float = 0.0,
            **kwargs,
    ) -> None:
        super().__init__()
        out_features = in_features if out_features is None else out_features
        hidden_features = (
            in_features if hidden_features is None
            else hidden_features
        )
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(
            self,
            x: torch.Tensor,
    ) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class EarthAttention3D(nn.Module):
    r'''3D window attention with earth-bias or spherical rope encoding.'''

    def __init__(
            self,
            dim: int,
            input_resolution: Sequence[int],
            window_size: Sequence[int],
            num_heads: int,
            qkv_bias: bool = True,
            qk_scale: Optional[float] = None,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0,
            spatial_pos_encoding: str = "earth_bias",
            rope_mesh_features: Optional[torch.Tensor] = None,
            rope_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.window_size = tuple(
            int(v) for v in window_size
        )
        self.num_heads = int(num_heads)
        head_dim = self.dim // self.num_heads
        self.scale = (
            head_dim ** -0.5
            if qk_scale is None else float(qk_scale)
        )
        self.spatial_pos_encoding = str(spatial_pos_encoding)
        self.type_of_windows = (
            int(input_resolution[0]) // self.window_size[0]
        ) * (
            int(input_resolution[1]) // self.window_size[1]
        )

        if self.spatial_pos_encoding == "earth_bias":
            table_size = (
                (self.window_size[0] ** 2)
                * (self.window_size[1] ** 2)
                * (self.window_size[2] * 2 - 1)
            )
            self.earth_position_bias_table = nn.Parameter(
                torch.zeros(
                    table_size,
                    self.type_of_windows,
                    self.num_heads,
                )
            )
            earth_position_index = get_earth_position_index(
                self.window_size,
            )
            self.register_buffer(
                "earth_position_index",
                earth_position_index,
            )
            trunc_normal_(
                self.earth_position_bias_table,
                std=0.02,
            )
        elif self.spatial_pos_encoding == "spherical_rope":
            if rope_mesh_features is None:
                raise ValueError(
                    "rope_mesh_features must be provided for "
                    "spherical_rope."
                )
            self.rope = SphericalRopeLayer(
                head_dim=head_dim,
                n_heads=self.num_heads,
                mesh_features=rope_mesh_features,
                alpha=rope_alpha,
            )
        elif self.spatial_pos_encoding != "none":
            raise ValueError(
                f"Unknown spatial_pos_encoding="
                f"{self.spatial_pos_encoding!r}."
            )

        self.qkv = nn.Linear(
            self.dim,
            self.dim * 3,
            bias=qkv_bias,
        )
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.dim, self.dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(
            self,
            x: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            rope_mesh_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_windows, n_windows, n_tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch_windows,
            n_windows,
            n_tokens,
            3,
            self.num_heads,
            channels // self.num_heads,
        ).permute(3, 0, 4, 1, 2, 5)
        query, key, value = qkv[0], qkv[1], qkv[2]

        if self.spatial_pos_encoding == "spherical_rope":
            query = self.rope(
                query,
                mesh_features=rope_mesh_features,
            )
            key = self.rope(
                key,
                mesh_features=rope_mesh_features,
            )

        query = query * self.scale
        attn = query @ key.transpose(-2, -1)

        if self.spatial_pos_encoding == "earth_bias":
            earth_position_bias = self.earth_position_bias_table[
                self.earth_position_index.view(-1)
            ].view(
                n_tokens,
                n_tokens,
                self.type_of_windows,
                -1,
            ).permute(3, 2, 0, 1).contiguous()
            attn = attn + earth_position_bias.unsqueeze(0)

        if mask is not None:
            n_lon = int(mask.shape[0])
            attn = attn.view(
                batch_windows // n_lon,
                n_lon,
                self.num_heads,
                n_windows,
                n_tokens,
                n_tokens,
            ) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(
                -1,
                self.num_heads,
                n_windows,
                n_tokens,
                n_tokens,
            )

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (
            attn @ value
        ).permute(0, 2, 3, 1, 4).reshape(
            batch_windows,
            n_windows,
            n_tokens,
            channels,
        )
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class EarthSpecificBlock(nn.Module):
    r'''3D transformer block with optional conditional AdaLN.'''

    def __init__(
            self,
            dim: int,
            input_resolution: Sequence[int],
            num_heads: int,
            window_size: Optional[Sequence[int]] = None,
            shift_size: Optional[Sequence[int]] = None,
            mlp_ratio: float = 4.0,
            qkv_bias: bool = True,
            qk_scale: Optional[float] = None,
            drop: float = 0.0,
            attn_drop: float = 0.0,
            drop_path: float = 0.0,
            axis_attn: bool = False,
            roll_type: int = 0,
            act_layer=nn.GELU,
            mlp_layer=Mlp,
            norm_layer=nn.LayerNorm,
            spatial_pos_encoding: str = "earth_bias",
            rope_mesh_features: Optional[torch.Tensor] = None,
            rope_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        window_size = (
            (2, 6, 12)
            if window_size is None else window_size
        )
        window_size = tuple(int(v) for v in window_size)
        shift_size = (
            tuple(int(v) // 2 for v in window_size)
            if shift_size is None else shift_size
        )
        self.dim = int(dim)
        self.input_resolution = tuple(
            int(v) for v in input_resolution
        )
        self.num_heads = int(num_heads)
        self.window_size = window_size
        self.shift_size = tuple(int(v) for v in shift_size)
        self.mlp_ratio = float(mlp_ratio)
        self.roll_type = int(roll_type)

        self.norm1 = norm_layer(self.dim)
        padding = get_pad3d(
            self.input_resolution,
            self.window_size,
        )
        self.pad = nn.ZeroPad3d(padding)

        pad_resolution = list(self.input_resolution)
        pad_resolution[0] += padding[-1] + padding[-2]
        pad_resolution[1] += padding[2] + padding[3]
        pad_resolution[2] += padding[0] + padding[1]

        self.attn = EarthAttention3D(
            dim=self.dim,
            input_resolution=pad_resolution,
            window_size=self.window_size,
            num_heads=self.num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            spatial_pos_encoding=spatial_pos_encoding,
            rope_mesh_features=rope_mesh_features,
            rope_alpha=rope_alpha,
        )

        self.drop_path = (
            DropPath(drop_path)
            if drop_path > 0.0 else nn.Identity()
        )
        self.norm2 = norm_layer(self.dim)
        mlp_hidden_dim = int(self.dim * self.mlp_ratio)
        self.mlp = mlp_layer(
            in_features=self.dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        shift_pl, shift_lat, shift_lon = self.shift_size
        self.roll = self.roll_type > 0
        self.register_buffer("attn_mask", None)
        if spatial_pos_encoding == "spherical_rope":
            self.register_buffer(
                "rope_window_mesh_features",
                self._build_rope_window_mesh_features(
                    rope_mesh_features,
                ),
                persistent=False,
            )
        else:
            self.register_buffer(
                "rope_window_mesh_features",
                None,
                persistent=False,
            )

        if axis_attn:
            try:
                from axial_attention import (  # type: ignore
                    AxialAttention,
                    AxialPositionalEmbedding,
                )
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "axis_attn=True requires the 'axial-attention' "
                    "package, matching original geoarches behavior. "
                    "Install it in the MyModel env with: "
                    "'pip install axial-attention==0.6.1'."
                ) from exc

            self.axis_pos = AxialPositionalEmbedding(
                dim=self.dim,
                shape=(self.input_resolution[0],),
                emb_dim_index=-1,
            )
            self.axis_attn = AxialAttention(
                dim=self.dim,
                dim_index=-1,
                heads=8,
                num_dimensions=1,
                sum_axial_out=True,
            )

    def _build_rope_window_mesh_features(
            self,
            rope_mesh_features: Optional[torch.Tensor],
    ) -> torch.Tensor:
        r'''Partition full-stage RoPE mesh features into local windows.'''
        if rope_mesh_features is None:
            raise ValueError(
                "rope_mesh_features must be provided for spherical_rope."
            )
        pl_size, lat_size, lon_size = self.input_resolution
        expected_tokens = lat_size * lon_size
        if rope_mesh_features.shape[0] != expected_tokens:
            raise ValueError(
                "Stage RoPE mesh size does not match input_resolution: "
                f"got {rope_mesh_features.shape[0]}, expected "
                f"{expected_tokens}."
            )
        mesh = rope_mesh_features.view(
            lat_size,
            lon_size,
            -1,
        )
        mesh = mesh.unsqueeze(0).expand(
            pl_size,
            -1,
            -1,
            -1,
        ).unsqueeze(0)
        mesh = self.pad(
            mesh.permute(0, 4, 1, 2, 3),
        ).permute(0, 2, 3, 4, 1)
        if self.roll:
            shift_pl, shift_lat, shift_lon = self.shift_size
            mesh = torch.roll(
                mesh,
                shifts=(-shift_pl, -shift_lat, -shift_lon),
                dims=(1, 2, 3),
            )
        mesh_windows = window_partition(
            mesh,
            self.window_size,
        )
        win_pl, win_lat, win_lon = self.window_size
        return mesh_windows.view(
            mesh_windows.shape[0],
            mesh_windows.shape[1],
            win_pl * win_lat * win_lon,
            -1,
        )

    def forward(
            self,
            x: torch.Tensor,
            c: Optional[torch.Tensor] = None,
            dt: float | torch.Tensor = 1.0,
    ) -> torch.Tensor:
        pl_size, lat_size, lon_size = self.input_resolution
        batch_size, sequence_length, channels = x.shape
        if sequence_length != pl_size * lat_size * lon_size:
            raise ValueError(
                "Input feature has wrong size: expected "
                f"{pl_size * lat_size * lon_size}, got "
                f"{sequence_length}."
            )

        shortcut = x
        x = self.norm1(x)
        if c is not None:
            (
                shift_msa,
                scale_msa,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = c.chunk(6, dim=1)
            x = x * (1 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        else:
            gate_msa = gate_mlp = shift_mlp = scale_mlp = None

        x = x.view(batch_size, pl_size, lat_size, lon_size, channels)
        x = self.pad(
            x.permute(0, 4, 1, 2, 3)
        ).permute(0, 2, 3, 4, 1)
        _, pl_pad, lat_pad, lon_pad, _ = x.shape

        shift_pl, shift_lat, shift_lon = self.shift_size
        if self.roll:
            shifted_x = torch.roll(
                x,
                shifts=(-shift_pl, -shift_lat, -shift_lon),
                dims=(1, 2, 3),
            )
        else:
            shifted_x = x
        x_windows = window_partition(
            shifted_x,
            self.window_size,
        )
        win_pl, win_lat, win_lon = self.window_size
        x_windows = x_windows.view(
            x_windows.shape[0],
            x_windows.shape[1],
            win_pl * win_lat * win_lon,
            channels,
        )
        attn_windows = self.attn(
            x_windows,
            mask=self.attn_mask,
            rope_mesh_features=self.rope_window_mesh_features,
        )
        attn_windows = attn_windows.view(
            attn_windows.shape[0],
            attn_windows.shape[1],
            win_pl,
            win_lat,
            win_lon,
            channels,
        )

        shifted_x = window_reverse(
            attn_windows,
            self.window_size,
            pl_pad,
            lat_pad,
            lon_pad,
        )
        if self.roll:
            x = torch.roll(
                shifted_x,
                shifts=(shift_pl, shift_lat, shift_lon),
                dims=(1, 2, 3),
            )
        else:
            x = shifted_x

        x = crop3d(
            x.permute(0, 4, 1, 2, 3),
            self.input_resolution,
        ).permute(0, 2, 3, 4, 1)
        x = x.reshape(batch_size, sequence_length, channels)

        if hasattr(self, "axis_attn"):
            x2 = x.reshape(
                batch_size,
                pl_size,
                lat_size * lon_size,
                channels,
            ).movedim(2, 1).flatten(0, 1)
            x2 = self.axis_pos(x2)
            x2 = self.axis_attn(x2)
            x2 = x2.reshape(
                batch_size,
                lat_size * lon_size,
                pl_size,
                channels,
            ).movedim(1, 2).flatten(1, 2)
        else:
            x2 = None

        if isinstance(dt, torch.Tensor):
            dt = dt[:, :, None]

        if c is None:
            x = shortcut + dt * self.drop_path(x)
            if x2 is not None:
                x = x + dt * self.drop_path(x2)
            x = x + dt * self.drop_path(
                self.mlp(self.norm2(x))
            )
            return x

        if x2 is not None:
            x = x + dt * self.drop_path(x2)
        x = shortcut + gate_msa[:, None, :] * self.drop_path(x)
        mlp_input = (
            self.norm2(x) * (1 + scale_mlp[:, None, :])
            + shift_mlp[:, None, :]
        )
        x = x + self.drop_path(
            gate_mlp[:, None, :] * self.mlp(mlp_input)
        )
        return x


class BasicLayer(nn.Module):
    r'''A basic 3D transformer stage.'''

    def __init__(
            self,
            dim: int,
            input_resolution: Sequence[int],
            depth: int,
            num_heads: int,
            window_size: Sequence[int],
            mlp_ratio: float = 4.0,
            qkv_bias: bool = True,
            qk_scale: Optional[float] = None,
            drop: float = 0.0,
            attn_drop: float = 0.0,
            drop_path: float | list[float] = 0.0,
            use_shift: bool = True,
            act_layer=nn.GELU,
            norm_layer=nn.LayerNorm,
            mlp_layer=Mlp,
            **kwargs,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            EarthSpecificBlock(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=None,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=(
                    drop_path[i]
                    if isinstance(drop_path, list)
                    else drop_path
                ),
                roll_type=(i % 2) if use_shift else 0,
                act_layer=act_layer,
                mlp_layer=mlp_layer,
                norm_layer=norm_layer,
                **kwargs,
            )
            for i in range(int(depth))
        ])

    def forward(
            self,
            x: torch.Tensor,
            *args,
            **kwargs,
    ) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, *args, **kwargs)
        return x


class CondBasicLayer(BasicLayer):
    r'''Conditional basic layer using AdaLN modulation.'''

    def __init__(
            self,
            *args,
            dim: int = 192,
            cond_dim: int = 32,
            **kwargs,
    ) -> None:
        super().__init__(*args, dim=dim, **kwargs)
        self.cond_dim = int(cond_dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.cond_dim, 6 * dim, bias=True),
        )
        nn.init.constant_(
            self.adaLN_modulation[-1].weight, 0.0,
        )
        nn.init.constant_(
            self.adaLN_modulation[-1].bias, 0.0,
        )

    def forward(
            self,
            x: torch.Tensor,
            cond_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if cond_emb is None:
            cond_emb = x.new_zeros(
                x.shape[0], self.cond_dim,
            )
        c = self.adaLN_modulation(cond_emb)
        return super().forward(x, c)


class LinVert(nn.Module):
    r'''Column interaction layer used before the first transformer stage.'''

    def __init__(
            self,
            in_features: int,
            zdim: int = 8,
            drop: float = 0.0,
            **kwargs,
    ) -> None:
        super().__init__()
        self.zdim = int(zdim)
        self.fc1 = nn.Linear(
            self.zdim * in_features,
            self.zdim * in_features,
        )

    def forward(
            self,
            x: torch.Tensor,
    ) -> torch.Tensor:
        shortcut = x
        x2 = shortcut.reshape(
            shortcut.shape[0],
            self.zdim,
            -1,
            shortcut.shape[-1],
        ).movedim(1, -2).flatten(-2, -1)
        x2 = self.fc1(x2)
        x2 = x2.reshape(
            x2.shape[0],
            -1,
            self.zdim,
            shortcut.shape[-1],
        ).movedim(-2, 1).flatten(1, 2)
        return shortcut + x2
