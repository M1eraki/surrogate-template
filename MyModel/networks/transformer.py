#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Tobias Sebastian Finn, tobias.finn@enpc.fr
#
#    Copyright (C) {2025}  {Tobias Sebastian Finn}

# System modules
import logging
from typing import Sequence, Tuple

# External modules
import torch
import torch.nn.functional as F
from einops import rearrange

import numpy as np
if not hasattr(np, "round_"):
    np.round_ = np.round
from scipy.special import sph_harm_y

# Fallback for flash attention
try:
    from flash_attn import flash_attn_func
    USE_FLASH_ATTN = True
except ImportError:
    USE_FLASH_ATTN = False
    flash_attn_func = None

from .geoarches_spherical_rope import (
    build_stage_mesh_features,
    resolve_raw_spatial_size,
)

main_logger = logging.getLogger(__name__)

__all__ = [
    "MixedPrecisionRMSNorm",
    "Transformer"
]

_COLATS = [
    3.04353538, 2.84740298, 2.65121971, 2.45496025,
    2.25861084, 2.06217142, 1.86565561, 1.66908873,
    1.47250392, 1.27593704, 1.07942123, 0.88298181,
    0.68663241, 0.49037295, 0.29418967, 0.09805727
]
_LONS = [
    0.04908739, 0.24543693, 0.44178647, 0.63813601, 0.83448555,
    1.03083509, 1.22718463, 1.42353417, 1.61988371, 1.81623325,
    2.01258279, 2.20893233, 2.40528188, 2.60163142, 2.79798096,
    2.9943305 , 3.19068004, 3.38702958, 3.58337912, 3.77972866,
    3.9760782 , 4.17242774, 4.36877728, 4.56512682, 4.76147637,
    4.95782591, 5.15417545, 5.35052499, 5.54687453, 5.74322407,
    5.93957361, 6.13592315
]


def real_spherical_harmonics(l, m, theta, phi):
    """
    Real-valued spherical harmonics.
    theta: colatitude [0, pi]
    phi: longitude [0, 2pi)
    """
    if m > 0:
        return np.sqrt(2) * (-1)**m * np.real(sph_harm_y(l, m, theta, phi))
    elif m < 0:
        return np.sqrt(2) * (-1)**m * np.imag(sph_harm_y(l, m, theta, phi))
    else:
        return np.real(sph_harm_y(l, 0, theta, phi))


def get_spherical_features(max_l: int = 7) -> torch.Tensor:
    """
    Get spherical mesh features based on colatitudes and longitudes.
    Args:
        max_l (int, optional): Bandwidth for spherical features.
            Defaults to 7.
    Returns:
        torch.Tensor: Spherical mesh features of shape (M, 2),
            where M is the number of mesh points.
    """
    lons2d, colats2d = np.meshgrid(_LONS, _COLATS, indexing="ij")
    lons2d = lons2d.flatten()
    colats2d = colats2d.flatten()

    features = []
    for l in range(max_l+1):
        for m in range(-l, l+1):
            Y_lm = real_spherical_harmonics(
                l, m, colats2d, lons2d
            )
            features.append(Y_lm)
    features = np.stack(features, axis=-1)
    features_norm = np.sqrt((features**2).mean(axis=0, keepdims=True))
    features = features / features_norm
    return torch.tensor(features, dtype=torch.float32)


class MixedPrecisionRMSNorm(torch.nn.Module):
    r'''RMSNorm that casts affine weights to the input dtype at runtime.

    Under Lightning ``bf16-mixed`` training, activations are often autocast
    to ``bfloat16`` while module parameters remain in ``float32``. PyTorch's
    fused RMSNorm path warns and falls back when these dtypes differ. This
    wrapper keeps checkpoint-compatible ``weight`` parameters, but matches the
    affine dtype to the current input tensor before calling ``F.rms_norm``.
    '''

    def __init__(
            self,
            normalized_shape: int | Tuple[int, ...],
            eps: float | None = None,
    ) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        else:
            normalized_shape = tuple(normalized_shape)
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = torch.nn.Parameter(
            torch.ones(self.normalized_shape, dtype=torch.float32)
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        weight = self.weight.to(
            device=in_tensor.device,
            dtype=in_tensor.dtype,
        )
        return F.rms_norm(
            in_tensor,
            self.normalized_shape,
            weight,
            self.eps,
        )


class SphericalRopeLayer(torch.nn.Module):
    r'''Apply spherical RoPE from precomputed mesh features.'''

    def __init__(
            self,
            n_features: int = 64,
            n_heads: int = 8,
            mesh_features: torch.Tensor | None = None,
            alpha: float = 1.0
    ) -> None:
        super().__init__()
        if mesh_features is None:
            raise ValueError(
                "mesh_features must be provided for spherical RoPE."
            )
        self.n_features = n_features
        self.n_heads = n_heads
        self.n_rope_features = self.n_features // self.n_heads
        self.n_mesh_features = int(mesh_features.shape[-1])
        self.alpha = alpha

        self.register_buffer(
            "mesh_features",
            mesh_features.float(),
        )
        self.weights = torch.nn.Parameter(
            torch.randn(
                n_heads,
                self.n_mesh_features,
                self.n_rope_features // 2,
            )
        )

    def _angles(
            self,
            mesh_features: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if mesh_features is None:
            mesh_features = self.mesh_features
        mesh_features = mesh_features.to(
            device=self.weights.device,
            dtype=self.weights.dtype,
        )
        angles = torch.einsum(
            "... t m, h m f -> ... t h f",
            mesh_features,
            self.weights,
        )
        angles = angles * self.alpha
        cos_angles = torch.cos(angles)
        sin_angles = torch.sin(angles)
        return cos_angles, sin_angles

    def _rotate_tensor(
            self,
            tensor: torch.Tensor,
            cos_angles: torch.Tensor,
            sin_angles: torch.Tensor
    ) -> torch.Tensor:
        """
        Applies rotation to the input tensor using provided cosine and sine angles.
        The input tensor is split into even and odd parts, which are then rotated
        and concatenated to produce the output.
        Arguments:
            tensor (torch.Tensor): Input tensor of shape (..., 2 * F),
                where F is the number of feature pairs.
            cos_angles (torch.Tensor): Cosine of rotation angles of shape (..., F).
            sin_angles (torch.Tensor): Sine of rotation angles of shape (..., F).
        Returns:
            torch.Tensor: Rotated tensor of the same shape as the input `tensor`.
        """
        d = tensor.shape[-1]
        if (d % 2) != 0:
            raise ValueError("Last dimension (head_dim) must be even for RoPE pairs.")

        # cast angles to match tensor dtype/device for safe arithmetic
        cos = cos_angles.to(dtype=tensor.dtype, device=tensor.device)
        sin = sin_angles.to(dtype=tensor.dtype, device=tensor.device)

        # split into interleaved pairs and rotate (x_even = x[..., 0::2], x_odd = x[..., 1::2])
        x_even = tensor[..., 0::2]
        x_odd = tensor[..., 1::2]
        r_even = x_even * cos - x_odd * sin
        r_odd = x_even * sin + x_odd * cos

        # interleave back to original ordering
        rotated = torch.stack([r_even, r_odd], dim=-1).reshape_as(tensor)
        return rotated

    def forward(
            self,
            features: torch.Tensor,
            mesh_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Applies a learned rotation to the input features using mesh
        features and learned weights. Computes rotation angles from mesh
        features and learned weights, scales the result by a learnable parameter
        alpha, and applies the resulting rotation to the input features. The
        input features are split into even and odd parts, which are then rotated
        and concatenated to produce the output.

        Arguments:
            features (torch.Tensor): Input feature tensor of shape (..., 2 * F),
                where F is the number of feature pairs.

        Returns:
            torch.Tensor: Rotated feature tensor of the same shape as the
                input `features`.
        """
        cos_angles, sin_angles = self._angles(mesh_features)
        while cos_angles.ndim < features.ndim:
            cos_angles = cos_angles.unsqueeze(0)
            sin_angles = sin_angles.unsqueeze(0)
        rotated_features = self._rotate_tensor(
            features,
            cos_angles,
            sin_angles
        )
        return rotated_features


def _normalize_window_size(
        window_size: Sequence[int] | None,
) -> tuple[int, int] | None:
    if window_size is None:
        return None
    values = tuple(int(v) for v in window_size)
    if len(values) == 3:
        values = values[1:]
    if len(values) != 2:
        raise ValueError(
            f"window_size must contain 2 spatial values, got {window_size}."
        )
    return values


def _partition_2d_windows(
        tensor: torch.Tensor,
        token_shape: tuple[int, int],
        window_size: tuple[int, int],
) -> torch.Tensor:
    batch_size, _, channels = tensor.shape
    lon_tokens, lat_tokens = token_shape
    win_lon, win_lat = window_size
    tensor = tensor.view(batch_size, lon_tokens, lat_tokens, channels)
    tensor = tensor.view(
        batch_size,
        lon_tokens // win_lon,
        win_lon,
        lat_tokens // win_lat,
        win_lat,
        channels,
    )
    return tensor.permute(0, 1, 3, 2, 4, 5).reshape(
        batch_size,
        -1,
        win_lon * win_lat,
        channels,
    )


def _reverse_2d_windows(
        windows: torch.Tensor,
        token_shape: tuple[int, int],
        window_size: tuple[int, int],
) -> torch.Tensor:
    batch_size = windows.shape[0]
    lon_tokens, lat_tokens = token_shape
    win_lon, win_lat = window_size
    channels = windows.shape[-1]
    windows = windows.view(
        batch_size,
        lon_tokens // win_lon,
        lat_tokens // win_lat,
        win_lon,
        win_lat,
        channels,
    )
    return windows.permute(0, 1, 3, 2, 4, 5).reshape(
        batch_size,
        lon_tokens * lat_tokens,
        channels,
    )


def self_attention(
        q_proj: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor
) -> torch.Tensor:
    """
    Self-attention function for flash attention, falling back to
    `scaled_dot_product_attention` if not available.
    """
    if USE_FLASH_ATTN:
        return flash_attn_func(
            q_proj.to(torch.bfloat16),
            k_proj.to(torch.bfloat16),
            v_proj.to(torch.bfloat16),
            dropout_p=0.,
            softmax_scale=None,
            causal=False
        ).to(q_proj)
    else:
        attn_out = F.scaled_dot_product_attention(
            q_proj.transpose(1, 2),
            k_proj.transpose(1, 2),
            v_proj.transpose(1, 2),
            attn_mask=None,
            dropout_p=0.,
            scale=None,
            is_causal=False
        )
        return attn_out.transpose(1, 2)


class SelfAttentionLayer(torch.nn.Module):
    def __init__(
            self,
            n_features: int = 512,
            n_heads: int = 8,
            mesh_features: torch.Tensor | None = None,
            token_shape: Sequence[int] | None = None,
            window_size: Sequence[int] | None = None,
            roll_type: int = 0,
            rope_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_features_head = int(n_features // n_heads)
        self.n_heads = n_heads
        self.token_shape = (
            None if token_shape is None
            else tuple(int(v) for v in token_shape)
        )
        self.window_size = _normalize_window_size(window_size)
        self.roll_type = int(roll_type)
        self.shift_size = (
            None if self.window_size is None
            else tuple(int(v) // 2 for v in self.window_size)
        )
        if self.window_size is not None and self.token_shape is None:
            raise ValueError(
                "token_shape must be provided when window_size is set."
            )
        if (
            self.window_size is not None
            and (
                self.token_shape[0] % self.window_size[0]
                or self.token_shape[1] % self.window_size[1]
            )
        ):
            raise ValueError(
                "token_shape must be divisible by window_size: got "
                f"token_shape={self.token_shape}, "
                f"window_size={self.window_size}."
            )

        self.qkv_layer = torch.nn.Linear(
            n_features,
            self.n_features_head * n_heads * 3,
            bias=False
        )
        self.q_norm = MixedPrecisionRMSNorm(self.n_features_head)
        self.k_norm = MixedPrecisionRMSNorm(self.n_features_head)
        self.rope_layer = SphericalRopeLayer(
            n_features=n_features,
            n_heads=n_heads,
            mesh_features=mesh_features,
            alpha=rope_alpha
        )
        if self.window_size is None:
            self.register_buffer(
                "rope_window_mesh_features",
                None,
                persistent=False,
            )
            self.register_buffer(
                "latitude_boundary_attn_mask",
                None,
                persistent=False,
            )
        else:
            self.register_buffer(
                "rope_window_mesh_features",
                self._build_window_mesh_features(mesh_features),
                persistent=False,
            )
            self.register_buffer(
                "latitude_boundary_attn_mask",
                (
                    self._build_latitude_boundary_attn_mask()
                    if self.roll_type > 0
                    else None
                ),
                persistent=False,
            )
        self.out_layer = torch.nn.Linear(
            n_features, n_features, bias=False
        )

    def _build_latitude_boundary_attn_mask(self) -> torch.Tensor:
        lon_tokens, lat_tokens = self.token_shape
        win_lon, win_lat = self.window_size
        _, shift_lat = self.shift_size
        n_windows = (
            lon_tokens // win_lon
        ) * (
            lat_tokens // win_lat
        )
        mask = torch.zeros(
            n_windows,
            win_lon * win_lat,
            win_lon * win_lat,
            dtype=torch.float32,
        )
        if shift_lat == 0 or win_lat >= lat_tokens:
            return mask

        lat_indices = torch.arange(lat_tokens, dtype=torch.long)
        lat_indices = lat_indices.view(1, lat_tokens).expand(
            lon_tokens,
            -1,
        )
        lat_indices = torch.roll(
            lat_indices,
            shifts=-shift_lat,
            dims=1,
        )
        lat_windows = _partition_2d_windows(
            lat_indices.reshape(
                1,
                lon_tokens * lat_tokens,
                1,
            ).float(),
            token_shape=self.token_shape,
            window_size=self.window_size,
        ).squeeze(0).squeeze(-1).long()
        lat_diff = (
            lat_windows[:, :, None]
            - lat_windows[:, None, :]
        ).abs()
        return mask.masked_fill(lat_diff > win_lat, float("-inf"))

    def _build_window_mesh_features(
            self,
            mesh_features: torch.Tensor | None,
    ) -> torch.Tensor:
        if mesh_features is None:
            raise ValueError(
                "mesh_features must be provided for windowed RoPE."
            )
        lon_tokens, lat_tokens = self.token_shape
        mesh = mesh_features.view(lon_tokens, lat_tokens, -1)
        if self.roll_type > 0:
            shift_lon, shift_lat = self.shift_size
            mesh = torch.roll(
                mesh,
                shifts=(-shift_lon, -shift_lat),
                dims=(0, 1),
            )
        win_lon, win_lat = self.window_size
        mesh = mesh.view(
            lon_tokens // win_lon,
            win_lon,
            lat_tokens // win_lat,
            win_lat,
            -1,
        )
        return mesh.permute(0, 2, 1, 3, 4).reshape(
            -1,
            win_lon * win_lat,
            mesh_features.shape[-1],
        )

    def _forward_windowed(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, _ = in_tensor.shape
        token_grid = in_tensor.view(
            batch_size,
            self.token_shape[0],
            self.token_shape[1],
            self.n_features,
        )
        if self.roll_type > 0:
            shift_lon, shift_lat = self.shift_size
            token_grid = torch.roll(
                token_grid,
                shifts=(-shift_lon, -shift_lat),
                dims=(1, 2),
            )
        token_tensor = token_grid.view(
            batch_size,
            self.token_shape[0] * self.token_shape[1],
            self.n_features,
        )
        windows = _partition_2d_windows(
            token_tensor,
            token_shape=self.token_shape,
            window_size=self.window_size,
        )
        n_windows = windows.shape[1]
        n_tokens = windows.shape[2]
        qkv_proj = self.qkv_layer(windows)
        qkv_proj = qkv_proj.view(
            batch_size,
            n_windows,
            n_tokens,
            3,
            self.n_heads,
            self.n_features_head,
        )
        q_proj, k_proj, v_proj = qkv_proj.unbind(dim=3)
        q_proj = self.rope_layer(
            self.q_norm(q_proj),
            mesh_features=self.rope_window_mesh_features,
        )
        k_proj = self.rope_layer(
            self.k_norm(k_proj),
            mesh_features=self.rope_window_mesh_features,
        )
        attn_mask = None
        if self.latitude_boundary_attn_mask is not None:
            attn_mask = self.latitude_boundary_attn_mask.to(
                device=q_proj.device,
                dtype=q_proj.dtype,
            )
            attn_mask = attn_mask.unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
                -1,
            ).reshape(
                batch_size * n_windows,
                1,
                n_tokens,
                n_tokens,
            )
        out = F.scaled_dot_product_attention(
            q_proj.permute(0, 1, 3, 2, 4).flatten(0, 1),
            k_proj.permute(0, 1, 3, 2, 4).flatten(0, 1),
            v_proj.permute(0, 1, 3, 2, 4).flatten(0, 1),
            attn_mask=attn_mask,
            dropout_p=0.0,
            scale=None,
            is_causal=False,
        )
        out = out.view(
            batch_size,
            n_windows,
            self.n_heads,
            n_tokens,
            self.n_features_head,
        ).permute(0, 1, 3, 2, 4).reshape(
            batch_size,
            n_windows,
            n_tokens,
            self.n_features,
        )
        out = _reverse_2d_windows(
            out,
            token_shape=self.token_shape,
            window_size=self.window_size,
        )
        out = out.view(
            batch_size,
            self.token_shape[0],
            self.token_shape[1],
            self.n_features,
        )
        if self.roll_type > 0:
            shift_lon, shift_lat = self.shift_size
            out = torch.roll(
                out,
                shifts=(shift_lon, shift_lat),
                dims=(1, 2),
            )
        return out.reshape(
            batch_size,
            self.token_shape[0] * self.token_shape[1],
            self.n_features,
        )

    def forward(
            self,
            in_tensor: torch.Tensor
    ) -> torch.Tensor:
        if self.window_size is not None:
            return self.out_layer(self._forward_windowed(in_tensor))

        B, T, _ = in_tensor.shape

        # Project layers
        qkv_proj = self.qkv_layer(in_tensor)
        qkv_proj = qkv_proj.view(B, T, 3, self.n_heads, self.n_features_head)
        q_proj, k_proj, v_proj = qkv_proj.unbind(dim=2)

        # QK normalization and apply RoPE
        q_proj = self.q_norm(q_proj)
        k_proj = self.k_norm(k_proj)

        # Apply spherical RoPE
        q_proj = self.rope_layer(q_proj)
        k_proj = self.rope_layer(k_proj)

        # Apply self attention
        out = self_attention(q_proj, k_proj, v_proj)
        out = out.reshape(B, T, -1)
        return self.out_layer(out)


class MLPLayer(torch.nn.Module):
    def __init__(
            self,
            n_features,
            mult: int = 1,
    ):
        super().__init__()
        self.hidden_features = n_features * mult
        self.in_layer = torch.nn.Linear(
            n_features, self.hidden_features*2, bias=False
        )
        self.activation = torch.nn.SiLU()
        self.out_layer = torch.nn.Linear(
            self.hidden_features, n_features, bias=False
        )

    def forward(self, in_tensor: torch.Tensor) -> torch.Tensor:
        branch, gate = self.in_layer(in_tensor).chunk(2, dim=-1)
        out_tensor = self.out_layer(
            branch * self.activation(gate)
        )
        return out_tensor


class TransformerBlock(torch.nn.Module):
    def __init__(
            self,
            n_features: int,
            n_heads: int = 8,
            n_embedding: int = 256,
            mult: int = 2,
            mesh_features: torch.Tensor | None = None,
            token_shape: Sequence[int] | None = None,
            window_size: Sequence[int] | None = None,
            roll_type: int = 0,
            rope_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_embedding = n_embedding
        self.mult = mult
        self.n_heads = n_heads
        
        self.gate_layer = torch.nn.Linear(
            n_embedding, n_features*2, bias=True
        )
        self.attn_norm = MixedPrecisionRMSNorm(n_features)
        self.attn = SelfAttentionLayer(
            n_features=n_features,
            n_heads=n_heads,
            mesh_features=mesh_features,
            token_shape=token_shape,
            window_size=window_size,
            roll_type=roll_type,
            rope_alpha=rope_alpha
        )
        self.ffn_norm = MixedPrecisionRMSNorm(n_features)
        self.ffn = MLPLayer(
            n_features=n_features,
            mult=mult
        )
        self.gamma_attn = torch.nn.Parameter(torch.zeros(n_features))
        self.gamma_ffn = torch.nn.Parameter(torch.zeros(n_features))

    def forward(
            self,
            in_tensor: torch.Tensor,
            embedding: torch.Tensor
    ) -> torch.Tensor:
        # Apply gating from embedding
        gate_tensor = self.gate_layer(embedding).unsqueeze(1)
        gate_attn, gate_ffn = gate_tensor.chunk(2, dim=-1)
        
        # Attention block
        attn_input = self.attn_norm(in_tensor) * gate_attn
        attn_output = self.attn(attn_input)
        out_tensor = in_tensor + self.gamma_attn * attn_output

        # Feed-forward block
        ffn_input = self.ffn_norm(out_tensor) * gate_ffn
        ffn_output = self.ffn(ffn_input)
        out_tensor = out_tensor + self.gamma_ffn * ffn_output

        return out_tensor


class Tokenizer(torch.nn.Module):
    def __init__(
            self,
            n_channels: int,
            n_features: int,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_features = n_features

        self.in_layer = torch.nn.Conv2d(
            n_channels + 1,
            n_features,
            kernel_size=2,
            stride=2,
            bias=False,
            padding=0
        )

    def forward(
            self,
            in_tensor: torch.Tensor
    ) -> torch.Tensor:
        in_with_bias = torch.cat(
            [in_tensor, torch.ones_like(in_tensor[:, :1, :, :])],
            dim=1
        )
        out_tensor = self.in_layer(in_with_bias)
        out_tensor = rearrange(
            out_tensor,
            "b c w h -> b (w h) c"
        )
        return out_tensor


class Head(torch.nn.Module):
    def __init__(
            self,
            n_features: int,
            n_output: int,
            n_embedding: int = 256,
            token_shape: Sequence[int] = (32, 16),
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_output = n_output
        self.map_w, self.map_h = tuple(int(v) for v in token_shape)

        self.gate_layer = torch.nn.Linear(n_embedding, n_features, bias=True)
        self.in_norm = MixedPrecisionRMSNorm(n_features)
        self.out_layer = torch.nn.Linear(
            n_features, n_output*4, bias=False
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        weights = torch.empty(self.n_output, self.n_features)
        # So that expected output variance = 1
        torch.nn.init.kaiming_normal_(weights, nonlinearity="linear")
        # Initialize as nearest neighbor interpolation
        weights = weights.repeat_interleave(4, dim=0)
        # Copy the weights to the output layer
        self.out_layer.weight.data.copy_(weights)

    def forward(
            self,
            in_tensor: torch.Tensor,
            embedding: torch.Tensor
    ) -> torch.Tensor:
        gate_tensor = self.gate_layer(embedding).unsqueeze(1)
        in_normed = self.in_norm(in_tensor) * gate_tensor
        out_tensor = self.out_layer(in_normed)
        out_tensor = rearrange(
            out_tensor,
            "b (w h) (c w2 h2) -> b c (w w2) (h h2)",
            h=self.map_h, w=self.map_w, h2=2, w2=2
        )
        return out_tensor
    

class RandomFourierEmbedding(torch.nn.Module):
    def __init__(self, n_output=256, n_features=256, wave_length=0.1):
        super().__init__()
        # Initialise random waves
        self.fourier_weights = torch.nn.Parameter(
            torch.randn(1, n_features//2), requires_grad=False
        )
        
        # Small MLP for combination of Fourier features
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(n_features, n_output),
            torch.nn.SELU(),
            torch.nn.Linear(n_output, n_output)
        )
        # Wave length of features
        self.wave_length = wave_length

    def forward(self, pseudo_time):
        # Extract features at wave length
        scaled_time = pseudo_time / self.wave_length
        # Extract random Fourier features
        features = scaled_time@self.fourier_weights
        features = torch.cat((
            features.sin(), features.cos()
        ), dim=1)
        # Apply small MLP to combine Fourier features
        return self.mlp(features)
    

class Transformer(torch.nn.Module):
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
            raw_spatial_size: Sequence[int] = (32, 64),
            coord_source_path: str | None = None,
            drop_last_latitude: bool = False,
            final_interpolation: bool = False,
            window_size: Sequence[int] | None = None,
            use_shift: bool = False,
    ) -> None:
        super().__init__()
        if coord_source_path is None:
            raise ValueError(
                "coord_source_path must be provided for SameArchTransformer "
                "spherical RoPE."
            )
        self.n_embedding = n_embedding
        self.raw_spatial_size = resolve_raw_spatial_size(
            raw_spatial_size=tuple(int(v) for v in raw_spatial_size),
            coord_source_path=coord_source_path,
        )
        raw_lat, raw_lon = self.raw_spatial_size
        self.drop_last_latitude = bool(drop_last_latitude)
        self.final_interpolation = bool(final_interpolation)
        effective_lat = (
            raw_lat - 1
            if self.drop_last_latitude and raw_lat % 2
            else raw_lat
        )
        self.token_shape = (
            raw_lon // 2,
            effective_lat // 2,
        )
        self.window_size = _normalize_window_size(window_size)
        self.use_shift = bool(use_shift)
        stage1_mesh, _ = build_stage_mesh_features(
            raw_spatial_size=self.raw_spatial_size,
            max_l=rope_max_l,
            spatial_order="lon_lat",
            coord_source_path=coord_source_path,
            drop_last_latitude=self.drop_last_latitude,
        )

        self.tokenizer = Tokenizer(
            n_channels=n_input,
            n_features=n_features,
        )
        self.blocks = torch.nn.ModuleList(
            [
                TransformerBlock(
                    n_features=n_features,
                    n_heads=n_heads,
                    n_embedding=n_embedding,
                    mult=mult,
                    mesh_features=stage1_mesh,
                    token_shape=self.token_shape,
                    window_size=self.window_size,
                    roll_type=(i % 2) if self.use_shift else 0,
                    rope_alpha=rope_alpha,
                )
                for i in range(n_blocks)
            ]
        )
        self.head = Head(
            n_features=n_features,
            n_output=n_output,
            n_embedding=n_embedding,
            token_shape=self.token_shape,
        )
        if use_time:
            # Define embedding
            self.embedding = RandomFourierEmbedding(
                n_embedding, n_features, wave_length
            )
        else:
            self.embedding = None

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: torch.Tensor = None
    ) -> torch.Tensor:
        target_spatial_size = in_tensor.shape[-2:]
        if self.drop_last_latitude and in_tensor.shape[-1] % 2:
            in_tensor = in_tensor[..., :-1]
        if self.embedding is not None and pseudo_time is not None:
            embedding = self.embedding(pseudo_time)
        else:
            embedding = torch.zeros(
                in_tensor.shape[0], self.n_embedding,
                device=in_tensor.device,
                dtype=in_tensor.dtype
            )
        out_tensor = self.tokenizer(in_tensor)
        for block in self.blocks:
            out_tensor = block(out_tensor, embedding)
        out_tensor = self.head(out_tensor, embedding)
        if (
            self.final_interpolation
            and out_tensor.shape[-2:] != target_spatial_size
        ):
            out_tensor = F.interpolate(
                out_tensor,
                size=target_spatial_size,
                mode="bilinear",
                align_corners=False,
            )
        return out_tensor


def get_net(
    n_input=7, n_output=7, n_blocks=8, n_features=512, n_heads=8,
    mult=2, rope_max_l=7, rope_alpha=0.025,
    use_time=False, n_embedding=256, wave_length=0.1,
    raw_spatial_size=(32, 64),
    coord_source_path=None,
    drop_last_latitude=False,
    final_interpolation=False,
    window_size=None,
    use_shift=False,
    device=None, dtype=torch.float32
):
    # More flexibility than with torch.nn.sequential
    transformer = Transformer(
        n_input=n_input, n_output=n_output, n_blocks=n_blocks,
        n_features=n_features, n_heads=n_heads,
        mult=mult, rope_max_l=rope_max_l, rope_alpha=rope_alpha,
        use_time=use_time, n_embedding=n_embedding,
        wave_length=wave_length, raw_spatial_size=raw_spatial_size,
        coord_source_path=coord_source_path,
        drop_last_latitude=drop_last_latitude,
        final_interpolation=final_interpolation,
        window_size=window_size,
        use_shift=use_shift,
    )
    if device is None:
        device = torch.device("cpu")
    transformer = transformer.to(device=device, dtype=dtype)
    return transformer
