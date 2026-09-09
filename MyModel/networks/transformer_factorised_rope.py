#!/bin/env python
# -*- coding: utf-8 -*-

r'''Transformer building blocks for pure Factorised RoPE.'''

from __future__ import annotations

import math
from typing import Sequence

import torch


TOKEN_GRID_SHAPE = (32, 16)


def _validate_token_grid_shape(
        token_grid_shape: Sequence[int],
) -> tuple[int, int]:
    normalized = tuple(int(value) for value in token_grid_shape)
    if len(normalized) != 2 or any(value <= 0 for value in normalized):
        raise ValueError(
            "token_grid_shape must contain two positive values, "
            f"got {normalized}."
        )
    return normalized


class FactorisedRopeLayer(torch.nn.Module):
    r'''Apply zonal/meridional rotations and latitude-dependent gains.'''

    def __init__(
            self,
            n_features: int,
            n_heads: int,
            token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
            n_zonal_pairs: int = 32,
            n_meridional_pairs: int = 32,
            longitude_max_wavenumber: int = 16,
            meridional_max_wavenumber: int = 16,
            latitude_gain_normalize: bool = True,
            gain_epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if n_heads <= 0 or n_features % n_heads != 0:
            raise ValueError(
                "n_features must be divisible by a positive n_heads."
            )
        self.n_features = int(n_features)
        self.n_heads = int(n_heads)
        self.head_features = self.n_features // self.n_heads
        if self.head_features % 2 != 0:
            raise ValueError("The attention head dimension must be even.")

        self.n_pairs = self.head_features // 2
        self.n_zonal_pairs = int(n_zonal_pairs)
        self.n_meridional_pairs = int(n_meridional_pairs)
        if self.n_zonal_pairs <= 0 or self.n_meridional_pairs <= 0:
            raise ValueError("Both rotary pair counts must be positive.")
        if self.n_zonal_pairs + self.n_meridional_pairs != self.n_pairs:
            raise ValueError(
                "n_zonal_pairs and n_meridional_pairs must sum to "
                f"head_dim/2={self.n_pairs}."
            )

        self.n_longitude, self.n_latitude = _validate_token_grid_shape(
            token_grid_shape
        )
        longitude_nyquist = self.n_longitude // 2
        if (
                longitude_max_wavenumber <= 0
                or longitude_max_wavenumber > longitude_nyquist
        ):
            raise ValueError(
                "longitude_max_wavenumber must be positive and cannot "
                f"exceed the longitude Nyquist limit {longitude_nyquist}."
            )
        if meridional_max_wavenumber <= 0:
            raise ValueError("meridional_max_wavenumber must be positive.")
        if gain_epsilon <= 0:
            raise ValueError("gain_epsilon must be positive.")
        self.latitude_gain_normalize = bool(latitude_gain_normalize)
        self.gain_epsilon = float(gain_epsilon)

        zonal_wavenumbers = (
            torch.arange(self.n_zonal_pairs, dtype=torch.float32)
            .remainder(int(longitude_max_wavenumber))
            .add(1)
        )
        meridional_wavenumbers = (
            torch.arange(self.n_meridional_pairs, dtype=torch.float32)
            .remainder(int(meridional_max_wavenumber))
            .add(1)
        )
        longitude = (
            2.0
            * math.pi
            * torch.arange(self.n_longitude, dtype=torch.float32)
            / self.n_longitude
        )
        latitude = (
            -0.5 * math.pi
            + (
                torch.arange(self.n_latitude, dtype=torch.float32) + 0.5
            )
            * math.pi
            / self.n_latitude
        )
        token_longitudes = longitude.repeat_interleave(self.n_latitude)
        token_latitudes = latitude.repeat(self.n_longitude)
        token_latitude_indices = torch.arange(
            self.n_latitude,
            dtype=torch.long,
        ).repeat(self.n_longitude)
        phase_angles = torch.empty(
            self.n_longitude * self.n_latitude,
            self.n_pairs,
            dtype=torch.float32,
        )
        phase_angles[:, :self.n_zonal_pairs] = (
            token_longitudes[:, None] * zonal_wavenumbers[None, :]
        )
        phase_angles[:, self.n_zonal_pairs:] = (
            token_latitudes[:, None] * meridional_wavenumbers[None, :]
        )

        buffers = (
            ("zonal_wavenumbers", zonal_wavenumbers),
            ("meridional_wavenumbers", meridional_wavenumbers),
            ("token_longitudes", token_longitudes),
            ("token_latitudes", token_latitudes),
            ("token_latitude_indices", token_latitude_indices),
            ("phase_angles", phase_angles),
            ("cos_angles", torch.cos(phase_angles).unsqueeze(1)),
            ("sin_angles", torch.sin(phase_angles).unsqueeze(1)),
        )
        for name, tensor in buffers:
            self.register_buffer(name, tensor, persistent=False)

        self.gain_delta = torch.nn.Parameter(
            torch.zeros(self.n_heads, self.n_latitude, self.n_pairs)
        )

    def normalized_token_gains(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''Return RMS-normalized gains in flattened-token order.'''
        gain = 1.0 + self.gain_delta
        if self.latitude_gain_normalize:
            gain_rms = gain.square().mean(dim=-1, keepdim=True).sqrt()
            gain = gain / gain_rms.clamp_min(self.gain_epsilon)
        token_gain = gain[:, self.token_latitude_indices, :]
        return token_gain.permute(1, 0, 2).to(
            device=in_tensor.device,
            dtype=in_tensor.dtype,
        )

    def forward(self, in_tensor: torch.Tensor) -> torch.Tensor:
        r'''Rotate every feature pair and apply its latitude amplitude.'''
        expected_tokens = self.n_longitude * self.n_latitude
        expected_shape = (
            expected_tokens,
            self.n_heads,
            self.head_features,
        )
        if (
                in_tensor.ndim != 4
                or tuple(in_tensor.shape[1:]) != expected_shape
        ):
            raise ValueError(
                "in_tensor must have shape "
                f"(batch, {expected_tokens}, {self.n_heads}, "
                f"{self.head_features}), got {tuple(in_tensor.shape)}."
            )
        cos_angles = self.cos_angles.to(
            device=in_tensor.device,
            dtype=in_tensor.dtype,
        )
        sin_angles = self.sin_angles.to(
            device=in_tensor.device,
            dtype=in_tensor.dtype,
        )
        gain = self.normalized_token_gains(in_tensor)
        even = in_tensor[..., 0::2]
        odd = in_tensor[..., 1::2]
        rotated_even = (even * cos_angles - odd * sin_angles) * gain
        rotated_odd = (even * sin_angles + odd * cos_angles) * gain
        return torch.stack(
            (rotated_even, rotated_odd),
            dim=-1,
        ).reshape_as(in_tensor)
