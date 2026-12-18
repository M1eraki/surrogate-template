#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Spherical rotary positional encoding utilities vendored from geoarches.'''

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import xarray as xr
from torch import nn

try:  # pragma: no cover - depends on scipy version
    from scipy.special import sph_harm_y as _sph_harm

    def _complex_sph_harm(
            degree: int,
            m: int,
            theta: np.ndarray,
            phi: np.ndarray,
    ):
        return _sph_harm(degree, m, theta, phi)
except ImportError:  # pragma: no cover
    from scipy.special import sph_harm as _sph_harm

    def _complex_sph_harm(
            degree: int,
            m: int,
            theta: np.ndarray,
            phi: np.ndarray,
    ):
        return _sph_harm(m, degree, phi, theta)


__all__ = [
    "SphericalRopeLayer",
    "StageMeshSpec",
    "build_stage1_mesh_from_zarr",
    "build_stage_mesh_features",
]


@dataclass(frozen=True)
class StageMeshSpec:
    r'''Coordinate-derived metadata for one tokenized spatial stage.'''

    mesh_features: torch.Tensor
    raw_spatial_shape: tuple[int, int]
    token_spatial_shape: tuple[int, int]
    spatial_order: str


def real_spherical_harmonics(
        degree: int,
        m: int,
        theta: np.ndarray,
        phi: np.ndarray,
) -> np.ndarray:
    r'''Return real-valued spherical harmonics.'''
    if m > 0:
        return np.sqrt(2.0) * ((-1) ** m) * np.real(
            _complex_sph_harm(degree, m, theta, phi)
        )
    if m < 0:
        return np.sqrt(2.0) * ((-1) ** m) * np.imag(
            _complex_sph_harm(degree, m, theta, phi)
        )
    return np.real(_complex_sph_harm(degree, 0, theta, phi))


def latlon_to_cartesian(
        colat: torch.Tensor,
        lon: torch.Tensor,
) -> torch.Tensor:
    r'''Convert spherical coordinates to cartesian coordinates.'''
    sin_colat = torch.sin(colat)
    x = sin_colat * torch.cos(lon)
    y = sin_colat * torch.sin(lon)
    z = torch.cos(colat)
    return torch.stack([x, y, z], dim=-1)


def cartesian_to_latlon(
        xyz: torch.Tensor,
) -> torch.Tensor:
    r'''Convert cartesian coordinates back to spherical coordinates.'''
    xyz = xyz / xyz.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z = xyz.unbind(dim=-1)
    colat = torch.acos(z.clamp(-1.0, 1.0))
    lon = torch.remainder(torch.atan2(y, x), 2 * torch.pi)
    return torch.stack([colat, lon], dim=-1)


def pool_sphere_coords_2x2(
        coords: torch.Tensor,
) -> torch.Tensor:
    r'''Average neighboring 2x2 cells on the sphere.'''
    lat, lon, _ = coords.shape
    if lat % 2 != 0 or lon % 2 != 0:
        raise ValueError(
            f"Expected even spatial size, got {(lat, lon)}."
        )

    xyz = latlon_to_cartesian(coords[..., 0], coords[..., 1])
    xyz = xyz.reshape(lat // 2, 2, lon // 2, 2, 3).mean(
        dim=(1, 3)
    )
    return cartesian_to_latlon(xyz)


def _read_lat_lon_from_zarr(
        coord_source_path: str,
        latitude_name: str,
        longitude_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    r'''Read one-dimensional latitude and longitude coordinates from zarr.'''
    with xr.open_zarr(coord_source_path) as ds:
        if latitude_name not in ds:
            raise KeyError(
                f"Latitude coordinate {latitude_name!r} is missing "
                f"from {coord_source_path}."
            )
        if longitude_name not in ds:
            raise KeyError(
                f"Longitude coordinate {longitude_name!r} is missing "
                f"from {coord_source_path}."
            )
        lat_values = np.asarray(
            ds[latitude_name].values,
            dtype=np.float64,
        )
        lon_values = np.asarray(
            ds[longitude_name].values,
            dtype=np.float64,
        )
    if lat_values.ndim != 1:
        raise ValueError(
            f"Expected 1D latitude coordinate, got "
            f"shape {lat_values.shape}."
        )
    if lon_values.ndim != 1:
        raise ValueError(
            f"Expected 1D longitude coordinate, got "
            f"shape {lon_values.shape}."
        )
    return lat_values, lon_values


def _resolve_lat_lon_values(
        raw_spatial_size: tuple[int, int],
        coord_source_path: Optional[str],
        latitude_name: str,
        longitude_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    r'''Resolve raw-grid latitude and longitude degree coordinates.'''
    raw_lat, raw_lon = (
        int(raw_spatial_size[0]),
        int(raw_spatial_size[1]),
    )
    if coord_source_path is None:
        lat_deg = np.linspace(
            90.0, -90.0, raw_lat, dtype=np.float64,
        )
        lon_deg = np.linspace(
            0.0,
            360.0 - 360.0 / raw_lon,
            raw_lon,
            dtype=np.float64,
        )
        return lat_deg, lon_deg

    lat_deg, lon_deg = _read_lat_lon_from_zarr(
        coord_source_path=coord_source_path,
        latitude_name=latitude_name,
        longitude_name=longitude_name,
    )
    if lat_deg.size != raw_lat or lon_deg.size != raw_lon:
        raise ValueError(
            "Coordinate sizes from coord_source_path do not match "
            f"raw_spatial_size={raw_spatial_size}: got "
            f"latitude={lat_deg.size}, longitude={lon_deg.size}."
        )
    return lat_deg, lon_deg


def build_stage_coords(
        raw_spatial_size: tuple[int, int] = (32, 64),
        coord_source_path: Optional[str] = None,
        latitude_name: str = "latitude",
        longitude_name: str = "longitude",
) -> tuple[torch.Tensor, torch.Tensor]:
    r'''Build spherical coordinates for the two spatial stages.'''
    lat_deg, lon_deg = _resolve_lat_lon_values(
        raw_spatial_size=raw_spatial_size,
        coord_source_path=coord_source_path,
        latitude_name=latitude_name,
        longitude_name=longitude_name,
    )

    colat = np.deg2rad(90.0 - lat_deg)
    lon = np.deg2rad(lon_deg)
    colat2d, lon2d = np.meshgrid(
        colat, lon, indexing="ij",
    )
    raw_coords = torch.stack(
        [torch.from_numpy(colat2d), torch.from_numpy(lon2d)],
        dim=-1,
    ).float()

    stage1_coords = pool_sphere_coords_2x2(raw_coords)
    stage2_coords = pool_sphere_coords_2x2(stage1_coords)
    return stage1_coords, stage2_coords


def get_spherical_features_from_coords(
        coords_flat: torch.Tensor,
        max_l: int = 7,
) -> torch.Tensor:
    r'''Project coordinates onto normalized real spherical harmonics.'''
    coords_np = coords_flat.detach().cpu().numpy()
    colats = coords_np[:, 0]
    lons = coords_np[:, 1]

    features = []
    for degree in range(max_l + 1):
        for m in range(-degree, degree + 1):
            features.append(
                real_spherical_harmonics(
                    degree, m, colats, lons,
                )
            )

    features = np.stack(features, axis=-1)
    features_norm = np.sqrt(
        (features ** 2).mean(axis=0, keepdims=True) + 1e-12
    )
    features = features / features_norm
    return torch.tensor(features, dtype=torch.float32)


def build_stage_mesh_features(
        raw_spatial_size: tuple[int, int] = (32, 64),
        max_l: int = 7,
        spatial_order: str = "lat_lon",
        coord_source_path: Optional[str] = None,
        latitude_name: str = "latitude",
        longitude_name: str = "longitude",
) -> tuple[torch.Tensor, torch.Tensor]:
    r'''Build harmonic mesh features for the two spatial stages.'''
    stage1_coords, stage2_coords = build_stage_coords(
        raw_spatial_size=raw_spatial_size,
        coord_source_path=coord_source_path,
        latitude_name=latitude_name,
        longitude_name=longitude_name,
    )
    if spatial_order == "lon_lat":
        stage1_coords = stage1_coords.transpose(0, 1).contiguous()
        stage2_coords = stage2_coords.transpose(0, 1).contiguous()
    elif spatial_order != "lat_lon":
        raise ValueError(
            f"Unsupported spatial_order={spatial_order!r}."
        )
    stage1_flat = stage1_coords.reshape(-1, 2)
    stage2_flat = stage2_coords.reshape(-1, 2)
    stage1_mesh = get_spherical_features_from_coords(
        stage1_flat, max_l=max_l,
    )
    stage2_mesh = get_spherical_features_from_coords(
        stage2_flat, max_l=max_l,
    )
    return stage1_mesh, stage2_mesh


def build_stage1_mesh_from_zarr(
        coord_source_path: str,
        data_variable: str,
        max_l: int = 7,
        latitude_name: str = "latitude",
        longitude_name: str = "longitude",
) -> StageMeshSpec:
    r'''Build tokenizer-grid spherical features from named Zarr coordinates.'''
    lat_deg, lon_deg = _read_lat_lon_from_zarr(
        coord_source_path=coord_source_path,
        latitude_name=latitude_name,
        longitude_name=longitude_name,
    )
    with xr.open_zarr(coord_source_path) as ds:
        if data_variable not in ds:
            raise KeyError(
                f"Data variable {data_variable!r} is missing from "
                f"{coord_source_path}."
            )
        spatial_dims = tuple(ds[data_variable].dims[-2:])

    if spatial_dims == (longitude_name, latitude_name):
        spatial_order = "lon_lat"
        raw_spatial_shape = (int(lon_deg.size), int(lat_deg.size))
    elif spatial_dims == (latitude_name, longitude_name):
        spatial_order = "lat_lon"
        raw_spatial_shape = (int(lat_deg.size), int(lon_deg.size))
    else:
        raise ValueError(
            f"Expected the final dimensions of {data_variable!r} to be "
            f"({longitude_name!r}, {latitude_name!r}) or "
            f"({latitude_name!r}, {longitude_name!r}), got "
            f"{spatial_dims}."
        )

    colat = np.deg2rad(90.0 - lat_deg)
    lon = np.deg2rad(lon_deg)
    colat2d, lon2d = np.meshgrid(colat, lon, indexing="ij")
    raw_coords = torch.stack(
        [torch.from_numpy(colat2d), torch.from_numpy(lon2d)],
        dim=-1,
    ).float()
    stage1_coords = pool_sphere_coords_2x2(raw_coords)
    if spatial_order == "lon_lat":
        stage1_coords = stage1_coords.transpose(0, 1).contiguous()

    token_spatial_shape = tuple(
        int(size) for size in stage1_coords.shape[:2]
    )
    mesh_features = get_spherical_features_from_coords(
        stage1_coords.reshape(-1, 2),
        max_l=max_l,
    )
    return StageMeshSpec(
        mesh_features=mesh_features,
        raw_spatial_shape=raw_spatial_shape,
        token_spatial_shape=token_spatial_shape,
        spatial_order=spatial_order,
    )


class SphericalRopeLayer(nn.Module):
    r'''Apply learned spherical rotary embeddings per attention head.'''

    def __init__(
            self,
            head_dim: int,
            n_heads: int,
            mesh_features: torch.Tensor,
            alpha: float = 1.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(
                f"head_dim must be even, got {head_dim}."
            )

        self.head_dim = int(head_dim)
        self.n_heads = int(n_heads)
        self.alpha = float(alpha)

        mesh_features = mesh_features.float()
        self.register_buffer("mesh_features", mesh_features)
        self.weights = nn.Parameter(
            torch.randn(
                self.n_heads,
                mesh_features.shape[-1],
                self.head_dim // 2,
            )
        )

    def _angles(
            self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        angles = torch.einsum(
            "nm,hmd->hnd",
            self.mesh_features,
            self.weights,
        )
        angles = angles * self.alpha
        cos = torch.cos(angles).unsqueeze(0).unsqueeze(2)
        sin = torch.sin(angles).unsqueeze(0).unsqueeze(2)
        return cos, sin

    def forward(
            self,
            tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''Apply spherical rotary embedding to the last dimension.'''
        if tensor.shape[-1] != self.head_dim:
            raise ValueError(
                f"Expected last dim {self.head_dim}, "
                f"got {tensor.shape[-1]}."
            )
        if tensor.shape[1] != self.n_heads:
            raise ValueError(
                f"Expected head dim {self.n_heads}, "
                f"got {tensor.shape[1]}."
            )
        if tensor.shape[-2] != self.mesh_features.shape[0]:
            raise ValueError(
                f"Expected token dim {self.mesh_features.shape[0]}, "
                f"got {tensor.shape[-2]}."
            )

        cos, sin = self._angles()
        cos = cos.to(dtype=tensor.dtype, device=tensor.device)
        sin = sin.to(dtype=tensor.dtype, device=tensor.device)

        x_even = tensor[..., 0::2]
        x_odd = tensor[..., 1::2]
        r_even = x_even * cos - x_odd * sin
        r_odd = x_even * sin + x_odd * cos
        return torch.stack([r_even, r_odd], dim=-1).reshape_as(
            tensor
        )
