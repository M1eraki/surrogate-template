#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Grid coordinates and token positions for the Swin U-Net.

The network sees the 1.5 degree grid without its south-pole row.
Each token covers a block of grid points; its position for the
spherical rotary embedding is the centroid of those points on the
sphere, obtained by repeated 2x2 pooling of unit vectors. Token
order is longitude-major, matching ``b c w h -> b (w h) c`` in the
tokenizer, where ``w`` is the longitude and ``h`` the latitude
axis.
'''

# System modules
import logging
from typing import Optional, Sequence, Tuple

# External modules
import numpy as np
import torch
import xarray as xr

# Internal modules
from .geoarches_spherical_rope import (
    get_spherical_features_from_coords,
    pool_sphere_coords_2x2,
)


main_logger = logging.getLogger(__name__)

__all__ = [
    "build_token_coords",
    "build_token_mesh_features",
    "default_grid_coords",
    "drop_pole_latitude",
    "read_grid_coords",
    "resolve_grid_coords",
    "validate_pole_index",
]


VALID_POLE_INDICES = (0, -1)
POLE_LAT_ATOL = 1e-6


def validate_pole_index(
        pole_index: int,
) -> int:
    r'''
    Return the pole index if it addresses the first or last row.

    Parameters
    ----------
    pole_index : int
        Latitude index of the dropped pole row: ``0`` for grids
        ordered south to north, ``-1`` for north to south.

    Returns
    -------
    int
        The validated index.

    Raises
    ------
    ValueError
        If ``pole_index`` is neither 0 nor -1.

    Examples
    --------
    >>> validate_pole_index(0)
    0
    '''
    index = int(pole_index)
    if index not in VALID_POLE_INDICES:
        raise ValueError(
            f"pole_index must be 0 or -1, got {pole_index}."
        )
    return index


def _validate_grid_shape(
        raw_grid_shape: Sequence[int],
) -> Tuple[int, int]:
    r'''
    Return ``(n_lon, n_lat)`` from a grid shape.

    Parameters
    ----------
    raw_grid_shape : sequence of int
        Grid shape ordered as ``(longitude, latitude)``.

    Returns
    -------
    Tuple[int, int]
        Number of longitudes and latitudes.

    Raises
    ------
    ValueError
        If the shape does not hold two positive sizes or has
        fewer than two latitudes.

    Examples
    --------
    >>> _validate_grid_shape([240, 121])
    (240, 121)
    '''
    shape = tuple(int(size) for size in raw_grid_shape)
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 2:
        raise ValueError(
            "raw_grid_shape must be (n_lon >= 1, n_lat >= 2), "
            f"got {tuple(raw_grid_shape)}."
        )
    return shape[0], shape[1]


def default_grid_coords(
        raw_grid_shape: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    r'''
    Return an equiangular grid with poles, latitude south to north.

    For ``(240, 121)`` this reproduces the 1.5 degree WeatherBench2
    grid: latitudes -90 ... 90 and longitudes 0 ... 358.5.

    Parameters
    ----------
    raw_grid_shape : sequence of int
        Grid shape ordered as ``(longitude, latitude)``.

    Returns
    -------
    lat_deg : np.ndarray
        Latitudes in degrees, shape ``(n_lat,)``.
    lon_deg : np.ndarray
        Longitudes in degrees, shape ``(n_lon,)``.

    Raises
    ------
    ValueError
        If ``raw_grid_shape`` is invalid.

    Examples
    --------
    >>> lat, lon = default_grid_coords([240, 121])
    >>> lat[:2], lon[-1]
    (array([-90. , -88.5]), 358.5)
    '''
    n_lon, n_lat = _validate_grid_shape(raw_grid_shape)
    lat_deg = np.linspace(-90.0, 90.0, n_lat, dtype=np.float64)
    lon_deg = np.arange(n_lon, dtype=np.float64) * (360.0 / n_lon)
    return lat_deg, lon_deg


def read_grid_coords(
        coord_source_path: str,
        latitude_name: str = "latitude",
        longitude_name: str = "longitude",
) -> Tuple[np.ndarray, np.ndarray]:
    r'''
    Read latitude and longitude coordinates from a zarr store.

    Parameters
    ----------
    coord_source_path : str
        Path to the zarr store.
    latitude_name : str, optional, default = "latitude"
        Name of the latitude coordinate.
    longitude_name : str, optional, default = "longitude"
        Name of the longitude coordinate.

    Returns
    -------
    lat_deg : np.ndarray
        Latitudes in degrees.
    lon_deg : np.ndarray
        Longitudes in degrees.

    Raises
    ------
    KeyError
        If a coordinate is missing from the store.

    Examples
    --------
    >>> lat, lon = read_grid_coords("wb2_train_240_121.zarr")
    '''
    with xr.open_zarr(coord_source_path) as ds:
        for name in (latitude_name, longitude_name):
            if name not in ds:
                raise KeyError(
                    f"Coordinate {name!r} missing from "
                    f"{coord_source_path}."
                )
        lat_deg = np.asarray(ds[latitude_name].values, dtype=np.float64)
        lon_deg = np.asarray(
            ds[longitude_name].values, dtype=np.float64,
        )
    return lat_deg, lon_deg


def resolve_grid_coords(
        raw_grid_shape: Sequence[int],
        coord_source_path: Optional[str] = None,
        latitude_name: str = "latitude",
        longitude_name: str = "longitude",
) -> Tuple[np.ndarray, np.ndarray]:
    r'''
    Return grid coordinates from a store or the default grid.

    Parameters
    ----------
    raw_grid_shape : sequence of int
        Expected grid shape ordered as ``(longitude, latitude)``.
    coord_source_path : str, optional, default = None
        Zarr store to read coordinates from. ``None`` builds the
        default equiangular grid.
    latitude_name : str, optional, default = "latitude"
        Name of the latitude coordinate in the store.
    longitude_name : str, optional, default = "longitude"
        Name of the longitude coordinate in the store.

    Returns
    -------
    lat_deg : np.ndarray
        Latitudes in degrees, shape ``(n_lat,)``.
    lon_deg : np.ndarray
        Longitudes in degrees, shape ``(n_lon,)``.

    Raises
    ------
    ValueError
        If the store coordinates do not match ``raw_grid_shape``.

    Examples
    --------
    >>> lat, lon = resolve_grid_coords([240, 121])
    >>> lat.shape, lon.shape
    ((121,), (240,))
    '''
    n_lon, n_lat = _validate_grid_shape(raw_grid_shape)
    if coord_source_path is None:
        return default_grid_coords(raw_grid_shape)
    lat_deg, lon_deg = read_grid_coords(
        coord_source_path,
        latitude_name=latitude_name,
        longitude_name=longitude_name,
    )
    if lat_deg.shape != (n_lat,) or lon_deg.shape != (n_lon,):
        raise ValueError(
            f"Coordinates in {coord_source_path} have shapes "
            f"lat={lat_deg.shape}, lon={lon_deg.shape}; expected "
            f"raw_grid_shape={tuple(raw_grid_shape)} as (lon, lat)."
        )
    return lat_deg, lon_deg


def drop_pole_latitude(
        lat_deg: Sequence[float],
        pole_index: int = 0,
        expected_pole_lat: float = -90.0,
) -> np.ndarray:
    r'''
    Remove the pole row after checking its latitude.

    Parameters
    ----------
    lat_deg : sequence of float
        Latitudes in degrees.
    pole_index : int, optional, default = 0
        Index of the pole row, 0 or -1.
    expected_pole_lat : float, optional, default = -90.0
        Latitude the pole row must have.

    Returns
    -------
    np.ndarray
        Latitudes without the pole row.

    Raises
    ------
    ValueError
        If ``lat_deg`` is not 1D with at least two values, or the
        row at ``pole_index`` is not ``expected_pole_lat``.

    Examples
    --------
    >>> drop_pole_latitude([-90.0, -88.5, -87.0])
    array([-88.5, -87. ])
    '''
    index = validate_pole_index(pole_index)
    lat = np.asarray(lat_deg, dtype=np.float64)
    if lat.ndim != 1 or lat.size < 2:
        raise ValueError(
            f"Expected 1D latitudes with >= 2 values, got shape "
            f"{lat.shape}."
        )
    if abs(lat[index] - float(expected_pole_lat)) > POLE_LAT_ATOL:
        raise ValueError(
            f"Latitude at pole_index={index} is {lat[index]}, "
            f"expected {expected_pole_lat}. Check the latitude "
            "order of the data."
        )
    return lat[1:] if index == 0 else lat[:-1]


def build_token_coords(
        lat_deg: Sequence[float],
        lon_deg: Sequence[float],
        n_pool: int,
) -> torch.Tensor:
    r'''
    Return token centroids after ``n_pool`` rounds of 2x2 pooling.

    Parameters
    ----------
    lat_deg : sequence of float
        Grid latitudes in degrees, in data order.
    lon_deg : sequence of float
        Grid longitudes in degrees, in data order.
    n_pool : int
        Number of 2x2 poolings: 1 for the patch-2 tokens, 2 for
        the bottleneck tokens.

    Returns
    -------
    torch.Tensor
        ``(colatitude, longitude)`` in radians with shape
        ``(n_lon // 2**n_pool, n_lat // 2**n_pool, 2)``.

    Raises
    ------
    ValueError
        If ``n_pool`` is below 1 or a grid size is not divisible
        by ``2**n_pool``.

    Examples
    --------
    >>> lat = np.linspace(-88.5, 90.0, 120)
    >>> lon = np.arange(240) * 1.5
    >>> build_token_coords(lat, lon, n_pool=1).shape
    torch.Size([120, 60, 2])
    '''
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    if n_pool < 1:
        raise ValueError(f"n_pool must be >= 1, got {n_pool}.")
    factor = 2 ** int(n_pool)
    if lat.size % factor != 0 or lon.size % factor != 0:
        raise ValueError(
            f"Grid of {lon.size} lon x {lat.size} lat is not "
            f"divisible by 2**n_pool={factor}."
        )
    colat2d, lon2d = np.meshgrid(
        np.deg2rad(90.0 - lat), np.deg2rad(lon), indexing="ij",
    )
    coords = torch.stack(
        (torch.from_numpy(colat2d), torch.from_numpy(lon2d)),
        dim=-1,
    ).float()
    for _ in range(int(n_pool)):
        coords = pool_sphere_coords_2x2(coords)
    return coords.transpose(0, 1).contiguous()


def build_token_mesh_features(
        lat_deg: Sequence[float],
        lon_deg: Sequence[float],
        n_pool: int,
        max_l: int,
) -> torch.Tensor:
    r'''
    Return spherical harmonic features at the token centroids.

    Parameters
    ----------
    lat_deg : sequence of float
        Grid latitudes in degrees, in data order.
    lon_deg : sequence of float
        Grid longitudes in degrees, in data order.
    n_pool : int
        Number of 2x2 poolings, see :func:`build_token_coords`.
    max_l : int
        Highest spherical harmonic degree.

    Returns
    -------
    torch.Tensor
        Features of shape ``(n_tokens, (max_l + 1)**2)``, tokens
        in longitude-major order.

    Raises
    ------
    ValueError
        If ``max_l`` is negative, or see
        :func:`build_token_coords`.

    Examples
    --------
    >>> lat = np.linspace(-88.5, 90.0, 120)
    >>> lon = np.arange(240) * 1.5
    >>> build_token_mesh_features(lat, lon, 2, 13).shape
    torch.Size([1800, 196])
    '''
    if max_l < 0:
        raise ValueError(f"max_l must be >= 0, got {max_l}.")
    coords = build_token_coords(lat_deg, lon_deg, n_pool)
    return get_spherical_features_from_coords(
        coords.reshape(-1, 2), max_l=int(max_l),
    )
