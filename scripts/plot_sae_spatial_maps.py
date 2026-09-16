#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Plot time-mean maps of SAE features with largest total activation.'''

# System modules
import logging
from typing import Sequence

# External modules
import matplotlib as mpl
import numpy as np

# Internal modules


main_logger = logging.getLogger(__name__)


def _total_activation_scores(
        geo_mean: np.ndarray,
        n_snapshots: int,
) -> np.ndarray:
    r'''Return total activation from the atlas time-mean maps.

    Parameters
    ----------
    geo_mean : np.ndarray
        Time-mean activation shaped ``(feature, longitude, latitude)``.
    n_snapshots : int
        Number of time samples accumulated in ``geo_mean``.

    Returns
    -------
    np.ndarray
        Total activation per feature in float64.

    Raises
    ------
    ValueError
        If maps or the snapshot count violate the atlas contract.
    '''
    values = np.asarray(geo_mean)
    if values.ndim != 3:
        raise ValueError("geo_mean must be three-dimensional.")
    if not np.all(np.isfinite(values)):
        raise ValueError("geo_mean values must be finite.")
    if np.any(values < 0.0):
        raise ValueError("geo_mean values must be non-negative.")
    if (
            not isinstance(n_snapshots, (int, np.integer))
            or n_snapshots <= 0
    ):
        raise ValueError("n_snapshots must be a positive integer.")
    return (
        values.astype(np.float64).sum(axis=(1, 2))
        * float(n_snapshots)
    )


def _top_feature_indices(
        scores: np.ndarray,
        top_n: int,
) -> np.ndarray:
    r'''Select feature IDs with the requested descending argsort.

    Parameters
    ----------
    scores : np.ndarray
        One total-activation score per feature.
    top_n : int
        Number of feature IDs to select.

    Returns
    -------
    np.ndarray
        Feature IDs ordered from largest to smallest score.

    Raises
    ------
    ValueError
        If scores or ``top_n`` are invalid.
    '''
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise ValueError("Feature scores must be a finite vector.")
    if not isinstance(top_n, (int, np.integer)) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    if top_n > scores.size:
        raise ValueError("top_n exceeds the number of features.")
    return np.argsort(scores)[-top_n:][::-1]


def _grid_coordinates(
        token_lon: np.ndarray,
        token_lat: np.ndarray,
        grid_shape: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    r'''Validate and return longitude and latitude coordinate axes.

    The model flattens tokens with longitude as the outer index and
    latitude as the fastest-varying inner index.

    Parameters
    ----------
    token_lon, token_lat : np.ndarray
        Flattened token-centre coordinates in degrees.
    grid_shape : Sequence[int]
        Atlas spatial shape ``(n_longitude, n_latitude)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        One-dimensional longitude and latitude axes.

    Raises
    ------
    ValueError
        If coordinates do not match the atlas grid and token ordering.
    '''
    if len(grid_shape) != 2:
        raise ValueError("Atlas grid_shape must contain two axes.")
    n_lon, n_lat = map(int, grid_shape)
    lon = np.asarray(token_lon, dtype=np.float64)
    lat = np.asarray(token_lat, dtype=np.float64)
    if (
            lon.shape != (n_lon * n_lat,)
            or lat.shape != (n_lon * n_lat,)
    ):
        raise ValueError(
            "Coordinate token count does not match atlas grid."
        )
    if not np.all(np.isfinite(lon)) or not np.all(np.isfinite(lat)):
        raise ValueError("Token coordinates must be finite.")
    lon_grid = lon.reshape(n_lon, n_lat)
    lat_grid = lat.reshape(n_lon, n_lat)
    expected_lon = np.repeat(lon_grid[:, :1], n_lat, axis=1)
    expected_lat = np.repeat(lat_grid[:1, :], n_lon, axis=0)
    if not np.allclose(lon_grid, expected_lon) or not np.allclose(
            lat_grid, expected_lat,
    ):
        raise ValueError(
            "Token coordinates must use longitude-major, "
            "latitude-fastest ordering."
        )
    lon_axis = lon_grid[:, 0]
    lat_axis = lat_grid[0, :]
    if (
            np.unique(lon_axis).size != n_lon
            or np.unique(lat_axis).size != n_lat
    ):
        raise ValueError(
            "Coordinate axis counts do not match atlas grid."
        )
    return lon_axis, lat_axis


def _panel_field(feature_map: np.ndarray) -> np.ndarray:
    r'''Transpose one longitude-by-latitude map for plotting.'''
    values = np.asarray(feature_map, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("A feature map must be two-dimensional.")
    return values.T


def _panel_style(
        field: np.ndarray,
        colormap: str,
        zero_color: str,
) -> tuple[
    np.ma.MaskedArray,
    mpl.colors.Normalize,
    mpl.colors.Colormap,
]:
    r'''Mask exact zeros and create a feature-local linear scale.'''
    values = np.asarray(field, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("Panel values must be a finite matrix.")
    if np.any(values < 0.0):
        raise ValueError("Panel values must be non-negative.")
    maximum = float(values.max())
    if maximum <= 0.0:
        raise ValueError(
            "A selected panel must have a positive maximum."
        )
    masked = np.ma.masked_equal(values, 0.0)
    cmap = mpl.colormaps[colormap].copy()
    cmap.set_bad(zero_color)
    return masked, mpl.colors.Normalize(0.0, maximum), cmap
