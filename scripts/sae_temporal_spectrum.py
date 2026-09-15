#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Area-weighted temporal power spectra for learned SAE features.'''

# System modules
import logging
from typing import Sequence

# External modules
import numpy as np

# Internal modules


main_logger = logging.getLogger(__name__)


def _area_weights(token_lat_degrees: np.ndarray) -> np.ndarray:
    r'''Calculate normalized cosine-latitude token weights.

    Parameters
    ----------
    token_lat_degrees : np.ndarray
        One finite latitude in degrees per model token.

    Returns
    -------
    np.ndarray
        Positive float64 weights that sum to one.

    Raises
    ------
    ValueError
        If latitudes are not a finite vector or yield invalid weights.
    '''
    latitude = np.asarray(token_lat_degrees, dtype=np.float64)
    if latitude.ndim != 1 or not np.all(np.isfinite(latitude)):
        raise ValueError("Token latitudes must be a finite vector.")
    raw = np.cos(np.deg2rad(latitude))
    if not np.all(raw > 0.0):
        raise ValueError(
            "All cosine-latitude weights must be positive."
        )
    weights = raw / raw.sum(dtype=np.float64)
    if not np.isclose(
            weights.sum(), 1.0, atol=1e-12, rtol=0.0,
    ):
        raise ValueError(
            "Normalized latitude weights do not sum to one."
        )
    return weights


def _weighted_spatial_mean(
        activations: np.ndarray,
        weights: np.ndarray,
) -> np.ndarray:
    r'''Reduce token activations using supplied spatial weights.

    Parameters
    ----------
    activations : np.ndarray
        Values shaped ``(snapshot, token, feature)``.
    weights : np.ndarray
        Normalized token weights shaped ``(token,)``.

    Returns
    -------
    np.ndarray
        Weighted values shaped ``(snapshot, feature)``.

    Raises
    ------
    ValueError
        If the input dimensions are incompatible.
    '''
    values = np.asarray(activations)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 3 or weights.shape != (values.shape[1],):
        raise ValueError(
            "Activations and weights have incompatible shapes."
        )
    return np.einsum(
        "btf,t->bf", values, weights, dtype=np.float64
    )


def _validate_cache_metadata(
        cache_shape: Sequence[int],
        times: np.ndarray,
        token_lat: np.ndarray,
        n_input: int,
        gap_relative_tolerance: float = 0.05,
) -> None:
    r'''Validate cache dimensions, coordinates, and temporal ordering.

    Parameters
    ----------
    cache_shape : Sequence[int]
        Activation cache shape.
    times : np.ndarray
        Raw monotonic timestamp values in sample order.
    token_lat : np.ndarray
        Token-centre latitudes in degrees.
    n_input : int
        Input width recorded by the trained SAE.
    gap_relative_tolerance : float, optional
        Allowed relative departure from the median adjacent difference.

    Raises
    ------
    ValueError
        If shapes, coordinates, or timestamp ordering are invalid.
    '''
    if len(cache_shape) != 3:
        raise ValueError(
            "Cache must have snapshot, token, and input axes."
        )
    n_snapshots, n_tokens, width = map(int, cache_shape)
    if width != int(n_input):
        raise ValueError(
            f"Cache width {width} does not match SAE "
            f"n_input={n_input}."
        )
    if np.asarray(token_lat).shape != (n_tokens,):
        raise ValueError(
            "Token-coordinate count does not match cache tokens."
        )
    times = np.asarray(times, dtype=np.float64)
    if times.shape != (n_snapshots,):
        raise ValueError(
            "Timestamp count does not match cache snapshots."
        )
    if not np.all(np.isfinite(times)):
        raise ValueError("Timestamps must all be finite.")
    differences = np.diff(times)
    if not np.all(differences > 0.0):
        raise ValueError("Timestamps must be strictly increasing.")
    median_difference = float(np.median(differences))
    error = np.abs(differences - median_difference)
    if np.any(
            error
            > gap_relative_tolerance * median_difference
    ):
        raise ValueError(
            "Timestamp sequence contains a sampling gap."
        )
    _area_weights(token_lat)
