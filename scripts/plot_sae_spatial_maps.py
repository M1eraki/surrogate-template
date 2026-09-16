#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Plot time-mean maps of SAE features with largest total activation.'''

# System modules
import logging

# External modules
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
