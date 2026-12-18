#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Same-arch training module with the pole row left out of the loss.

The statistics file of the 1.5 degree data stores ``lat_weights``
and ``lat_values`` for all 121 latitudes. The pipelines drop the
south-pole row, so the residual error has 120 rows. This module
checks that the dropped row really is the pole, removes its weight
and rescales the rest so that the weights keep their original mean.
'''

# System modules
import logging
from typing import Any

# External modules
import torch

# Internal modules
from .same_arch_train_module import SameArchTrainModule
from MyModel.networks.token_coords import (
    POLE_LAT_ATOL,
    validate_pole_index,
)
from MyModel.pipelines import PostPipeline, PrePipeline


main_logger = logging.getLogger(__name__)

__all__ = ["PoleCroppedSameArchTrainModule"]


def _load_lat_values(
        stats_path: str,
        lat_values_key: str,
) -> torch.Tensor:
    r'''
    Load the latitude values stored next to the weights.

    Parameters
    ----------
    stats_path : str
        ``torch.save`` statistics file.
    lat_values_key : str
        Key of the latitudes in degrees.

    Returns
    -------
    torch.Tensor
        Latitudes as a float64 tensor.

    Raises
    ------
    ValueError
        If ``lat_values_key`` is missing from the file.

    Examples
    --------
    >>> _load_lat_values("stats.pt", "lat_values")[:2]
    tensor([-90.0000, -88.5000], dtype=torch.float64)
    '''
    stats = torch.load(stats_path, map_location="cpu", weights_only=True)
    if lat_values_key not in stats:
        raise ValueError(
            f"'{lat_values_key}' not found in {stats_path}."
        )
    return torch.as_tensor(stats[lat_values_key], dtype=torch.float64)


def _crop_lat_weights(
        lat_weights: torch.Tensor,
        lat_values: torch.Tensor,
        pole_index: int,
        expected_pole_lat: float,
) -> torch.Tensor:
    r'''
    Drop the pole weight and keep the mean of the full weights.

    Parameters
    ----------
    lat_weights : torch.Tensor
        1D weights for every latitude of the data grid.
    lat_values : torch.Tensor
        Latitudes in degrees, same length as ``lat_weights``.
    pole_index : int
        Index of the dropped pole row, 0 or -1.
    expected_pole_lat : float
        Latitude the dropped row must have.

    Returns
    -------
    torch.Tensor
        Weights without the pole row, rescaled so that their mean
        equals the mean of ``lat_weights``.

    Raises
    ------
    ValueError
        If the weights are not 1D, the lengths differ, or the row
        at ``pole_index`` is not ``expected_pole_lat``.

    Examples
    --------
    >>> _crop_lat_weights(
    ...     torch.tensor([0.0, 1.0, 2.0, 3.0]),
    ...     torch.tensor([-90.0, -30.0, 30.0, 90.0]), 0, -90.0,
    ... )
    tensor([0.7500, 1.5000, 2.2500])
    '''
    if lat_weights.ndim != 1:
        raise ValueError(
            "Pole cropping needs 1D latitude weights, got shape "
            f"{tuple(lat_weights.shape)}."
        )
    if lat_values.shape != lat_weights.shape:
        raise ValueError(
            f"lat_values has shape {tuple(lat_values.shape)}, "
            f"lat_weights has {tuple(lat_weights.shape)}."
        )
    pole_lat = float(lat_values[pole_index])
    if abs(pole_lat - float(expected_pole_lat)) > POLE_LAT_ATOL:
        raise ValueError(
            f"Latitude at pole_index={pole_index} is {pole_lat}, "
            f"expected {expected_pole_lat}."
        )
    kept = (
        lat_weights[1:] if pole_index == 0 else lat_weights[:-1]
    )
    return kept * (lat_weights.mean() / kept.mean())


class PoleCroppedSameArchTrainModule(SameArchTrainModule):
    r'''
    Same-arch training on the grid without the pole row.

    Parameters
    ----------
    network : torch.nn.Module
        Network on the cropped grid.
    pre_pipeline : PrePipeline
        Pipeline whose state module crops the pole row.
    post_pipeline : PostPipeline
        Pipeline whose ``to_latent`` crops the pole row.
    lat_weights_path : str
        Statistics file holding ``lat_weights`` and
        ``lat_values`` for the full grid.
    lat_values_key : str, optional, default = "lat_values"
        Key of the latitudes in ``lat_weights_path``.
    pole_index : int, optional, default = 0
        Latitude index of the removed pole row.
    expected_pole_lat : float, optional, default = -90.0
        Latitude the removed row must have.
    **kwargs : Any
        Remaining arguments of ``SameArchTrainModule``, e.g.
        ``state_key``, ``lat_weights_key``, ``lr``.

    Attributes
    ----------
    lat_weights : torch.Tensor
        Weights for the cropped grid.
    pole_index : int
        Latitude index of the removed pole row.

    Raises
    ------
    ValueError
        If ``pole_index`` is invalid, the latitudes are missing or
        the weights do not match them.

    Examples
    --------
    >>> module = PoleCroppedSameArchTrainModule(
    ...     network=net, pre_pipeline=pre, post_pipeline=post,
    ...     lat_weights_path="stats.pt", state_key="truth",
    ... )
    >>> module.lat_weights.shape
    torch.Size([120])
    '''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            lat_weights_path: str,
            lat_values_key: str = "lat_values",
            pole_index: int = 0,
            expected_pole_lat: float = -90.0,
            **kwargs: Any,
    ) -> None:
        index = validate_pole_index(pole_index)
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
            lat_weights_path=lat_weights_path,
            **kwargs,
        )
        self.pole_index = index
        self.expected_pole_lat = float(expected_pole_lat)
        lat_values = _load_lat_values(lat_weights_path, lat_values_key)
        self.lat_weights = _crop_lat_weights(
            self.lat_weights,
            lat_values,
            self.pole_index,
            self.expected_pole_lat,
        )
