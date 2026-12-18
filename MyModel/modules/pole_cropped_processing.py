#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Single-state adapters that drop and restore one pole row.

The 1.5 degree grid has 121 latitudes from -90 to 90. The network
works on the 120 rows without the south pole:

* ``PoleCroppedSelectionNormalization`` removes the pole row from
  the inputs before selecting and normalising channels.
* ``PoleExtrapolatedResidualPrediction`` removes it from targets in
  ``to_latent``, so the loss never sees it. In ``forward`` it adds
  the residual to the cropped initial state and then fills the
  pole row by linear extrapolation of the physical state,
  ``x(-90) = 2 x(-88.5) - x(-87)``.

Training, loss and forecast outputs therefore keep the full
121-row layout outside the network.
'''

# System modules
import logging
from typing import Iterable, Optional, Sequence

# External modules
import torch

# Internal modules
from .single_state_processing import (
    SingleStateResidualPrediction,
    SingleStateSelectionNormalization,
)
from MyModel.networks.token_coords import validate_pole_index


main_logger = logging.getLogger(__name__)

__all__ = [
    "PoleCroppedSelectionNormalization",
    "PoleExtrapolatedResidualPrediction",
    "crop_pole",
    "extrapolate_pole",
]


def _validate_lat_size(
        tensor: torch.Tensor,
) -> None:
    r'''
    Check that the last (latitude) axis holds at least two rows.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor with latitude as its last axis.

    Raises
    ------
    ValueError
        If the latitude axis has fewer than two rows.

    Examples
    --------
    >>> _validate_lat_size(torch.zeros(1, 3, 4, 5))
    '''
    if tensor.ndim < 1 or tensor.shape[-1] < 2:
        raise ValueError(
            "Expected at least two latitude rows on the last axis, "
            f"got shape {tuple(tensor.shape)}."
        )


def crop_pole(
        tensor: torch.Tensor,
        pole_index: int = 0,
) -> torch.Tensor:
    r'''
    Remove the pole row from the last (latitude) axis.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor with latitude as its last axis.
    pole_index : int, optional, default = 0
        Index of the pole row, 0 or -1.

    Returns
    -------
    torch.Tensor
        View without the pole row.

    Raises
    ------
    ValueError
        If ``pole_index`` is invalid or fewer than two rows exist.

    Examples
    --------
    >>> crop_pole(torch.arange(4.0)).tolist()
    [1.0, 2.0, 3.0]
    '''
    index = validate_pole_index(pole_index)
    _validate_lat_size(tensor)
    return tensor[..., 1:] if index == 0 else tensor[..., :-1]


def extrapolate_pole(
        tensor: torch.Tensor,
        pole_index: int = 0,
) -> torch.Tensor:
    r'''
    Append a pole row extrapolated linearly from its two neighbours.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor without the pole row, latitude on the last axis.
    pole_index : int, optional, default = 0
        Where the pole row goes: 0 prepends, -1 appends.

    Returns
    -------
    torch.Tensor
        Tensor with one more latitude row.

    Raises
    ------
    ValueError
        If ``pole_index`` is invalid or fewer than two rows exist.

    Examples
    --------
    >>> extrapolate_pole(torch.tensor([1.0, 3.0])).tolist()
    [-1.0, 1.0, 3.0]
    '''
    index = validate_pole_index(pole_index)
    _validate_lat_size(tensor)
    if index == 0:
        pole = 2.0 * tensor[..., :1] - tensor[..., 1:2]
        return torch.cat((pole, tensor), dim=-1)
    pole = 2.0 * tensor[..., -1:] - tensor[..., -2:-1]
    return torch.cat((tensor, pole), dim=-1)


def _validate_channel_stats(
        stats: torch.Tensor,
        name: str,
) -> None:
    r'''
    Require one statistic per channel, without spatial structure.

    Parameters
    ----------
    stats : torch.Tensor
        Broadcast-ready statistics buffer.
    name : str
        Buffer name for error messages.

    Raises
    ------
    ValueError
        If the two trailing (spatial) axes are not singleton.

    Examples
    --------
    >>> _validate_channel_stats(torch.zeros(1, 82, 1, 1), "res_mean")
    '''
    if any(size != 1 for size in stats.shape[-2:]):
        raise ValueError(
            f"{name} must hold one value per channel; spatial "
            f"statistics of shape {tuple(stats.shape)} cannot "
            "follow the pole crop."
        )


class PoleCroppedSelectionNormalization(
    SingleStateSelectionNormalization
):
    r'''
    Drop the pole row, then select and normalise channels.

    Parameters
    ----------
    level_variable_indices : sequence of int
        Variables with full vertical structure.
    surface_variable_indices : sequence of int
        Variables taken at the surface level.
    surface_level_index : int, optional, default = 0
        Level index of the surface variables.
    in_mean : iterable of float, optional, default = None
        Per-channel input means; read from ``stats_path`` if None.
    in_std : iterable of float, optional, default = None
        Per-channel input stds; read from ``stats_path`` if None.
    stats_path : str, optional, default = None
        ``torch.save`` statistics file.
    mean_key : str, optional, default = "in_mean"
        Key of the means in ``stats_path``.
    std_key : str, optional, default = "in_std"
        Key of the stds in ``stats_path``.
    epsilon : float, optional, default = 1e-6
        Added to the std before dividing.
    pole_index : int, optional, default = 0
        Latitude index of the removed pole row.

    Attributes
    ----------
    pole_index : int
        Latitude index of the removed pole row.

    Raises
    ------
    ValueError
        If ``pole_index`` is invalid or the statistics are spatial.

    Examples
    --------
    >>> pre = PoleCroppedSelectionNormalization(
    ...     [0], [1], in_mean=[0.0] * 3, in_std=[1.0] * 3,
    ... )
    >>> pre(torch.zeros(1, 1, 2, 2, 4, 5)).shape
    torch.Size([1, 3, 4, 4])
    '''

    def __init__(
            self,
            level_variable_indices: Sequence[int],
            surface_variable_indices: Sequence[int],
            surface_level_index: int = 0,
            in_mean: Optional[Iterable[float]] = None,
            in_std: Optional[Iterable[float]] = None,
            stats_path: Optional[str] = None,
            mean_key: str = "in_mean",
            std_key: str = "in_std",
            epsilon: float = 1e-6,
            pole_index: int = 0,
    ) -> None:
        index = validate_pole_index(pole_index)
        super().__init__(
            level_variable_indices=level_variable_indices,
            surface_variable_indices=surface_variable_indices,
            surface_level_index=surface_level_index,
            in_mean=in_mean,
            in_std=in_std,
            stats_path=stats_path,
            mean_key=mean_key,
            std_key=std_key,
            epsilon=epsilon,
        )
        self.pole_index = index
        _validate_channel_stats(self.mean, mean_key)
        _validate_channel_stats(self.std, std_key)

    def forward(
            self,
            in_tensor: torch.Tensor,
            *args: object,
            **kwargs: object,
    ) -> torch.Tensor:
        r'''
        Return the normalised network input without the pole row.

        Parameters
        ----------
        in_tensor : torch.Tensor
            State window of shape ``(B, T, V, L, X, Y)``.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(B, T * C, X, Y - 1)``.

        Examples
        --------
        >>> pre(torch.zeros(1, 1, 2, 2, 4, 5)).shape
        torch.Size([1, 3, 4, 4])
        '''
        return super().forward(
            crop_pole(in_tensor, self.pole_index), *args, **kwargs,
        )


class PoleExtrapolatedResidualPrediction(
    SingleStateResidualPrediction
):
    r'''
    Residual decoding on the cropped grid with an extrapolated pole.

    Parameters
    ----------
    level_variable_indices : sequence of int
        Variables with full vertical structure.
    surface_variable_indices : sequence of int
        Variables taken at the surface level.
    surface_level_index : int, optional, default = 0
        Level index of the surface variables.
    res_mean : iterable of float, optional, default = None
        Per-channel residual means; read from ``stats_path`` if
        None.
    res_std : iterable of float, optional, default = None
        Per-channel residual stds; read from ``stats_path`` if
        None.
    stats_path : str, optional, default = None
        ``torch.save`` statistics file.
    mean_key : str, optional, default = "res_mean"
        Key of the means in ``stats_path``.
    std_key : str, optional, default = "res_std"
        Key of the stds in ``stats_path``.
    epsilon : float, optional, default = 1e-6
        Added to the std in ``to_latent``.
    pole_index : int, optional, default = 0
        Latitude index of the removed pole row.

    Attributes
    ----------
    pole_index : int
        Latitude index of the removed pole row.

    Raises
    ------
    ValueError
        If ``pole_index`` is invalid or the statistics are spatial.

    Examples
    --------
    >>> post = PoleExtrapolatedResidualPrediction(
    ...     [0], [1], res_mean=[0.0] * 3, res_std=[1.0] * 3,
    ... )
    >>> post(torch.zeros(1, 3, 4, 4), torch.zeros(1, 2, 2, 4, 5)).shape
    torch.Size([1, 2, 2, 4, 5])
    '''

    def __init__(
            self,
            level_variable_indices: Sequence[int],
            surface_variable_indices: Sequence[int],
            surface_level_index: int = 0,
            res_mean: Optional[Iterable[float]] = None,
            res_std: Optional[Iterable[float]] = None,
            stats_path: Optional[str] = None,
            mean_key: str = "res_mean",
            std_key: str = "res_std",
            epsilon: float = 1e-6,
            pole_index: int = 0,
    ) -> None:
        index = validate_pole_index(pole_index)
        super().__init__(
            level_variable_indices=level_variable_indices,
            surface_variable_indices=surface_variable_indices,
            surface_level_index=surface_level_index,
            res_mean=res_mean,
            res_std=res_std,
            stats_path=stats_path,
            mean_key=mean_key,
            std_key=std_key,
            epsilon=epsilon,
        )
        self.pole_index = index
        _validate_channel_stats(self.mean, mean_key)
        _validate_channel_stats(self.std, std_key)

    def to_latent(
            self,
            target: torch.Tensor,
            initial: torch.Tensor,
            *args: object,
            **kwargs: object,
    ) -> torch.Tensor:
        r'''
        Map a target state to latent residuals without the pole row.

        Parameters
        ----------
        target : torch.Tensor
            Target state of shape ``(B, V, L, X, Y)``.
        initial : torch.Tensor
            Initial state of shape ``(B, V, L, X, Y)``.

        Returns
        -------
        torch.Tensor
            Latent residual of shape ``(B, C, X, Y - 1)``.

        Examples
        --------
        >>> post.to_latent(target, initial).shape
        torch.Size([1, 3, 4, 4])
        '''
        return super().to_latent(
            crop_pole(target, self.pole_index),
            crop_pole(initial, self.pole_index),
            *args,
            **kwargs,
        )

    def forward(
            self,
            prediction: torch.Tensor,
            initial: torch.Tensor,
            *args: object,
            **kwargs: object,
    ) -> torch.Tensor:
        r'''
        Decode the next state and fill the pole row by extrapolation.

        Parameters
        ----------
        prediction : torch.Tensor
            Latent residual of shape ``(B, C, X, Y - 1)``.
        initial : torch.Tensor
            Initial state of shape ``(B, V, L, X, Y)``.

        Returns
        -------
        torch.Tensor
            Next state of shape ``(B, V, L, X, Y)``; its pole row is
            ``2 * row_1 - row_2`` of the decoded state.

        Examples
        --------
        >>> post(prediction, initial).shape
        torch.Size([1, 2, 2, 4, 5])
        '''
        state = super().forward(
            prediction,
            crop_pole(initial, self.pole_index),
            *args,
            **kwargs,
        )
        return extrapolate_pole(state, self.pole_index)
