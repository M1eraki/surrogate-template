#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Same-arch wrapper for the Swin U-Net on the 1.5 degree grid.

The wrapper takes the raw grid shape (with both poles), removes the
pole row from the latitude coordinates and builds the network for
the remaining grid. The data itself is cropped by the
``PoleCropped*`` pipeline modules, so the network input has the
pole row already removed.
'''

# System modules
import logging
from typing import Optional, Sequence

# External modules
import torch

# Internal modules
from .token_coords import (
    drop_pole_latitude,
    resolve_grid_coords,
    validate_pole_index,
)
from .transformer_swin_unet import TransformerSwinUNet


main_logger = logging.getLogger(__name__)

__all__ = ["SameArchSwinUNet"]


class SameArchSwinUNet(torch.nn.Module):
    r'''
    Instantiate the Swin U-Net with same-arch channel bookkeeping.

    Parameters
    ----------
    n_input : int, optional, default = None
        Input channels. ``None`` uses the flattened state width
        ``len(level) * level_count + len(surface)``; the flow model
        passes twice that.
    n_output : int, optional, default = None
        Output channels. ``None`` uses the flattened state width.
    level_variable_indices : sequence of int, optional
        Variables with full vertical structure.
    surface_variable_indices : sequence of int, optional
        Variables taken at the surface level.
    level_count : int, optional, default = 13
        Number of pressure levels.
    raw_grid_shape : sequence of int, optional, default = (240, 121)
        Data grid with both poles, ordered as
        ``(longitude, latitude)``.
    coord_source_path : str, optional, default = None
        Zarr store to read the grid coordinates from. ``None``
        builds the equiangular grid with latitudes running from
        -90 to 90, which matches the 1.5 degree WB2 stores.
    latitude_name : str, optional, default = "latitude"
        Latitude coordinate name in ``coord_source_path``.
    longitude_name : str, optional, default = "longitude"
        Longitude coordinate name in ``coord_source_path``.
    pole_index : int, optional, default = 0
        Latitude index of the removed pole row.
    expected_pole_lat : float, optional, default = -90.0
        Latitude the removed row must have.
    **network_kwargs : dict
        Remaining arguments of :class:`TransformerSwinUNet`, such
        as ``hires_features``, ``window_size`` or ``use_time``.

    Attributes
    ----------
    n_input : int
        Input channels.
    n_output : int
        Output channels.
    grid_shape : Tuple[int, int]
        Network grid without the pole row, ``(n_lon, n_lat)``.
    use_time : bool
        Whether ``pseudo_time`` is embedded.
    n_embedding : int
        Width of the time embedding.

    Raises
    ------
    ValueError
        If ``pole_index`` is invalid, the pole latitude does not
        match, or the network rejects its configuration.

    Examples
    --------
    >>> net = SameArchSwinUNet()
    >>> net(torch.randn(1, 82, 240, 120)).shape
    torch.Size([1, 82, 240, 120])
    '''

    def __init__(
            self,
            n_input: Optional[int] = None,
            n_output: Optional[int] = None,
            level_variable_indices: Sequence[int] = (0, 1, 2, 3, 4, 5),
            surface_variable_indices: Sequence[int] = (6, 7, 8, 9),
            level_count: int = 13,
            raw_grid_shape: Sequence[int] = (240, 121),
            coord_source_path: Optional[str] = None,
            latitude_name: str = "latitude",
            longitude_name: str = "longitude",
            pole_index: int = 0,
            expected_pole_lat: float = -90.0,
            **network_kwargs: object,
    ) -> None:
        super().__init__()
        self.level_variable_indices = tuple(
            int(idx) for idx in level_variable_indices
        )
        self.surface_variable_indices = tuple(
            int(idx) for idx in surface_variable_indices
        )
        self.level_count = int(level_count)
        state_channels = (
            len(self.level_variable_indices) * self.level_count
            + len(self.surface_variable_indices)
        )
        self.n_input = int(
            state_channels if n_input is None else n_input
        )
        self.n_output = int(
            state_channels if n_output is None else n_output
        )
        self.pole_index = validate_pole_index(pole_index)
        self.raw_grid_shape = tuple(int(size) for size in raw_grid_shape)

        lat_deg, lon_deg = resolve_grid_coords(
            raw_grid_shape=self.raw_grid_shape,
            coord_source_path=coord_source_path,
            latitude_name=latitude_name,
            longitude_name=longitude_name,
        )
        lat_deg = drop_pole_latitude(
            lat_deg,
            pole_index=self.pole_index,
            expected_pole_lat=expected_pole_lat,
        )
        self.model = TransformerSwinUNet(
            n_input=self.n_input,
            n_output=self.n_output,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            **network_kwargs,
        )
        self.grid_shape = self.model.grid_shape
        self.use_time = self.model.embedding is not None
        self.n_embedding = self.model.n_embedding

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r'''
        Forward to the wrapped Swin U-Net.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Input of shape ``(B, n_input, n_lon, n_lat)`` without
            the pole row.
        pseudo_time : torch.Tensor, optional, default = None
            Flow-matching time of shape ``(B, 1)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(B, n_output, n_lon, n_lat)``.

        Examples
        --------
        >>> net(torch.randn(1, 82, 240, 120)).shape
        torch.Size([1, 82, 240, 120])
        '''
        return self.model(in_tensor, pseudo_time=pseudo_time)
