"""SameArch atmospheric channels and pole handling for single-scale Swin."""

from typing import Optional, Sequence

import torch

from .token_coords import drop_pole_latitude, resolve_grid_coords, validate_pole_index
from .transformer_swin import TransformerSwin


class SameArchSwin(torch.nn.Module):
    """Wrap the constant-resolution backbone on the pole-cropped grid."""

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
        self.model = TransformerSwin(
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
        Forward to the single-resolution Swin.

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
