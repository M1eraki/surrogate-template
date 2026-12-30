"""CNN–Swin–CNN on the pole-cropped SameArch weather grid."""

from typing import Optional, Sequence

import torch
from torch import nn

from .token_coords import drop_pole_latitude, resolve_grid_coords, validate_pole_index
from .transformer_cnn_swin_unet import TransformerCNNSwinUNet


class SameArchCNNSwinUNet(nn.Module):
    """Expose the SameArch deterministic and conditional flow interfaces."""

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
        **network_kwargs,
    ) -> None:
        super().__init__()
        self.level_variable_indices = tuple(level_variable_indices)
        self.surface_variable_indices = tuple(surface_variable_indices)
        self.level_count = level_count
        channels = len(self.level_variable_indices) * level_count + len(self.surface_variable_indices)
        self.n_input = channels if n_input is None else n_input
        self.n_output = channels if n_output is None else n_output
        self.pole_index = validate_pole_index(pole_index)
        self.raw_grid_shape = tuple(raw_grid_shape)
        lat, lon = resolve_grid_coords(
            raw_grid_shape=self.raw_grid_shape, coord_source_path=coord_source_path,
            latitude_name=latitude_name, longitude_name=longitude_name,
        )
        self.model = TransformerCNNSwinUNet(
            n_input=self.n_input, n_output=self.n_output,
            lat_deg=drop_pole_latitude(lat, self.pole_index, expected_pole_lat),
            lon_deg=lon, **network_kwargs,
        )
        self.grid_shape = self.model.grid_shape
        self.use_time = self.model.embedding is not None
        self.n_embedding = self.model.n_embedding

    def forward(
        self, in_tensor: torch.Tensor, pseudo_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.model(in_tensor, pseudo_time=pseudo_time)
