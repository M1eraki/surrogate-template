#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''GeoArches deterministic model on a pole-cropped 1.5 degree grid.'''

from typing import Sequence

import torch

from .geoarches_det_network import (
    ArchesWeatherCondBackbone,
    GeoArchesDetNetwork,
)
from .geoarches_swin_layers import GeoArchesSwinStage
from .token_coords import (
    build_token_mesh_features,
    drop_pole_latitude,
    resolve_grid_coords,
)


class GeoArchesDetSwinNetwork(GeoArchesDetNetwork):
    r'''Grouped GeoArches network with horizontal shifted windows.'''

    def __init__(
            self,
            raw_grid_shape: Sequence[int] = (240, 121),
            pole_index: int = 0,
            expected_pole_lat: float = -90.0,
            hires_rope_max_l: int = 26,
            lowres_rope_max_l: int = 13,
            **kwargs,
    ) -> None:
        self.raw_grid_shape = tuple(raw_grid_shape)
        self.pole_index = pole_index
        self.expected_pole_lat = expected_pole_lat
        # Older saved Swin configs used one degree for both scales.
        self.hires_rope_max_l = kwargs.get("rope_max_l", hires_rope_max_l)
        self.lowres_rope_max_l = kwargs.get("rope_max_l", lowres_rope_max_l)
        n_lon, n_lat = self.raw_grid_shape
        if n_lon % 4 or (n_lat - 1) % 4:
            raise ValueError("Cropped grid axes must be divisible by 4.")
        if tuple(kwargs.get("patch_size", (2, 2, 2))) != (2, 2, 2):
            raise ValueError("GeoArches Swin requires 2x2x2 patches.")
        kwargs.setdefault("use_constant_masks", False)
        kwargs.setdefault("first_interaction_layer", None)
        kwargs.setdefault("depth_multiplier", 1)
        kwargs.setdefault("spatial_pos_encoding", "spherical_rope")
        kwargs.setdefault("use_shift", True)
        for stage, size in enumerate((12, 6, 6, 12), start=1):
            kwargs.setdefault(f"window_size_stage{stage}", (1, size, size))
        super().__init__(
            img_size=(13, n_lon, n_lat - 1),
            tensor_size=(8, n_lon // 2, (n_lat - 1) // 2),
            raw_spatial_size=(n_lat, n_lon),
            **kwargs,
        )

    def _make_backbone(self, **kwargs) -> ArchesWeatherCondBackbone:
        lat, lon = resolve_grid_coords(
            self.raw_grid_shape, kwargs["coord_source_path"],
        )
        lat = drop_pole_latitude(lat, self.pole_index, self.expected_pole_lat)
        meshes = (
            build_token_mesh_features(
                lat, lon, n_pool=1, max_l=self.hires_rope_max_l,
            ),
            build_token_mesh_features(
                lat, lon, n_pool=2, max_l=self.lowres_rope_max_l,
            ),
        )
        # Checkpoint individual blocks at both scales instead of nesting
        # them inside the original third-stage checkpoint.
        return ArchesWeatherCondBackbone(
            stage_cls=GeoArchesSwinStage,
            rope_meshes=meshes,
            checkpoint_blocks=kwargs.pop("gradient_checkpointing"),
            **kwargs,
        )

    def forward(
            self,
            surface: torch.Tensor,
            level: torch.Tensor,
            **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_lon, n_lat = self.raw_grid_shape
        grid = (n_lon, n_lat - 1)
        if surface.shape[-2:] != grid or level.shape[-2:] != grid:
            raise ValueError(f"Expected pole-cropped lon/lat grid {grid}.")
        return super().forward(surface, level, **kwargs)
