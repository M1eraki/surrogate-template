#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Full-grid data interface for the pole-cropped GeoArches model.'''

import torch

from .geoarches_det_forecast_module import GeoArchesDetForecastModule
from .geoarches_det_train_module import GeoArchesDetTrainModule
from .pole_cropped_processing import crop_pole, extrapolate_pole
from .pole_cropped_train_module import _crop_lat_weights, _load_lat_values


class _PoleCroppedGeoArches:
    r'''Align current fields, targets and loss weights on one grid.'''

    def _init_geoarches_det_base(self, **kwargs) -> None:
        super()._init_geoarches_det_base(**kwargs)
        if self.use_weatherbench_lat_coeffs:
            lat = _load_lat_values(self.stats_path, "lat_values")
            if lat.numel() != self.network.raw_grid_shape[1]:
                raise ValueError("Latitude statistics do not match the grid.")
            self.lat_weights = _crop_lat_weights(
                self.lat_weights.flatten(),
                lat,
                self.network.pole_index,
                self.network.expected_pole_lat,
            ).view(1, 1, 1, 1, -1)

    def _normalize_truth_to_grouped(
            self,
            truth: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if truth.shape[-2:] != self.network.raw_grid_shape:
            raise ValueError(
                f"Expected full lon/lat grid {self.network.raw_grid_shape}, "
                f"got {tuple(truth.shape[-2:])}."
            )
        return super()._normalize_truth_to_grouped(
            crop_pole(truth, self.network.pole_index),
        )


class GeoArchesDetSwinTrainModule(
    _PoleCroppedGeoArches,
    GeoArchesDetTrainModule,
):
    r'''Train the grouped next-state predictor on 240 by 120 cells.'''

    def on_train_start(self) -> None:
        self._ema_step = self.global_step

    def on_train_batch_end(self, *args, **kwargs) -> None:
        r'''Apply the original EMA decay once per optimizer update.'''
        if self.global_step != self._ema_step:
            super().on_train_batch_end(*args, **kwargs)
            self._ema_step = self.global_step


class GeoArchesDetSwinForecastModule(
    _PoleCroppedGeoArches,
    GeoArchesDetForecastModule,
):
    r'''Restore the missing latitude for each autoregressive output.'''

    def _grouped_to_channels(
            self,
            surface: torch.Tensor,
            level: torch.Tensor,
    ) -> torch.Tensor:
        # Linear extrapolation commutes with per-channel denormalization.
        # Leave unused slots in the original full-grid template untouched.
        channels = super()._grouped_to_channels(surface, level)
        return extrapolate_pole(channels, self.network.pole_index)
