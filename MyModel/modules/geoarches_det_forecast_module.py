#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Forecast module for the geoarches deterministic line.'''

from __future__ import annotations

from typing import Iterable, Optional

import torch

from flow_core.inference import InferenceModule
from .geoarches_det_base import GeoArchesDetBase
from MyModel.pipelines import PostPipeline, PrePipeline


__all__ = ["GeoArchesDetForecastModule"]


class GeoArchesDetForecastModule(
    GeoArchesDetBase,
    InferenceModule,
):
    r'''Single-step forecast module for direct geoarches next-state prediction.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            state_key: str = "truth",
            stats_path: str = "",
            time_key: str = "time",
            time_units: Optional[str] = None,
            time_calendar: Optional[str] = None,
            use_time_cond: bool = True,
            use_prev: bool = False,
            cond_dim: int = 256,
            level_variable_indices: Iterable[int] = (0, 1, 2, 3, 4, 5),
            surface_variable_indices: Iterable[int] = (6, 7, 8, 9),
            level_count: int = 13,
            surface_level_index: int = 0,
            loss_pow: int = 2,
            use_weatherbench_lat_coeffs: bool = True,
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
        )
        self._init_geoarches_det_base(
            state_key=state_key,
            stats_path=stats_path,
            time_key=time_key,
            time_units=time_units,
            time_calendar=time_calendar,
            use_time_cond=use_time_cond,
            use_prev=use_prev,
            cond_dim=cond_dim,
            level_variable_indices=level_variable_indices,
            surface_variable_indices=surface_variable_indices,
            level_count=level_count,
            surface_level_index=surface_level_index,
            loss_pow=loss_pow,
            use_weatherbench_lat_coeffs=use_weatherbench_lat_coeffs,
        )

    def forward(
            self,
            **kwargs: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        r'''Advance the truth tensor by one direct next-state step.'''
        if self.state_key not in kwargs:
            raise KeyError(
                f"Forecast inputs do not contain {self.state_key!r}."
            )
        truth = kwargs[self.state_key]
        if truth.ndim != 6:
            raise ValueError(
                "Expected truth input with shape "
                "(B, T, V, L, Lon, Lat), got "
                f"{tuple(truth.shape)}."
            )
        required_steps = 2 if self.use_prev else 1
        if truth.shape[1] < required_steps:
            raise ValueError(
                f"Expected at least {required_steps} input step(s), "
                f"got shape {tuple(truth.shape)}."
            )

        current_truth = truth[:, -1]
        prev_truth = truth[:, -2] if self.use_prev else None
        current_surface, current_level = (
            self._normalize_truth_to_grouped(current_truth)
        )
        if prev_truth is None:
            prev_surface = None
            prev_level = None
        else:
            prev_surface, prev_level = (
                self._normalize_truth_to_grouped(prev_truth)
            )

        batch_time = kwargs.get(self.time_key)
        current_time = (
            batch_time[:, -1]
            if batch_time is not None else None
        )
        cond_emb = self._build_cond_emb(
            current_time,
            batch_size=truth.shape[0],
            device=current_surface.device,
            dtype=current_surface.dtype,
        )
        pred_surface, pred_level = self.network(
            surface=current_surface,
            level=current_level,
            prev_surface=prev_surface,
            prev_level=prev_level,
            cond_emb=cond_emb,
        )
        next_truth = self._denormalize_grouped_to_truth(
            surface=pred_surface,
            level=pred_level,
            template_truth=current_truth,
        )
        return (next_truth[:, None],)
