#!/bin/env python
# -*- coding: utf-8 -*-

r'''Average several geoarches deterministic forecast modules.'''

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Iterable, Optional

import torch

from .geoarches_det_forecast_module import GeoArchesDetForecastModule
from MyModel.forecast.checkpoint import _prepare_checkpoint_state_dict
from MyModel.pipelines import PostPipeline, PrePipeline


__all__ = [
    "GeoArchesDetAvgForecastModule",
    "load_geoarches_det_forecast_weights",
]


def load_geoarches_det_forecast_weights(
        module: torch.nn.Module,
        ckpt_path: str,
        load_ema: bool = True,
) -> None:
    r'''Load deterministic training weights into a forecast module.'''
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(
            f"Deterministic checkpoint not found: {ckpt_path}"
        )
    try:
        checkpoint = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=True,
        )
    except Exception:
        checkpoint = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False,
        )
    state_dict = _prepare_checkpoint_state_dict(
        checkpoint=checkpoint,
        forecast_module=module,
        load_ema=load_ema,
    )
    module.load_state_dict(state_dict, strict=False)


class GeoArchesDetAvgForecastModule(GeoArchesDetForecastModule):
    r'''
    Forecast module matching geoarches ``AvgModule`` output averaging.

    The first deterministic checkpoint is loaded into ``self.network``.
    Additional modules are kept in a plain Python list so their weights are
    not treated as part of the gen/flow checkpoint state.
    '''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            det_ckpt_paths: Iterable[str],
            det_load_ema: bool = True,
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
        det_ckpt_paths = [str(path) for path in det_ckpt_paths]
        if len(det_ckpt_paths) == 0:
            raise ValueError("det_ckpt_paths must contain at least one path.")
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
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
        load_geoarches_det_forecast_weights(
            self,
            det_ckpt_paths[0],
            load_ema=det_load_ema,
        )
        extra_modules = []
        for ckpt_path in det_ckpt_paths[1:]:
            module = GeoArchesDetForecastModule(
                network=deepcopy(network),
                pre_pipeline=pre_pipeline,
                post_pipeline=post_pipeline,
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
            load_geoarches_det_forecast_weights(
                module,
                ckpt_path,
                load_ema=det_load_ema,
            )
            module.eval()
            module.requires_grad_(False)
            extra_modules.append(module)
        self._extra_modules = extra_modules
        self.eval()
        self.requires_grad_(False)

    def _move_extra_modules(
            self,
            *,
            device: torch.device,
            dtype: torch.dtype,
    ) -> None:
        for module in self._extra_modules:
            module.to(device=device, dtype=dtype)

    def forward(
            self,
            **kwargs: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        truth = kwargs[self.state_key]
        self._move_extra_modules(
            device=truth.device,
            dtype=truth.dtype,
        )
        preds = [
            GeoArchesDetForecastModule.forward(
                self,
                **kwargs,
            )[0]
        ]
        for module in self._extra_modules:
            preds.append(module(**kwargs)[0])
        return (torch.stack(preds, dim=0).mean(dim=0),)
