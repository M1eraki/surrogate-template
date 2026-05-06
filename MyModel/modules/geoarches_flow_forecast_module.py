#!/bin/env python
# -*- coding: utf-8 -*-

r'''Geoarches flow forecast module with online deterministic ensemble mean.'''

from __future__ import annotations

from typing import Iterable, Optional

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

from .forecast_module import ForecastModule
from .geoarches_det_avg_forecast_module import (
    GeoArchesDetAvgForecastModule,
)
from .geoarches_flow_base import GeoArchesFlowBase
from MyModel.pipelines import PostPipeline, PrePipeline


__all__ = ["GeoArchesFlowForecastModule"]


def _maybe_instantiate(value):
    if isinstance(value, DictConfig):
        return instantiate(value)
    return value


class GeoArchesFlowForecastModule(
    GeoArchesFlowBase,
    ForecastModule,
):
    r'''Sample gen/flow residuals and add them to AvgModule det predictions.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            det_ckpt_paths: Iterable[str],
            det_network: Optional[object] = None,
            det_pre_pipeline: Optional[object] = None,
            det_post_pipeline: Optional[object] = None,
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
            num_train_timesteps: int = 1000,
            scheduler: str = "flow",
            prediction_type: str = "sample",
            conditional: str = "det",
            learn_residual: str = "pred",
            sd3_timestep_sampling: bool = True,
            integration_steps: int = 25,
            noise_std: float = 1.0,
            s_churn: float = 0.0,
    ) -> None:
        if use_prev:
            raise ValueError(
                "GeoArchesFlowForecastModule keeps geoarches conditional=det "
                "behavior and does not concatenate prev_state."
            )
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
        self._init_geoarches_flow_base(
            num_train_timesteps=num_train_timesteps,
            scheduler=scheduler,
            prediction_type=prediction_type,
            conditional=conditional,
            learn_residual=learn_residual,
            sd3_timestep_sampling=sd3_timestep_sampling,
            integration_steps=integration_steps,
            noise_std=noise_std,
            s_churn=s_churn,
        )
        if det_network is None:
            raise ValueError(
                "det_network must be provided so online AvgModule "
                "uses the deterministic geoarches_det architecture."
            )
        det_network = _maybe_instantiate(det_network)
        det_pre_pipeline = (
            pre_pipeline
            if det_pre_pipeline is None
            else _maybe_instantiate(det_pre_pipeline)
        )
        det_post_pipeline = (
            post_pipeline
            if det_post_pipeline is None
            else _maybe_instantiate(det_post_pipeline)
        )
        det_ensemble = GeoArchesDetAvgForecastModule(
            network=det_network,
            pre_pipeline=det_pre_pipeline,
            post_pipeline=det_post_pipeline,
            det_ckpt_paths=det_ckpt_paths,
            det_load_ema=det_load_ema,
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
        det_ensemble.eval()
        det_ensemble.requires_grad_(False)
        self._det_ensemble_holder = [det_ensemble]

    @property
    def det_ensemble(self) -> GeoArchesDetAvgForecastModule:
        return self._det_ensemble_holder[0]

    def _compute_det_prediction(
            self,
            kwargs: dict[str, torch.Tensor],
            truth: torch.Tensor,
    ) -> torch.Tensor:
        r'''Run the deterministic AvgModule prediction for one step.'''
        det_kwargs = dict(kwargs)
        batch_time = det_kwargs.get(self.time_key)
        if batch_time is not None and batch_time.ndim >= 2:
            det_kwargs[self.time_key] = batch_time[:, :truth.shape[1]]
        self.det_ensemble.to(device=truth.device, dtype=truth.dtype)
        return self.det_ensemble(**det_kwargs)[0][:, 0]

    def _sample_residual(
            self,
            *,
            current_surface: torch.Tensor,
            current_level: torch.Tensor,
            pred_surface: torch.Tensor,
            pred_level: torch.Tensor,
            current_time: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Sample residual with the flow scheduler.'''
        scheduler = self.inference_scheduler
        scheduler.set_timesteps(self.integration_steps)
        noisy_surface = self.noise_std * torch.randn_like(pred_surface)
        noisy_level = self.noise_std * torch.randn_like(pred_level)

        for timestep in scheduler.timesteps.to(current_surface.device):
            timesteps = torch.full(
                (current_surface.shape[0],),
                float(timestep),
                device=current_surface.device,
                dtype=current_surface.dtype,
            )
            model_surface, model_level = (
                self._network_flow_prediction(
                    current_surface=current_surface,
                    current_level=current_level,
                    pred_surface=pred_surface,
                    pred_level=pred_level,
                    noisy_surface=noisy_surface,
                    noisy_level=noisy_level,
                    timesteps=timesteps,
                    current_time=current_time,
                    is_sampling=True,
                )
            )
            noisy_surface, noisy_level = (
                self._scheduler_step_grouped(
                    scheduler=scheduler,
                    timestep=timestep,
                    model_surface=model_surface,
                    model_level=model_level,
                    noisy_surface=noisy_surface,
                    noisy_level=noisy_level,
                )
            )
        return noisy_surface.detach(), noisy_level.detach()

    def forward(
            self,
            **kwargs: torch.Tensor,
    ) -> tuple[torch.Tensor]:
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
        if truth.shape[1] < 1:
            raise ValueError("Expected at least one input step.")

        current_truth = truth[:, -1]
        pred_truth = self._compute_det_prediction(
            dict(kwargs),
            truth,
        )
        current_surface, current_level = (
            self._normalize_truth_to_grouped(current_truth)
        )
        pred_surface, pred_level = (
            self._normalize_truth_to_grouped(pred_truth)
        )
        batch_time = kwargs.get(self.time_key)
        current_time = self._current_time_from_window(
            batch_time,
            input_steps=truth.shape[1],
        )
        residual_surface, residual_level = self._sample_residual(
            current_surface=current_surface,
            current_level=current_level,
            pred_surface=pred_surface,
            pred_level=pred_level,
            current_time=current_time,
        )
        next_surface = pred_surface + residual_surface
        next_level = pred_level + residual_level
        next_truth = self._denormalize_grouped_to_truth(
            surface=next_surface,
            level=next_level,
            template_truth=current_truth,
        )
        return (next_truth[:, None],)
