#!/bin/env python
# -*- coding: utf-8 -*-

r'''Geoarches flow training module using offline deterministic predictions.'''

from __future__ import annotations

from typing import Any, Iterable, Optional

import torch

from .geoarches_flow_base import GeoArchesFlowBase
from .geoarches_det_train_module import GeoArchesDetTrainModule
from .train_module import TrainingModule
from MyModel.pipelines import PostPipeline, PrePipeline


__all__ = ["GeoArchesFlowTrainModule"]


class GeoArchesFlowTrainModule(
    GeoArchesFlowBase,
    TrainingModule,
):
    r'''Train geoarches gen/flow on ``next_state - pred_state``.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            state_key: str = "truth",
            pred_state_key: str = "pred_state",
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
            betas: tuple[float, float] = (0.9, 0.98),
            **kwargs: Any,
    ) -> None:
        if use_prev:
            raise ValueError(
                "GeoArchesFlowTrainModule keeps geoarches conditional=det "
                "behavior and does not concatenate prev_state."
            )
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
            **kwargs,
        )
        self.pred_state_key = str(pred_state_key)
        self.betas = (
            float(betas[0]),
            float(betas[1]),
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

    def on_train_end(self) -> None:
        r'''Skip EMA batch-norm refresh; this model does not use batch norm.'''
        return None

    def estimate_loss(
            self,
            batch: dict[str, Any],
            prefix: str = "train",
    ) -> dict[str, torch.Tensor]:
        if self.state_key not in batch:
            raise KeyError(
                f"Batch does not contain {self.state_key!r}. "
                f"Available keys: {list(batch.keys())}"
            )
        if self.pred_state_key not in batch:
            raise KeyError(
                f"Batch does not contain offline deterministic "
                f"prediction {self.pred_state_key!r}."
            )

        truth = batch[self.state_key]
        _, current_truth, target_truth = self._split_window(truth)
        pred_truth = batch[self.pred_state_key]
        if pred_truth.ndim != 5:
            raise ValueError(
                "Expected pred_state shape (B, V, L, Lon, Lat), got "
                f"{tuple(pred_truth.shape)}."
            )

        current_surface, current_level = (
            self._normalize_truth_to_grouped(current_truth)
        )
        pred_surface, pred_level = (
            self._normalize_truth_to_grouped(pred_truth)
        )
        target_surface, target_level = (
            self._normalize_truth_to_grouped(target_truth)
        )
        residual_surface = target_surface - pred_surface
        residual_level = target_level - pred_level

        timesteps, sigmas = self._sample_train_timesteps(
            batch_size=truth.shape[0],
            device=current_surface.device,
        )
        sigma_surface = self._sigma_view(sigmas, residual_surface)
        sigma_level = self._sigma_view(sigmas, residual_level)
        noise_surface = torch.randn_like(residual_surface)
        noise_level = torch.randn_like(residual_level)
        noisy_surface = (
            noise_surface * sigma_surface
            + residual_surface * (1.0 - sigma_surface)
        )
        noisy_level = (
            noise_level * sigma_level
            + residual_level * (1.0 - sigma_level)
        )

        if self.prediction_type == "sample":
            target_flow_surface = residual_surface
            target_flow_level = residual_level
        else:
            target_flow_surface = noise_surface - residual_surface
            target_flow_level = noise_level - residual_level

        batch_time = batch.get(self.time_key)
        current_time = self._current_time_from_window(
            batch_time,
            input_steps=truth.shape[1] - 1,
        )
        pred_flow_surface, pred_flow_level = (
            self._network_flow_prediction(
                current_surface=current_surface,
                current_level=current_level,
                pred_surface=pred_surface,
                pred_level=pred_level,
                noisy_surface=noisy_surface,
                noisy_level=noisy_level,
                timesteps=timesteps,
                current_time=current_time,
                is_sampling=False,
            )
        )
        total_loss, surface_loss, level_loss = (
            self._weighted_loss(
                pred_surface=pred_flow_surface,
                pred_level=pred_flow_level,
                target_surface=target_flow_surface,
                target_level=target_flow_level,
            )
        )
        self._log_losses(
            prefix=prefix,
            total_loss=total_loss,
            surface_loss=surface_loss,
            level_loss=level_loss,
            batch_size=truth.shape[0],
        )
        return {"loss": total_loss}

    configure_optimizers = GeoArchesDetTrainModule.configure_optimizers
