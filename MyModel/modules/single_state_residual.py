#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Reusable modules for single-state residual prediction models.'''

# System modules
import logging
from typing import Any, Dict, Iterable, Optional

# External modules
import torch

# Internal modules
from flow_core.inference import InferenceModule
from flow_train import TrainingModule
from MyModel.pipelines import PostPipeline, PrePipeline


main_logger = logging.getLogger(__name__)


__all__ = [
    "SingleStateResidualTrainingModule",
    "SingleStateResidualForecastModule",
]


def _load_lat_weights(
        lat_weights: Optional[Iterable[float]],
        lat_weights_path: Optional[str],
        lat_weights_key: str,
) -> Optional[torch.Tensor]:
    r'''Load latitude weights from config values or a stats file.'''
    if lat_weights is not None:
        return torch.as_tensor(lat_weights, dtype=torch.float32)
    if lat_weights_path is None:
        return None
    try:
        stats = torch.load(
            lat_weights_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        stats = torch.load(
            lat_weights_path,
            map_location="cpu",
        )
    if lat_weights_key not in stats:
        raise ValueError(
            f"'{lat_weights_key}' not found in "
            f"{lat_weights_path}."
        )
    return torch.as_tensor(
        stats[lat_weights_key],
        dtype=torch.float32,
    )


class SingleStateResidualTrainingModule(TrainingModule):
    r'''Training module for one state tensor and residual targets.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            state_key: str,
            pipeline_key: Optional[str] = None,
            lat_weights: Optional[Iterable[float]] = None,
            lat_weights_path: Optional[str] = None,
            lat_weights_key: str = "lat_weights",
            latitude_dim: int = -1,
            loss_pow: int = 2,
            loss_type: str = "lat_mse_simple",
            level_variable_indices: Optional[Iterable[int]] = None,
            surface_variable_indices: Optional[Iterable[int]] = None,
            level_count: int = 13,
            betas: tuple[float, float] = (0.9, 0.99),
            **kwargs: Any,
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
            **kwargs,
        )
        self.betas = (float(betas[0]), float(betas[1]))
        self.state_key = state_key
        self.pipeline_key = (
            state_key if pipeline_key is None else pipeline_key
        )
        self.latitude_dim = int(latitude_dim)
        self.loss_pow = int(loss_pow)
        self.loss_type = str(loss_type).strip().lower()
        self.level_variable_indices = tuple(
            int(idx) for idx in (level_variable_indices or ())
        )
        self.surface_variable_indices = tuple(
            int(idx) for idx in (surface_variable_indices or ())
        )
        self.level_count = int(level_count)
        valid_loss_types = {
            "lat_mse_simple",
            "lat_mse_split_level_surface",
        }
        if self.loss_type not in valid_loss_types:
            raise ValueError(
                f"Unsupported loss_type={loss_type!r}. "
                f"Choose from {sorted(valid_loss_types)}."
            )
        if self.loss_type == "lat_mse_split_level_surface":
            if not self.level_variable_indices:
                raise ValueError(
                    "level_variable_indices must be configured when "
                    "loss_type='lat_mse_split_level_surface'."
                )
            if not self.surface_variable_indices:
                raise ValueError(
                    "surface_variable_indices must be configured when "
                    "loss_type='lat_mse_split_level_surface'."
                )
            if self.level_count <= 0:
                raise ValueError(
                    f"level_count must be positive, got {self.level_count}."
                )
        loaded_weights = _load_lat_weights(
            lat_weights=lat_weights,
            lat_weights_path=lat_weights_path,
            lat_weights_key=lat_weights_key,
        )
        if loaded_weights is None:
            self.lat_weights = None
        else:
            self.register_buffer(
                "lat_weights",
                loaded_weights,
            )

    def configure_optimizers(self) -> Dict[str, Any]:
        r'''Use Flow's optimizer schedule with the configured AdamW betas.'''
        config = super().configure_optimizers()
        for group in config["optimizer"].param_groups:
            group["betas"] = self.betas
        return config

    def _weight_error(
            self,
            error: torch.Tensor,
    ) -> torch.Tensor:
        r'''Apply optional latitude weighting and reduce to a mean.'''
        if getattr(self, "lat_weights", None) is None:
            return error.mean()

        weights = self.lat_weights
        if weights.ndim == 1:
            lat_dim = (
                self.latitude_dim
                if self.latitude_dim >= 0
                else error.ndim + self.latitude_dim
            )
            view_shape = [1] * error.ndim
            view_shape[lat_dim] = weights.numel()
            weights = weights.view(*view_shape)
        else:
            while weights.ndim < error.ndim:
                weights = weights.unsqueeze(0)
        return (error * weights).mean()

    def _split_level_surface_error(
            self,
            error: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Split flattened residual error into level and surface groups.'''
        level_channels = len(self.level_variable_indices) * self.level_count
        surface_channels = len(self.surface_variable_indices)
        expected_channels = level_channels + surface_channels
        if error.ndim < 3:
            raise ValueError(
                "Expected residual error with channel dimension, got "
                f"shape {tuple(error.shape)}."
            )
        if error.size(1) != expected_channels:
            raise ValueError(
                "Residual channel count does not match split loss config: "
                f"got {error.size(1)}, expected {expected_channels} "
                f"({level_channels} level + {surface_channels} surface)."
            )
        level_error = error[:, :level_channels]
        surface_error = error[:, level_channels:]
        return level_error, surface_error

    def _estimate_residual_loss(
            self,
            error: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        r'''Estimate total loss and optional level/surface components.'''
        if self.loss_type == "lat_mse_simple":
            loss = self._weight_error(error)
            return {"loss": loss}

        if self.loss_type == "lat_mse_split_level_surface":
            level_error, surface_error = self._split_level_surface_error(
                error
            )
            level_loss = self._weight_error(level_error)
            surface_loss = self._weight_error(surface_error)
            total_loss = level_loss + surface_loss
            return {
                "loss": total_loss,
                "level_loss": level_loss,
                "surface_loss": surface_loss,
            }

        raise RuntimeError(f"Unexpected loss_type={self.loss_type!r}.")

    def _log_residual_losses(
            self,
            losses: dict[str, torch.Tensor],
            prefix: str,
            batch_size: int,
    ) -> None:
        r'''Log total and split residual losses.'''
        common_kwargs = {
            "on_step": (prefix == "train"),
            "on_epoch": True,
            "sync_dist": True,
            "batch_size": batch_size,
        }
        self.log(
            f"{prefix}/loss",
            losses["loss"],
            prog_bar=(prefix != "train"),
            **common_kwargs,
        )
        if "level_loss" not in losses or "surface_loss" not in losses:
            return
        self.log(
            f"{prefix}/loss_total",
            losses["loss"],
            prog_bar=False,
            **common_kwargs,
        )
        self.log(
            f"{prefix}/loss_level",
            losses["level_loss"],
            prog_bar=(prefix != "train"),
            **common_kwargs,
        )
        self.log(
            f"{prefix}/loss_surface",
            losses["surface_loss"],
            prog_bar=(prefix != "train"),
            **common_kwargs,
        )

    def estimate_loss(
            self,
            batch: Dict[str, Any],
            prefix: str = "train",
    ) -> Dict[str, Any]:
        r'''Estimate the residual prediction loss for one batch.'''
        if self.state_key not in batch:
            raise KeyError(
                f"Batch does not contain '{self.state_key}'. "
                f"Available keys: {list(batch.keys())}"
            )

        state = batch[self.state_key]
        if state.ndim < 3 or state.shape[1] < 2:
            raise ValueError(
                f"Expected at least two time steps for "
                f"'{self.state_key}', got shape "
                f"{tuple(state.shape)}."
            )

        input_window = state[:, :-1]
        initial = input_window[:, -1]
        target = state[:, -1]
        input_tensor = self.pre_pipeline[self.pipeline_key](
            input_window
        )
        latent_target = self.post_pipeline[
            self.pipeline_key
        ].to_latent(
            target=target,
            initial=initial,
        )
        prediction = self.network(input_tensor)
        error = (prediction - latent_target).abs().pow(
            self.loss_pow
        )
        losses = self._estimate_residual_loss(error)
        self._log_residual_losses(
            losses=losses,
            prefix=prefix,
            batch_size=state.size(0),
        )
        return losses


class SingleStateResidualForecastModule(InferenceModule):
    r'''Forecast module for one autoregressive residual state.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            state_key: str,
            pipeline_key: Optional[str] = None,
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
        )
        self.state_key = state_key
        self.pipeline_key = (
            state_key if pipeline_key is None else pipeline_key
        )

    def forward(
            self,
            **kwargs: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        r'''Advance the configured state by one forecast step.'''
        if self.state_key not in kwargs:
            raise KeyError(
                f"Forecast inputs do not contain "
                f"'{self.state_key}'."
            )
        state = kwargs[self.state_key]
        input_tensor = self.pre_pipeline[self.pipeline_key](
            state
        )
        prediction = self.network(input_tensor)
        next_state = self.post_pipeline[self.pipeline_key](
            prediction=prediction,
            initial=state[:, -1],
        )
        return (next_state[:, None],)
