#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Reusable modules for single-state residual prediction models.'''

# System modules
import logging
from typing import Any, Dict, Iterable, Optional

# External modules
import torch

# Internal modules
from .forecast_module import ForecastModule
from .train_module import TrainingModule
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
            **kwargs: Any,
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
            **kwargs,
        )
        self.state_key = state_key
        self.pipeline_key = (
            state_key if pipeline_key is None else pipeline_key
        )
        self.latitude_dim = int(latitude_dim)
        self.loss_pow = int(loss_pow)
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
        loss = self._weight_error(error)
        self.log(
            f"{prefix}/loss",
            loss,
            on_step=(prefix == "train"),
            on_epoch=True,
            prog_bar=(prefix != "train"),
            sync_dist=True,
            batch_size=state.size(0),
        )
        return {"loss": loss}


class SingleStateResidualForecastModule(ForecastModule):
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
