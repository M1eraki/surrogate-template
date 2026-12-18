#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Flow-based forecast module for the same-arch Conv+PixelShuffle transformer.'''

# System modules
import logging
from typing import Iterable

# External modules
import torch

# Internal modules
from flow_core.inference import InferenceModule
from .same_arch_flow_utils import (
    broadcast_channel_stats,
    channels_to_truth,
    expected_channel_count,
    flatten_truth_to_channels,
    load_same_arch_flow_stats,
)
from MyModel.pipelines import PostPipeline, PrePipeline


main_logger = logging.getLogger(__name__)


class SameArchFlowForecastModule(InferenceModule):
    r'''Autoregressively sample residuals with the flow-matching model.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            stats_path: str,
            state_key: str = "truth",
            level_var_indices: Iterable[int] = (
                0, 1, 2, 3, 4, 5,
            ),
            surface_var_indices: Iterable[int] = (
                6, 7, 8, 9,
            ),
            level_count: int = 13,
            surface_level_index: int = 0,
            integration_steps: int = 25,
            noise_variance: float = 1.0,
            epsilon: float = 1e-8,
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
        )
        self.save_hyperparameters(
            ignore=["network", "pre_pipeline", "post_pipeline"]
        )

        if integration_steps <= 0:
            raise ValueError(
                "integration_steps must be positive, got "
                f"{integration_steps}."
            )
        if noise_variance <= 0.0:
            raise ValueError(
                "noise_variance must be positive, got "
                f"{noise_variance}."
            )
        self.state_key = state_key
        self.level_var_indices = tuple(
            int(idx) for idx in level_var_indices
        )
        self.surface_var_indices = tuple(
            int(idx) for idx in surface_var_indices
        )
        self.level_count = int(level_count)
        self.surface_level_index = int(surface_level_index)
        self.integration_steps = int(integration_steps)
        self.noise_variance = float(noise_variance)
        self.noise_std = self.noise_variance ** 0.5
        self.epsilon = float(epsilon)
        self.condition_channels = expected_channel_count(
            level_var_indices=self.level_var_indices,
            surface_var_indices=self.surface_var_indices,
            level_count=self.level_count,
        )

        stats = load_same_arch_flow_stats(stats_path)
        self.register_buffer("in_mean", stats["in_mean"])
        self.register_buffer("in_std", stats["in_std"])
        self.register_buffer("res_mean", stats["res_mean"])
        self.register_buffer("res_std", stats["res_std"])

        if self.in_mean.shape[0] != self.condition_channels:
            raise ValueError(
                f"Stats channel count {self.in_mean.shape[0]} does "
                f"not match expected {self.condition_channels}."
            )
        if getattr(self.network, "n_input", None) != (
            2 * self.condition_channels
        ):
            raise ValueError(
                f"Network n_input={getattr(self.network, 'n_input', None)} "
                f"does not match expected {2 * self.condition_channels}."
            )
        if getattr(self.network, "n_output", None) != (
            self.condition_channels
        ):
            raise ValueError(
                f"Network n_output={getattr(self.network, 'n_output', None)} "
                f"does not match expected {self.condition_channels}."
            )

    def _normalize_input(
            self,
            tensor: torch.Tensor,
    ) -> torch.Tensor:
        in_mean = broadcast_channel_stats(
            self.in_mean,
            tensor,
        )
        in_std = broadcast_channel_stats(
            self.in_std,
            tensor,
        )
        return (tensor - in_mean) / (in_std + self.epsilon)

    def _denormalize_residual(
            self,
            tensor: torch.Tensor,
    ) -> torch.Tensor:
        res_std = broadcast_channel_stats(
            self.res_std,
            tensor,
        )
        res_mean = broadcast_channel_stats(
            self.res_mean,
            tensor,
        )
        return tensor * res_std + res_mean

    def _sample_residual(
            self,
            cond_norm: torch.Tensor,
    ) -> torch.Tensor:
        delta_t = 1.0 / float(self.integration_steps)
        time_grid = torch.linspace(
            0.0,
            1.0,
            steps=self.integration_steps + 1,
            device=cond_norm.device,
            dtype=cond_norm.dtype,
        )[:-1]
        dynamics = torch.randn_like(cond_norm) * self.noise_std

        for t_value in time_grid:
            pseudo_time = torch.full(
                (dynamics.size(0), 1),
                float(t_value),
                device=dynamics.device,
                dtype=dynamics.dtype,
            )
            model_input = torch.cat(
                (dynamics, cond_norm),
                dim=1,
            )
            velocity = self.network(
                model_input,
                pseudo_time=pseudo_time,
            )
            dynamics = dynamics + delta_t * velocity
        return dynamics

    def forward(
            self,
            **kwargs: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        if self.state_key not in kwargs:
            raise KeyError(
                f"Forecast inputs do not contain '{self.state_key}'."
            )
        truth = kwargs[self.state_key]
        if truth.ndim != 6:
            raise ValueError(
                "Expected truth tensor with shape "
                f"(B, T, V, L, X, Y), got {tuple(truth.shape)}."
            )
        if truth.size(1) < 1:
            raise ValueError(
                "Expected at least one input time step."
            )

        current_truth = truth[:, -1]
        current_channels = flatten_truth_to_channels(
            truth=current_truth,
            level_var_indices=self.level_var_indices,
            surface_var_indices=self.surface_var_indices,
            level_count=self.level_count,
            surface_level_index=self.surface_level_index,
        )
        cond_norm = self._normalize_input(current_channels)
        delta_norm = self._sample_residual(cond_norm)
        delta_channels = self._denormalize_residual(
            delta_norm
        )
        next_channels = current_channels + delta_channels
        next_truth = channels_to_truth(
            channels=next_channels,
            level_var_indices=self.level_var_indices,
            surface_var_indices=self.surface_var_indices,
            level_count=self.level_count,
            surface_level_index=self.surface_level_index,
            template_truth=current_truth,
        )
        return (next_truth[:, None],)
