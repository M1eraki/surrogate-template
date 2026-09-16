"""Project-specific tensor preparation plus Flow optimizer utilities."""

from typing import Tuple

import torch

from flow_train.utils import split_wd_params
from MyModel.pipelines import PostPipeline, PrePipeline


def process_inputs(
    states_surface: torch.Tensor,
    states_levels: torch.Tensor,
    pre_pipeline: PrePipeline,
) -> torch.Tensor:
    r'''Convert surface and level histories into network input channels.'''
    processed_surface = pre_pipeline["states_surface"](states_surface)
    processed_surface = processed_surface.reshape(
        processed_surface.size(0), -1, *processed_surface.shape[-2:]
    )
    processed_levels = pre_pipeline["states_levels"](states_levels)
    processed_levels = processed_levels.reshape(
        processed_levels.size(0), -1, *processed_levels.shape[-2:]
    )
    return torch.cat([processed_surface, processed_levels], dim=1)


def preprocess_data(
    states_surface: torch.Tensor,
    states_levels: torch.Tensor,
    pre_pipeline: PrePipeline,
    post_pipeline: PostPipeline,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r'''Prepare network inputs and latent surface/level training targets.'''
    input_surface, target_surface = states_surface.split(
        (states_surface.size(1) - 1, 1), dim=1
    )
    input_levels, target_levels = states_levels.split(
        (states_levels.size(1) - 1, 1), dim=1
    )
    input_tensor = process_inputs(
        states_surface=input_surface,
        states_levels=input_levels,
        pre_pipeline=pre_pipeline,
    )
    latent_surface = post_pipeline["states_surface"].to_latent(
        target_surface.squeeze(1), initial=input_surface[:, -1]
    )
    latent_levels = post_pipeline["states_levels"].to_latent(
        target_levels.squeeze(1), initial=input_levels[:, -1]
    )
    return input_tensor, latent_surface, latent_levels


__all__ = ["preprocess_data", "process_inputs", "split_wd_params"]
