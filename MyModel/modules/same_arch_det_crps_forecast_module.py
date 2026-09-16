#!/bin/env python
# -*- coding: utf-8 -*-
r'''Forecast module for same-arch deterministic-backbone CRPS models.'''

# System modules
import logging
from typing import Optional

# External modules
import torch

# Internal modules
from flow_core.inference import InferenceModule
from MyModel.pipelines import PostPipeline, PrePipeline


main_logger = logging.getLogger(__name__)


class SameArchDetCRPSForecastModule(InferenceModule):
    r'''Sample one residual member per batch row with a CRPS model.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            state_key: str = "truth",
            pipeline_key: Optional[str] = "state",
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
        r'''Advance one step by sampling a noise-conditioned residual.'''
        if self.state_key not in kwargs:
            raise KeyError(
                f"Forecast inputs do not contain '{self.state_key}'."
            )
        state = kwargs[self.state_key]
        if state.ndim < 3 or state.shape[1] < 1:
            raise ValueError(
                f"Expected at least one input time step for "
                f"'{self.state_key}', got shape {tuple(state.shape)}."
            )

        condition = self.pre_pipeline[self.pipeline_key](state)
        noise = torch.randn_like(condition)
        network_input = torch.cat([noise, condition], dim=1)
        prediction = self.network(
            network_input,
            pseudo_time=None,
        )
        next_state = self.post_pipeline[self.pipeline_key](
            prediction=prediction,
            initial=state[:, -1],
        )
        return (next_state[:, None],)
