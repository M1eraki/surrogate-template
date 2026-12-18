#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Same-arch training module built on the generic residual adapter.'''

# System modules
import logging
from typing import Any, Iterable, Optional

# External modules
import torch

# Internal modules
from .single_state_residual import (
    SingleStateResidualTrainingModule,
)
from MyModel.pipelines import PostPipeline, PrePipeline


main_logger = logging.getLogger(__name__)


class SameArchTrainModule(
    SingleStateResidualTrainingModule
):
    r'''Concrete training module for the same-arch transformer.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            state_key: str = "geopotential",
            pipeline_key: str = "state",
            lat_weights: Optional[Iterable[float]] = None,
            lat_weights_path: Optional[str] = None,
            lat_weights_key: str = "lat_weights",
            latitude_dim: int = -1,
            loss_pow: int = 2,
            loss_type: str = "lat_mse_simple",
            level_variable_indices: Optional[Iterable[int]] = None,
            surface_variable_indices: Optional[Iterable[int]] = None,
            level_count: int = 13,
            **kwargs: Any,
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
            state_key=state_key,
            pipeline_key=pipeline_key,
            lat_weights=lat_weights,
            lat_weights_path=lat_weights_path,
            lat_weights_key=lat_weights_key,
            latitude_dim=latitude_dim,
            loss_pow=loss_pow,
            loss_type=loss_type,
            level_variable_indices=level_variable_indices,
            surface_variable_indices=surface_variable_indices,
            level_count=level_count,
            **kwargs,
        )
