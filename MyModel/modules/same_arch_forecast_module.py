#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Same-arch forecast module built on the generic residual adapter.'''

# System modules
import logging

# External modules
import torch

# Internal modules
from .single_state_residual import (
    SingleStateResidualForecastModule,
)
from MyModel.pipelines import PostPipeline, PrePipeline


main_logger = logging.getLogger(__name__)


class SameArchForecastModule(
    SingleStateResidualForecastModule
):
    r'''Concrete forecast module for the same-arch transformer.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            state_key: str = "geopotential",
            pipeline_key: str = "state",
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
            state_key=state_key,
            pipeline_key=pipeline_key,
        )
