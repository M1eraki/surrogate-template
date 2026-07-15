#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Tobias Sebastian Finn, tobias.finn@enpc.fr
#
#    Copyright (C) {2026}  {Tobias Sebastian Finn}

# System modules
import logging
from typing import Optional

# External modules
import torch
import torch.nn

# Internal modules
from .forecast_module import ForecastModule
from enda_flow.pipelines import PrePipeline, PostPipeline


main_logger = logging.getLogger(__name__)


class CRPSFullForecastModule(ForecastModule):
    r'''
    One-shot CRPS Full ensemble forecast.

    The full CRPS model takes initial conditions concatenated
    with full-grid noise to produce an ensemble of predictions
    in a single forward pass.

    The ensemble dimension is assumed to be handled externally
    by the runner and folded into the batch dimension.

    Parameters
    ----------
    network : torch.nn.Module
        CRPS Full network that predicts ensemble tendencies.
    pre_pipeline : PrePipeline
        Pre-processing pipeline for initial conditions.
    post_pipeline : PostPipeline
        Post-processing pipeline to denormalise predictions.
    '''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
        )

        # To enable training continuation from partial checkpoint
        self.strict_loading = False

    def forward(
            self,
            initial_conditions: torch.Tensor,
            noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r'''
        Produce one-shot ensemble forecast.

        Parameters
        ----------
        initial_conditions : torch.Tensor
            Physical-space initial state, shape ``(B, C, H, W)``,
            with ensemble already folded into ``B``.
        noise : torch.Tensor, optional
            Pre-generated noise of shape ``(B, C, H, W)``.
            If None, noise is sampled from ``torch.randn``.

        Returns
        -------
        torch.Tensor
            Denormalised ensemble forecast in physical
            space, shape ``(B, C, H, W)``.

        Examples
        --------
        >>> module = CRPSFullForecastModule(network, pre, post)
        >>> ic = torch.randn(8, 3, 32, 64)
        >>> forecast = module(ic)
        >>> forecast.shape
        torch.Size([8, 3, 32, 64])
        '''
        initial_latent = self.pre_pipeline(initial_conditions)

        if noise is None:
            noise = torch.randn_like(initial_latent)
        else:
            noise = noise.to(
                dtype=initial_latent.dtype,
                device=initial_latent.device,
            )

        # Concatenate noise with initial conditions
        network_input = torch.cat([noise, initial_latent], dim=1)

        prediction = self.network(
            network_input, pseudo_time=None, noise=None,
        )
        return self.post_pipeline(prediction, initial_conditions)
