#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Tobias Sebastian Finn, tobias.finn@enpc.fr
#
#    Copyright (C) {2026}  {Tobias Sebastian Finn}

# System modules
import logging
from typing import Any, Dict
from math import sqrt

# External modules
import torch.nn

# Internal modules
from .train_module import TrainingModule
from enda_flow.pipelines import PrePipeline, PostPipeline
from enda_flow.metrics import estimate_crps
from .utils import regular_simplex_batched


main_logger = logging.getLogger(__name__)


class CRPSFullTrainModule(TrainingModule):
    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            n_ens: int = 4,
            crps_alpha: float = 0.95,
            white_noise: bool = False,
            lr: float = 3e-4,
            lr_warmup_steps: int = 5000,
            total_steps: int = 100000,
            weight_decay: float = 0.0,
            ema_rate: float = 0.9999,
            epsilon: float = 1e-8,
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
            lr=lr,
            lr_warmup_steps=lr_warmup_steps,
            total_steps=total_steps,
            weight_decay=weight_decay,
            ema_rate=ema_rate,
            epsilon=epsilon,
        )
        # Number of ensemble members to predict
        self.n_ens = n_ens

        # If noise should be centered and whitened
        self.white_noise = white_noise

        # Alpha fairness for CRPS loss
        self.crps_alpha = crps_alpha

        # To enable training continuation from partial checkpoint
        self.strict_loading = False

    def estimate_loss(
            self,
            batch: Dict[str, Any],
            prefix: str = "train"
    ) -> Dict[str, Any]:
        # Check if scores should be synced
        sync_dist = prefix != "train"

        # Get data shape
        b, t, c, h, w = batch["states"].shape

        # Estimate initial conditions
        initial_conditions = self.pre_pipeline(batch["states"][:, -2])
        initial_conditions = initial_conditions.unsqueeze(0).expand(self.n_ens, -1, -1, -1, -1)

        # Get noise
        if self.white_noise:
            noise = regular_simplex_batched(
                self.n_ens, b, (c, h, w),
            ).to(initial_conditions.device)
        else:
            noise = torch.randn_like(initial_conditions)

        # Squeeze ensemble dimension into batch
        initial_conditions = initial_conditions.contiguous().view(-1, c, h, w)


        # Construct input for network
        network_input = torch.cat([
            noise, initial_conditions
        ], dim=1)

        # Estimate prediction
        prediction = self.network(
            network_input, pseudo_time=None, noise=None
        )
        prediction = prediction.view(self.n_ens, b, c, h, w)

        # Estimate tendency
        tendency = self.post_pipeline.to_latent(
            batch["states"][:, -1], batch["states"][:, -2]
        )

        # Estimate loss
        loss = estimate_crps(prediction, tendency, alpha=self.crps_alpha)
        loss = loss * self.lat_weights
        loss = loss.mean()


        self.log(f"{prefix}/loss", loss, sync_dist=sync_dist, prog_bar=True)
        return {
            "loss": loss,
            "initial_conditions": initial_conditions.detach(),
            "tendency": tendency.detach(),
            "noise": noise.detach(),
            "prediction": prediction.detach(),
        }

    def estimate_auxiliary_losses(
            self,
            batch: Dict[str, Any],
            outputs: Dict[str, Any],
            prefix: str = "train"
    ) -> None:
        N = outputs["prediction"].size(0)
        ens_mean = outputs["prediction"].mean(dim=0)
        err_ens_mean = ens_mean - outputs["tendency"]
        rmse_mean = (err_ens_mean.pow(2) * self.lat_weights).mean().sqrt()
        spread_mean = (
            outputs["prediction"].var(dim=0, unbiased=True) * self.lat_weights
        ).mean().sqrt()
        spread_skill_ratio = spread_mean / rmse_mean * sqrt(N / (N - 1))
        self.log_dict({
            f"{prefix}/rmse_ens_mean": rmse_mean,
            f"{prefix}/spread_mean": spread_mean,
            f"{prefix}/spread_skill": spread_skill_ratio,
        }, sync_dist=prefix != "train")
