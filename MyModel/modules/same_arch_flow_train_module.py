#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Flow-matching training module for the same-arch Conv+PixelShuffle transformer.'''

# System modules
import logging
import math
from typing import Any, Dict, Iterable

# External modules
import torch

# Internal modules
from .same_arch_flow_utils import (
    broadcast_channel_stats,
    expected_channel_count,
    flatten_truth_to_channels,
    load_same_arch_flow_stats,
    sample_uniform_time,
)
from flow_train import TrainingModule
from MyModel.pipelines import PostPipeline, PrePipeline


main_logger = logging.getLogger(__name__)


class SameArchFlowTrainModule(TrainingModule):
    r'''Train the same-arch model as a flow-matching residual predictor.'''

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
            loss_pow: int = 2,
            lr: float = 1e-3,
            min_lr: float = 1e-7,
            warmup_steps: int = 5000,
            warmup_init_lr: float = 1e-6,
            total_steps: int = 100000,
            weight_decay: float = 5e-2,
            ema_rate: float = 0.9999,
            epsilon: float = 1e-8,
            betas: tuple[float, float] = (0.9, 0.99),
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
            lr=lr,
            lr_warmup_steps=0,
            total_steps=total_steps,
            weight_decay=weight_decay,
            ema_rate=ema_rate,
            epsilon=epsilon,
        )
        self.betas = (float(betas[0]), float(betas[1]))
        self.save_hyperparameters(
            ignore=["network", "pre_pipeline", "post_pipeline"]
        )

        if loss_pow <= 0:
            raise ValueError(
                f"loss_pow must be positive, got {loss_pow}."
            )
        if warmup_steps < 0:
            raise ValueError(
                f"warmup_steps must be non-negative, got {warmup_steps}."
            )
        if warmup_init_lr <= 0:
            raise ValueError(
                f"warmup_init_lr must be positive, got {warmup_init_lr}."
            )
        if min_lr < 0:
            raise ValueError(
                f"min_lr must be non-negative, got {min_lr}."
            )

        self.state_key = state_key
        self.level_var_indices = tuple(
            int(idx) for idx in level_var_indices
        )
        self.surface_var_indices = tuple(
            int(idx) for idx in surface_var_indices
        )
        # Keep Hydra ListConfig objects out of Lightning checkpoints.
        self.hparams.update(
            level_var_indices=list(self.level_var_indices),
            surface_var_indices=list(self.surface_var_indices),
            betas=list(self.betas),
        )
        self.level_count = int(level_count)
        self.surface_level_index = int(surface_level_index)
        self.loss_pow = int(loss_pow)
        self.min_lr = float(min_lr)
        self.warmup_steps = int(warmup_steps)
        self.warmup_init_lr = float(warmup_init_lr)
        self.condition_channels = expected_channel_count(
            level_var_indices=self.level_var_indices,
            surface_var_indices=self.surface_var_indices,
            level_count=self.level_count,
        )

        stats = load_same_arch_flow_stats(stats_path)
        if "lat_weights" not in stats:
            raise KeyError(
                f"Stats file {stats_path} is missing 'lat_weights', "
                "which is required for the flow loss."
            )
        self.register_buffer("in_mean", stats["in_mean"])
        self.register_buffer("in_std", stats["in_std"])
        self.register_buffer("res_mean", stats["res_mean"])
        self.register_buffer("res_std", stats["res_std"])
        self.register_buffer(
            "lat_weights",
            stats["lat_weights"],
        )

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

    def on_train_end(self) -> None:
        r'''Skip EMA batch-norm refresh for dict batches.'''
        return None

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

    def _normalize_residual(
            self,
            tensor: torch.Tensor,
    ) -> torch.Tensor:
        res_mean = broadcast_channel_stats(
            self.res_mean,
            tensor,
        )
        res_std = broadcast_channel_stats(
            self.res_std,
            tensor,
        )
        return (tensor - res_mean) / (res_std + self.epsilon)

    def _compute_flow_loss(
            self,
            prediction: torch.Tensor,
            target_velocity: torch.Tensor,
    ) -> torch.Tensor:
        error = (
            prediction.float() - target_velocity.float()
        ).abs().pow(self.loss_pow)
        weights = self.lat_weights.to(
            device=prediction.device,
            dtype=prediction.dtype,
        ).view(1, 1, 1, -1)
        return (weights * error).mean()

    def _build_training_tensors(
            self,
            truth: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if truth.ndim != 6:
            raise ValueError(
                "Expected truth tensor with shape "
                f"(B, T, V, L, X, Y), got {tuple(truth.shape)}."
            )
        if truth.size(1) < 2:
            raise ValueError(
                f"Expected at least two time steps, got {truth.size(1)}."
            )

        current_truth = truth[:, -2]
        next_truth = truth[:, -1]
        current_channels = flatten_truth_to_channels(
            truth=current_truth,
            level_var_indices=self.level_var_indices,
            surface_var_indices=self.surface_var_indices,
            level_count=self.level_count,
            surface_level_index=self.surface_level_index,
        )
        next_channels = flatten_truth_to_channels(
            truth=next_truth,
            level_var_indices=self.level_var_indices,
            surface_var_indices=self.surface_var_indices,
            level_count=self.level_count,
            surface_level_index=self.surface_level_index,
        )
        residual_channels = next_channels - current_channels

        cond_norm = self._normalize_input(current_channels)
        residual_norm = self._normalize_residual(
            residual_channels
        )
        noise = torch.randn_like(residual_norm)
        pseudo_time = sample_uniform_time(
            residual_norm
        ).view(-1, 1)
        pseudo_time_map = pseudo_time.view(-1, 1, 1, 1)
        intermediate_state = torch.lerp(
            noise,
            residual_norm,
            pseudo_time_map,
        )
        target_velocity = residual_norm - noise
        flow_input = torch.cat(
            (intermediate_state, cond_norm),
            dim=1,
        )
        return flow_input, target_velocity, pseudo_time

    def configure_optimizers(self) -> Dict[str, Any]:
        decay_params = []
        no_decay_params = []
        matched_no_decay_keywords = set()
        no_decay_keywords = ("bias", "norm", "gate")

        for name, param in self.network.named_parameters():
            if not param.requires_grad:
                continue
            lower_name = name.lower()
            hits = [
                keyword for keyword in no_decay_keywords
                if keyword in lower_name
            ]
            if hits:
                matched_no_decay_keywords.update(hits)
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        missing_keywords = [
            keyword for keyword in no_decay_keywords
            if keyword not in matched_no_decay_keywords
        ]
        if missing_keywords:
            raise RuntimeError(
                "Expected no-decay parameter groups for keywords "
                f"{no_decay_keywords}, but missing "
                f"{tuple(missing_keywords)}."
            )

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": decay_params,
                    "weight_decay": self.weight_decay,
                },
                {
                    "params": no_decay_params,
                    "weight_decay": 0.0,
                },
            ],
            lr=self.lr,
            betas=self.betas,
            eps=1e-8,
        )

        total_steps = max(1, int(self.total_steps))
        warmup_steps = min(
            max(0, self.warmup_steps),
            total_steps,
        )

        def lr_lambda(step_idx: int) -> float:
            if warmup_steps > 0 and step_idx < warmup_steps:
                if warmup_steps == 1:
                    lr_now = self.lr
                else:
                    progress = float(step_idx) / float(
                        warmup_steps - 1
                    )
                    lr_now = self.warmup_init_lr + (
                        self.lr - self.warmup_init_lr
                    ) * progress
            else:
                if total_steps <= warmup_steps + 1:
                    lr_now = self.lr
                else:
                    progress = float(
                        step_idx - warmup_steps
                    ) / float(
                        max(
                            1,
                            total_steps - warmup_steps - 1,
                        )
                    )
                    progress = min(max(progress, 0.0), 1.0)
                    lr_now = self.min_lr + 0.5 * (
                        self.lr - self.min_lr
                    ) * (1.0 + math.cos(
                        math.pi * progress
                    ))
            return float(lr_now) / float(self.lr)

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lr_lambda,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

    def estimate_loss(
            self,
            batch: Dict[str, Any],
            prefix: str = "train",
    ) -> Dict[str, Any]:
        if self.state_key not in batch:
            raise KeyError(
                f"Batch does not contain '{self.state_key}'. "
                f"Available keys: {list(batch.keys())}"
            )

        truth = batch[self.state_key]
        flow_input, target_velocity, pseudo_time = (
            self._build_training_tensors(truth)
        )
        prediction = self.network(
            flow_input,
            pseudo_time=pseudo_time,
        )
        loss = self._compute_flow_loss(
            prediction,
            target_velocity,
        )
        self.log(
            f"{prefix}/loss",
            loss,
            batch_size=truth.size(0),
            prog_bar=True,
            sync_dist=(prefix != "train"),
        )
        return {
            "loss": loss,
            "prediction": prediction,
            "pseudo_time": pseudo_time,
            "target_velocity": target_velocity,
        }
