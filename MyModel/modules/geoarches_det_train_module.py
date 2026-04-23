#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Training module for the geoarches deterministic line.'''

from __future__ import annotations

from typing import Any, Iterable, Optional

import torch

from .geoarches_det_base import GeoArchesDetBase
from .train_module import TrainingModule
from MyModel.pipelines import PostPipeline, PrePipeline


__all__ = ["GeoArchesDetTrainModule"]


class GeoArchesDetTrainModule(
    GeoArchesDetBase,
    TrainingModule,
):
    r'''Train geoarches as a direct next-state predictor in truth space.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            state_key: str = "truth",
            stats_path: str = "",
            time_key: str = "time",
            time_units: Optional[str] = None,
            time_calendar: Optional[str] = None,
            use_time_cond: bool = True,
            use_prev: bool = False,
            cond_dim: int = 256,
            level_variable_indices: Iterable[int] = (0, 1, 2, 3, 4, 5),
            surface_variable_indices: Iterable[int] = (6, 7, 8, 9),
            level_count: int = 13,
            surface_level_index: int = 0,
            loss_pow: int = 2,
            use_weatherbench_lat_coeffs: bool = True,
            betas: tuple[float, float] = (0.9, 0.99),
            **kwargs: Any,
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
            **kwargs,
        )
        self.betas = (
            float(betas[0]),
            float(betas[1]),
        )
        self._init_geoarches_det_base(
            state_key=state_key,
            stats_path=stats_path,
            time_key=time_key,
            time_units=time_units,
            time_calendar=time_calendar,
            use_time_cond=use_time_cond,
            use_prev=use_prev,
            cond_dim=cond_dim,
            level_variable_indices=level_variable_indices,
            surface_variable_indices=surface_variable_indices,
            level_count=level_count,
            surface_level_index=surface_level_index,
            loss_pow=loss_pow,
            use_weatherbench_lat_coeffs=use_weatherbench_lat_coeffs,
        )

    def on_train_end(
            self,
    ) -> None:
        r'''Skip EMA batch-norm refresh; this model does not use batch norm.'''
        return None

    def estimate_loss(
            self,
            batch: dict[str, Any],
            prefix: str = "train",
    ) -> dict[str, torch.Tensor]:
        r'''Estimate the direct next-state loss for one batch.'''
        if self.state_key not in batch:
            raise KeyError(
                f"Batch does not contain {self.state_key!r}. "
                f"Available keys: {list(batch.keys())}"
            )
        truth = batch[self.state_key]
        prev_truth, current_truth, target_truth = (
            self._split_window(truth)
        )

        current_surface, current_level = (
            self._normalize_truth_to_grouped(current_truth)
        )
        if prev_truth is None:
            prev_surface = None
            prev_level = None
        else:
            prev_surface, prev_level = (
                self._normalize_truth_to_grouped(prev_truth)
            )
        target_surface, target_level = (
            self._normalize_truth_to_grouped(target_truth)
        )

        batch_time = batch.get(self.time_key)
        current_time = (
            batch_time[:, -2]
            if batch_time is not None else None
        )
        cond_emb = self._build_cond_emb(
            current_time,
            batch_size=truth.shape[0],
            device=current_surface.device,
            dtype=current_surface.dtype,
        )
        pred_surface, pred_level = self.network(
            surface=current_surface,
            level=current_level,
            prev_surface=prev_surface,
            prev_level=prev_level,
            cond_emb=cond_emb,
        )
        total_loss, surface_loss, level_loss = (
            self._weighted_loss(
                pred_surface=pred_surface,
                pred_level=pred_level,
                target_surface=target_surface,
                target_level=target_level,
            )
        )
        self._log_losses(
            prefix=prefix,
            total_loss=total_loss,
            surface_loss=surface_loss,
            level_loss=level_loss,
            batch_size=truth.shape[0],
        )
        return {"loss": total_loss}

    def configure_optimizers(
            self,
    ) -> dict[str, Any]:
        r'''Configure AdamW with warmup + cosine decay for all trainable params.'''
        decay_params = []
        no_decay_params = []
        for name, parameter in self.named_parameters():
            if (
                not parameter.requires_grad
                or name.startswith("ema_network.")
            ):
                continue
            if "weight" in name and "norm" not in name.lower():
                decay_params.append(parameter)
            else:
                no_decay_params.append(parameter)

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
            eps=self.epsilon,
        )
        remaining_steps = self.total_steps - self.lr_warmup_steps
        if self.lr_warmup_steps > 0 and remaining_steps > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer=optimizer,
                start_factor=1e-3,
                total_iters=self.lr_warmup_steps,
            )
            cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer=optimizer,
                T_max=remaining_steps,
                eta_min=1e-6,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer=optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[self.lr_warmup_steps],
            )
        elif self.lr_warmup_steps > 0:
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer=optimizer,
                start_factor=1e-3,
                total_iters=self.lr_warmup_steps,
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer=optimizer,
                T_max=max(1, self.total_steps),
                eta_min=1e-6,
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }
