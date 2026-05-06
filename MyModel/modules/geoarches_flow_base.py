#!/bin/env python
# -*- coding: utf-8 -*-

r'''Shared geoarches flow-matching logic.'''

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Optional

import torch

try:
    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
except ImportError:  # pragma: no cover - exercised when diffusers is absent
    class FlowMatchEulerDiscreteScheduler:
        r'''Minimal local fallback for diffusers' flow-match Euler scheduler.'''

        def __init__(
                self,
                num_train_timesteps: int = 1000,
        ) -> None:
            self.config = SimpleNamespace(
                num_train_timesteps=int(num_train_timesteps),
            )
            self.timesteps = torch.linspace(
                self.config.num_train_timesteps,
                1,
                self.config.num_train_timesteps,
                dtype=torch.float32,
            )
            self.sigmas = (
                self.timesteps
                / float(self.config.num_train_timesteps)
            )
            self._step_index = None

        def set_timesteps(
                self,
                num_inference_steps: int,
                device: Optional[torch.device] = None,
        ) -> None:
            self.timesteps = torch.linspace(
                self.config.num_train_timesteps,
                1,
                int(num_inference_steps),
                device=device,
                dtype=torch.float32,
            )
            sigmas = (
                self.timesteps
                / float(self.config.num_train_timesteps)
            )
            self.sigmas = torch.cat(
                [sigmas, torch.zeros_like(sigmas[:1])],
                dim=0,
            )
            self._step_index = None

        def _init_step_index(
                self,
                timestep: torch.Tensor,
        ) -> None:
            timestep_cpu = timestep.detach().cpu().float()
            distances = (
                self.timesteps.detach().cpu().float()
                - timestep_cpu
            ).abs()
            self._step_index = int(distances.argmin().item())

        def step(
                self,
                model_output: torch.Tensor,
                timestep: torch.Tensor,
                sample: torch.Tensor,
                **kwargs,
        ) -> SimpleNamespace:
            del kwargs
            if self._step_index is None:
                self._init_step_index(timestep)
            sigma = self.sigmas[self._step_index].to(
                device=sample.device,
                dtype=sample.dtype,
            )
            sigma_next = self.sigmas[self._step_index + 1].to(
                device=sample.device,
                dtype=sample.dtype,
            )
            prev_sample = sample + (
                sigma_next - sigma
            ) * model_output
            self._step_index += 1
            return SimpleNamespace(prev_sample=prev_sample)

from .geoarches_det_base import GeoArchesDetBase
from MyModel.networks.geoarches_dit import TimestepEmbedder


__all__ = ["GeoArchesFlowBase"]


class GeoArchesFlowBase(GeoArchesDetBase):
    r'''Mixin with geoarches flow scheduler and conditioning helpers.'''

    def _init_geoarches_flow_base(
            self,
            *,
            num_train_timesteps: int = 1000,
            scheduler: str = "flow",
            prediction_type: str = "sample",
            conditional: str = "det",
            learn_residual: str = "pred",
            sd3_timestep_sampling: bool = True,
            integration_steps: int = 25,
            noise_std: float = 1.0,
            s_churn: float = 0.0,
    ) -> None:
        if scheduler != "flow":
            raise ValueError(
                "GeoArchesFlow only supports scheduler='flow', got "
                f"{scheduler!r}."
            )
        if prediction_type not in ("sample", "velocity"):
            raise ValueError(
                "prediction_type must be 'sample' or 'velocity', got "
                f"{prediction_type!r}."
            )
        if learn_residual != "pred":
            raise ValueError(
                "GeoArchesFlow currently implements learn_residual='pred', "
                f"got {learn_residual!r}."
            )
        if "det" not in conditional.split("+"):
            raise ValueError(
                "GeoArchesFlow requires deterministic conditioning; "
                f"conditional={conditional!r} does not include 'det'."
            )
        if integration_steps <= 0:
            raise ValueError(
                "integration_steps must be positive, got "
                f"{integration_steps}."
            )
        if noise_std < 0:
            raise ValueError(
                f"noise_std must be non-negative, got {noise_std}."
            )

        self.num_train_timesteps = int(num_train_timesteps)
        self.scheduler = str(scheduler)
        self.prediction_type = str(prediction_type)
        self.conditional = str(conditional)
        self.learn_residual = str(learn_residual)
        self.sd3_timestep_sampling = bool(sd3_timestep_sampling)
        self.integration_steps = int(integration_steps)
        self.noise_std = float(noise_std)
        self.s_churn = float(s_churn)

        self.timestep_embedder = TimestepEmbedder(self.cond_dim)
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=self.num_train_timesteps,
        )
        self.inference_scheduler = deepcopy(self.noise_scheduler)

    def _sample_train_timesteps(
            self,
            batch_size: int,
            device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Sample scheduler timesteps and sigmas like geoarches.'''
        if self.sd3_timestep_sampling:
            u = torch.normal(
                mean=0,
                std=1,
                size=(batch_size,),
                device="cpu",
            ).sigmoid()
            indices = (
                u * self.noise_scheduler.config.num_train_timesteps
            ).long()
        else:
            indices = torch.randint(
                0,
                self.noise_scheduler.config.num_train_timesteps,
                (batch_size,),
                device="cpu",
            )
        max_index = len(self.noise_scheduler.timesteps) - 1
        indices = indices.clamp_(0, max_index)
        timesteps = self.noise_scheduler.timesteps[
            indices
        ].to(device)
        sigmas = self.noise_scheduler.sigmas[
            indices
        ].to(device)
        return timesteps, sigmas

    @staticmethod
    def _sigma_view(
            sigmas: torch.Tensor,
            like: torch.Tensor,
    ) -> torch.Tensor:
        r'''Broadcast a batch sigma vector over grouped state tensors.'''
        return sigmas.to(
            device=like.device,
            dtype=like.dtype,
        ).view(-1, 1, 1, 1, 1)

    def _build_flow_cond_emb(
            self,
            time_tensor: Optional[torch.Tensor],
            *,
            batch_size: int,
            device: torch.device,
            dtype: torch.dtype,
            timesteps: torch.Tensor,
    ) -> torch.Tensor:
        r'''Build timestep + month/hour conditioning embedding.'''
        cond_emb = self.timestep_embedder(
            timesteps.to(device=device, dtype=dtype)
        )
        if self.use_time_cond:
            cond_emb = cond_emb + self._build_cond_emb(
                time_tensor,
                batch_size=batch_size,
                device=device,
                dtype=dtype,
            )
        return cond_emb.to(dtype=dtype)

    def _network_flow_prediction(
            self,
            *,
            current_surface: torch.Tensor,
            current_level: torch.Tensor,
            pred_surface: torch.Tensor,
            pred_level: torch.Tensor,
            noisy_surface: torch.Tensor,
            noisy_level: torch.Tensor,
            timesteps: torch.Tensor,
            current_time: Optional[torch.Tensor],
            is_sampling: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Run the flow network with deterministic + noisy conditioning.'''
        prev_surface = torch.cat(
            [pred_surface, noisy_surface],
            dim=1,
        )
        prev_level = torch.cat(
            [pred_level, noisy_level],
            dim=1,
        )
        cond_emb = self._build_flow_cond_emb(
            current_time,
            batch_size=current_surface.shape[0],
            device=current_surface.device,
            dtype=current_surface.dtype,
            timesteps=timesteps,
        )
        out_surface, out_level = self.network(
            surface=current_surface,
            level=current_level,
            prev_surface=prev_surface,
            prev_level=prev_level,
            cond_emb=cond_emb,
        )
        if is_sampling and self.prediction_type == "sample":
            sigmas = (
                timesteps.to(
                    device=current_surface.device,
                    dtype=current_surface.dtype,
                )
                / float(self.noise_scheduler.config.num_train_timesteps)
            ).clamp_min(torch.finfo(current_surface.dtype).eps)
            sigma_surface = self._sigma_view(sigmas, noisy_surface)
            sigma_level = self._sigma_view(sigmas, noisy_level)
            out_surface = (
                noisy_surface - out_surface
            ) / sigma_surface
            out_level = (
                noisy_level - out_level
            ) / sigma_level
        return out_surface, out_level

    @staticmethod
    def _current_time_from_window(
            batch_time: Optional[torch.Tensor],
            input_steps: int,
    ) -> Optional[torch.Tensor]:
        r'''Select the current-state timestamp from a forecast/training window.'''
        if batch_time is None:
            return None
        if batch_time.ndim < 2:
            return batch_time
        if batch_time.shape[1] > input_steps:
            return batch_time[:, input_steps - 1]
        return batch_time[:, -1]

    def _scheduler_step_grouped(
            self,
            *,
            scheduler: FlowMatchEulerDiscreteScheduler,
            timestep: torch.Tensor,
            model_surface: torch.Tensor,
            model_level: torch.Tensor,
            noisy_surface: torch.Tensor,
            noisy_level: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Apply one scheduler step while sharing scheduler index state.'''
        step_index = getattr(scheduler, "_step_index", None)

        def step_one(
                model_output: torch.Tensor,
                sample: torch.Tensor,
        ) -> torch.Tensor:
            out = scheduler.step(
                model_output,
                timestep,
                sample,
                s_churn=self.s_churn,
            )
            if hasattr(scheduler, "_step_index"):
                scheduler._step_index = step_index
            return out.prev_sample

        next_surface = step_one(model_surface, noisy_surface)
        next_level = step_one(model_level, noisy_level)
        if step_index is not None and hasattr(scheduler, "_step_index"):
            scheduler._step_index = step_index + 1
        return next_surface, next_level
