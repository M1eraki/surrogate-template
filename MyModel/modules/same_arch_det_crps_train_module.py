#!/bin/env python
# -*- coding: utf-8 -*-
r'''CRPS training module for the same-arch deterministic backbone.'''

# System modules
import logging
from math import sqrt
from typing import Any, Dict, Iterable, Optional

# External modules
import torch
import torch.distributed as dist

try:
    from torch.distributed.nn.functional import (
        all_gather as differentiable_all_gather,
    )
except ImportError:  # pragma: no cover - depends on torch build
    differentiable_all_gather = None

# Internal modules
from .same_arch_flow_utils import torch_load_weights
from .single_state_residual import _load_lat_weights
from flow_train import TrainingModule
from MyModel.pipelines import PostPipeline, PrePipeline


main_logger = logging.getLogger(__name__)


def _strip_compiled_prefix(
        state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    r'''Remove torch.compile ``._orig_mod`` infixes from keys.'''
    return {
        key.replace("._orig_mod", ""): value
        for key, value in state_dict.items()
    }


def _unwrap_state_dict(payload: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    r'''Return the state dict from a Lightning or plain payload.'''
    state_dict = payload["state_dict"] if "state_dict" in payload else payload
    return _strip_compiled_prefix(state_dict)


def _select_network_state_dict(
        state_dict: Dict[str, torch.Tensor],
        load_ema: bool,
) -> Dict[str, torch.Tensor]:
    r'''Extract network weights from a training checkpoint state dict.'''
    prefix = "ema_network.module." if load_ema else "network."
    network_sd = {
        key[len(prefix):]: value
        for key, value in state_dict.items()
        if key.startswith(prefix)
    }
    if network_sd:
        return network_sd
    if load_ema:
        raise ValueError(
            "load_det_ema=True was requested, but no "
            "'ema_network.module.*' keys were found."
        )
    raise ValueError(
        "No 'network.*' keys were found in the deterministic "
        "checkpoint."
    )


def _adapt_det_tokenizer_weight(
        det_weight: torch.Tensor,
        target_weight: torch.Tensor,
        condition_channels: int,
        noise_init: str = "zero",
) -> torch.Tensor:
    r'''Adapt det tokenizer weights from C input to noise+C input.

    The tokenizer appends one bias channel internally.  Deterministic
    weights have shape ``(F, C + 1, k, k)`` for ``[condition, bias]``;
    CRPS weights have ``(F, 2C + 1, k, k)`` for
    ``[noise, condition, bias]``.
    '''
    condition_channels = int(condition_channels)
    expected_det = condition_channels + 1
    expected_target = 2 * condition_channels + 1
    if det_weight.shape[1] != expected_det:
        raise ValueError(
            "Det tokenizer weight has incompatible input "
            f"channels: got {det_weight.shape[1]}, expected "
            f"{expected_det}."
        )
    if target_weight.shape[1] != expected_target:
        raise ValueError(
            "CRPS tokenizer weight has incompatible input "
            f"channels: got {target_weight.shape[1]}, expected "
            f"{expected_target}."
        )

    noise_init = str(noise_init).strip().lower()
    adapted = target_weight.detach().clone()
    if noise_init == "zero":
        adapted[:, :condition_channels] = 0.0
    elif noise_init == "keep":
        pass
    else:
        raise ValueError(
            "noise_init must be 'zero' or 'keep', got "
            f"{noise_init!r}."
        )
    adapted[:, condition_channels:2 * condition_channels] = (
        det_weight[:, :condition_channels]
    )
    adapted[:, -1:] = det_weight[:, -1:]
    return adapted


class SameArchDetCRPSTrainModule(TrainingModule):
    r'''Train a noise-conditioned same-arch residual model with CRPS.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            state_key: str = "truth",
            pipeline_key: str = "state",
            lat_weights: Optional[Iterable[float]] = None,
            lat_weights_path: Optional[str] = None,
            lat_weights_key: str = "lat_weights",
            latitude_dim: int = -1,
            single_gpu_ens: int = 2,
            ddp_local_ens: int = 1,
            crps_alpha: float = 0.95,
            det_ckpt_path: Optional[str] = None,
            load_det_ema: bool = True,
            tokenizer_noise_init: str = "zero",
            lr: float = 3e-4,
            lr_warmup_steps: int = 50000,
            total_steps: int = 300000,
            weight_decay: float = 5e-2,
            ema_rate: float = 0.98,
            epsilon: float = 1e-8,
            betas: tuple[float, float] = (0.9, 0.99),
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
        self.betas = (float(betas[0]), float(betas[1]))
        if single_gpu_ens < 2:
            raise ValueError(
                f"single_gpu_ens must be >= 2, got {single_gpu_ens}."
            )
        if ddp_local_ens < 1:
            raise ValueError(
                f"ddp_local_ens must be >= 1, got {ddp_local_ens}."
            )
        if not (0.0 < crps_alpha <= 1.0):
            raise ValueError(
                f"crps_alpha must be in (0, 1], got {crps_alpha}."
            )

        self.state_key = state_key
        self.pipeline_key = pipeline_key
        self.latitude_dim = int(latitude_dim)
        self.single_gpu_ens = int(single_gpu_ens)
        self.ddp_local_ens = int(ddp_local_ens)
        self.crps_alpha = float(crps_alpha)
        self.tokenizer_noise_init = str(tokenizer_noise_init)
        self.requires_replicated_ddp_batches = True
        self.ddp_replica_group_size = None

        self.condition_channels = getattr(network, "n_output", None)
        n_input = getattr(network, "n_input", None)
        if self.condition_channels is not None and n_input is not None:
            if int(n_input) != 2 * int(self.condition_channels):
                raise ValueError(
                    f"Network n_input={n_input} does not match "
                    f"2 * n_output={2 * int(self.condition_channels)}."
                )

        loaded_weights = _load_lat_weights(
            lat_weights=lat_weights,
            lat_weights_path=lat_weights_path,
            lat_weights_key=lat_weights_key,
        )
        if loaded_weights is not None:
            self.register_buffer("lat_weights", loaded_weights)

        if det_ckpt_path not in (None, ""):
            self._load_det_weights(
                det_ckpt_path=det_ckpt_path,
                load_det_ema=load_det_ema,
            )

    def on_train_end(self) -> None:
        r'''Skip EMA batch-norm refresh for dict batches.'''
        return None

    def configure_optimizers(self) -> Dict[str, Any]:
        r'''Use Flow's optimizer schedule with the configured AdamW betas.'''
        config = super().configure_optimizers()
        for group in config["optimizer"].param_groups:
            group["betas"] = self.betas
        return config

    @staticmethod
    def _world_size() -> int:
        if not dist.is_available() or not dist.is_initialized():
            return 1
        return int(dist.get_world_size())

    def _local_ensemble_size(self) -> int:
        r'''Return local CRPS members generated by this process.'''
        return (
            self.ddp_local_ens
            if self._world_size() > 1
            else self.single_gpu_ens
        )

    def _gather_ensemble_members(
            self,
            samples: torch.Tensor,
    ) -> torch.Tensor:
        r'''Concatenate local ensemble members across DDP ranks.'''
        if self._world_size() == 1:
            return samples
        if differentiable_all_gather is None:
            raise RuntimeError(
                "torch.distributed.nn.functional.all_gather is "
                "required for differentiable CRPS gathering."
            )
        gathered = differentiable_all_gather(samples)
        return torch.cat(tuple(gathered), dim=1)

    def _load_det_weights(
            self,
            det_ckpt_path: str,
            load_det_ema: bool,
    ) -> None:
        r'''Warm-start CRPS network from a deterministic checkpoint.'''
        payload = torch_load_weights(det_ckpt_path, trusted=True)
        det_network_sd = _select_network_state_dict(
            _unwrap_state_dict(payload),
            load_ema=load_det_ema,
        )
        current_sd = self.network.state_dict()
        adapted_sd: Dict[str, torch.Tensor] = {}
        skipped = []

        condition_channels = self.condition_channels
        if condition_channels is None:
            condition_channels = getattr(self.network, "n_output", None)
        if condition_channels is None:
            raise ValueError(
                "Cannot adapt deterministic checkpoint because the "
                "network does not expose n_output."
            )
        condition_channels = int(condition_channels)

        for key, value in det_network_sd.items():
            if key not in current_sd:
                skipped.append(key)
                continue
            target = current_sd[key]
            if value.shape == target.shape:
                adapted_sd[key] = value
                continue
            if key.endswith("tokenizer.in_layer.weight"):
                adapted_sd[key] = _adapt_det_tokenizer_weight(
                    det_weight=value,
                    target_weight=target,
                    condition_channels=condition_channels,
                    noise_init=self.tokenizer_noise_init,
                )
                continue
            skipped.append(key)

        missing, unexpected = self.network.load_state_dict(
            adapted_sd,
            strict=False,
        )
        if skipped:
            main_logger.warning(
                "Skipped deterministic checkpoint keys: %s",
                skipped,
            )
        if missing:
            main_logger.warning(
                "Missing keys after deterministic warm-start: %s",
                missing,
            )
        if unexpected:
            main_logger.warning(
                "Unexpected keys after deterministic warm-start: %s",
                unexpected,
            )
        main_logger.info(
            "Loaded deterministic warm-start weights from '%s'.",
            det_ckpt_path,
        )

    def _weight_field(
            self,
            field: torch.Tensor,
    ) -> torch.Tensor:
        r'''Apply optional latitude weights and reduce to scalar.'''
        if getattr(self, "lat_weights", None) is None:
            return field.mean()
        weights = self.lat_weights.to(
            device=field.device,
            dtype=field.dtype,
        )
        if weights.ndim == 1:
            lat_dim = (
                self.latitude_dim
                if self.latitude_dim >= 0
                else field.ndim + self.latitude_dim
            )
            view_shape = [1] * field.ndim
            view_shape[lat_dim] = weights.numel()
            weights = weights.view(*view_shape)
        else:
            while weights.ndim < field.ndim:
                weights = weights.unsqueeze(0)
        return (field * weights).mean()

    def _compute_afcrps(
            self,
            samples: torch.Tensor,
            target: torch.Tensor,
    ) -> torch.Tensor:
        r'''Compute stable latitude-weighted afCRPS.'''
        M = int(samples.shape[1])
        if M < 2:
            raise ValueError(
                f"CRPS requires at least 2 members, got {M}."
            )
        eps_alpha = (1.0 - self.crps_alpha) / float(M)
        samples_f = samples.float()
        target_f = target.float()
        sum_to_target = (
            samples_f - target_f.unsqueeze(1)
        ).abs().sum(dim=1)
        sum_spread = torch.zeros_like(sum_to_target)
        for j in range(M):
            for k in range(j + 1, M):
                sum_spread = sum_spread + (
                    samples_f[:, j] - samples_f[:, k]
                ).abs()
        sum_spread = sum_spread * 2.0
        crps_field = (
            sum_to_target / float(M)
            - (1.0 - eps_alpha)
            * sum_spread
            / (2.0 * float(M) * float(M - 1))
        )
        return self._weight_field(crps_field)

    def _sample_residuals(
            self,
            condition: torch.Tensor,
    ) -> torch.Tensor:
        r'''Generate local residual ensemble samples.'''
        B, C, H, W = condition.shape
        M = self._local_ensemble_size()
        condition_exp = condition.repeat_interleave(M, dim=0)
        noise = torch.randn_like(condition_exp)
        network_input = torch.cat([noise, condition_exp], dim=1)
        prediction = self.network(
            network_input,
            pseudo_time=None,
        )
        return prediction.reshape(B, M, C, H, W)

    def estimate_loss(
            self,
            batch: Dict[str, Any],
            prefix: str = "train",
    ) -> Dict[str, Any]:
        r'''Estimate the CRPS objective for one batch.'''
        if self.state_key not in batch:
            raise KeyError(
                f"Batch does not contain '{self.state_key}'. "
                f"Available keys: {list(batch.keys())}"
            )
        state = batch[self.state_key]
        if state.ndim < 3 or state.shape[1] < 2:
            raise ValueError(
                f"Expected at least two time steps for "
                f"'{self.state_key}', got shape {tuple(state.shape)}."
            )

        input_window = state[:, :-1]
        initial = input_window[:, -1]
        target = state[:, -1]
        condition = self.pre_pipeline[self.pipeline_key](
            input_window
        )
        target_residual = self.post_pipeline[
            self.pipeline_key
        ].to_latent(
            target=target,
            initial=initial,
        )
        if condition.shape != target_residual.shape:
            raise ValueError(
                "Condition and target residual shapes differ: "
                f"{tuple(condition.shape)} vs "
                f"{tuple(target_residual.shape)}."
            )

        local_samples = self._sample_residuals(condition)
        samples = self._gather_ensemble_members(local_samples)
        loss = self._compute_afcrps(samples, target_residual)
        self.log(
            f"{prefix}/loss",
            loss,
            batch_size=state.size(0),
            prog_bar=True,
            sync_dist=(prefix != "train"),
        )
        return {
            "loss": loss,
            "samples_residual_norm": samples,
            "target_residual_norm": target_residual.detach(),
        }

    def estimate_auxiliary_losses(
            self,
            batch: Dict[str, Any],
            outputs: Dict[str, Any],
            prefix: str = "train",
    ) -> None:
        samples = outputs["samples_residual_norm"].detach()
        target = outputs["target_residual_norm"]
        N = samples.size(1)
        ens_mean = samples.mean(dim=1)
        err_ens_mean = ens_mean - target
        rmse_mean = self._weight_field(
            err_ens_mean.float().pow(2)
        ).sqrt()
        spread_mean = self._weight_field(
            samples.float().var(dim=1, unbiased=True)
        ).sqrt()
        spread_skill_ratio = (
            spread_mean / rmse_mean * sqrt(N / (N - 1))
        )
        self.log_dict(
            {
                f"{prefix}/rmse_ens_mean": rmse_mean,
                f"{prefix}/spread_mean": spread_mean,
                f"{prefix}/spread_skill": spread_skill_ratio,
            },
            sync_dist=(prefix != "train"),
        )
