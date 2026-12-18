#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Shared utilities for geoarches deterministic training and inference.'''

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
import torch

from .same_arch_flow_utils import (
    channels_to_truth,
    flatten_truth_to_channels,
    load_same_arch_flow_stats,
)
from MyModel.networks.geoarches_dit import TimestepEmbedder

try:  # pragma: no cover - depends on optional runtime env
    import cftime  # type: ignore
except ImportError:  # pragma: no cover
    cftime = None


__all__ = ["GeoArchesDetBase"]


_TIME_UNIT_RE = re.compile(
    r"^(?P<unit>[A-Za-z]+)\s+since\s+(?P<origin>.+)$"
)
_TIME_UNITS = {
    "s": "s",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "m": "m",
    "min": "m",
    "minute": "m",
    "minutes": "m",
    "h": "h",
    "hour": "h",
    "hours": "h",
    "d": "D",
    "day": "D",
    "days": "D",
}
_PANDAS_CALENDARS = {
    "standard",
    "gregorian",
    "proleptic_gregorian",
}


class GeoArchesDetBase:
    r'''Mixin containing shared data adaptation and time-conditioning logic.'''

    def _init_geoarches_det_base(
            self,
            *,
            state_key: str = "truth",
            stats_path: str,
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
    ) -> None:
        self.state_key = str(state_key)
        self.stats_path = str(stats_path)
        self.time_key = str(time_key)
        self.time_units = time_units
        self.time_calendar = time_calendar
        self.use_time_cond = bool(use_time_cond)
        self.use_prev = bool(use_prev)
        self.cond_dim = int(cond_dim)
        self.level_variable_indices = tuple(
            int(idx) for idx in level_variable_indices
        )
        self.surface_variable_indices = tuple(
            int(idx) for idx in surface_variable_indices
        )
        self.level_count = int(level_count)
        self.surface_level_index = int(surface_level_index)
        self.loss_pow = int(loss_pow)
        self.use_weatherbench_lat_coeffs = bool(
            use_weatherbench_lat_coeffs
        )

        self.n_level_variables = len(
            self.level_variable_indices
        )
        self.n_surface_variables = len(
            self.surface_variable_indices
        )
        self.level_channel_count = (
            self.n_level_variables * self.level_count
        )
        self.surface_channel_count = self.n_surface_variables
        self.total_channel_count = (
            self.level_channel_count + self.surface_channel_count
        )

        stats = load_same_arch_flow_stats(self.stats_path)
        in_mean = stats["in_mean"].float()
        in_std = stats["in_std"].float().clamp_min(1e-6)
        if in_mean.numel() != self.total_channel_count:
            raise ValueError(
                "Stats channel count does not match geoarches_det "
                f"configuration: got {in_mean.numel()}, expected "
                f"{self.total_channel_count}."
            )

        self.register_buffer(
            "channel_mean",
            in_mean.view(1, -1, 1, 1),
        )
        self.register_buffer(
            "channel_std",
            in_std.view(1, -1, 1, 1),
        )
        self.register_buffer(
            "level_mean",
            in_mean[:self.level_channel_count].view(
                1,
                self.n_level_variables,
                self.level_count,
                1,
                1,
            ),
        )
        self.register_buffer(
            "level_std",
            in_std[:self.level_channel_count].view(
                1,
                self.n_level_variables,
                self.level_count,
                1,
                1,
            ),
        )
        self.register_buffer(
            "surface_mean",
            in_mean[self.level_channel_count:].view(
                1,
                self.n_surface_variables,
                1,
                1,
                1,
            ),
        )
        self.register_buffer(
            "surface_std",
            in_std[self.level_channel_count:].view(
                1,
                self.n_surface_variables,
                1,
                1,
                1,
            ),
        )

        lat_weights = stats.get("lat_weights")
        if (
            lat_weights is None
            or not self.use_weatherbench_lat_coeffs
        ):
            lat_weights = torch.ones(
                self.level_mean.shape[-2],
                dtype=torch.float32,
            )
        self.register_buffer(
            "lat_weights",
            torch.as_tensor(
                lat_weights,
                dtype=torch.float32,
            ).view(1, 1, 1, 1, -1),
        )

        if self.use_time_cond:
            self.month_embedder = TimestepEmbedder(
                self.cond_dim,
            )
            self.hour_embedder = TimestepEmbedder(
                self.cond_dim,
            )

    def _split_window(
            self,
            truth: torch.Tensor,
    ) -> tuple[
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        r'''Return previous, current, and target truth tensors.'''
        required_steps = 3 if self.use_prev else 2
        if truth.ndim != 6 or truth.shape[1] < required_steps:
            raise ValueError(
                f"Expected truth with at least {required_steps} time "
                f"steps and shape (B, T, V, L, Lon, Lat), got "
                f"{tuple(truth.shape)}."
            )
        prev_truth = truth[:, -3] if self.use_prev else None
        current_truth = truth[:, -2]
        target_truth = truth[:, -1]
        return prev_truth, current_truth, target_truth

    def _flatten_truth(
            self,
            truth: torch.Tensor,
    ) -> torch.Tensor:
        r'''Extract the modeled variables into flat channel space.'''
        return flatten_truth_to_channels(
            truth=truth,
            level_var_indices=self.level_variable_indices,
            surface_var_indices=self.surface_variable_indices,
            level_count=self.level_count,
            surface_level_index=self.surface_level_index,
        )

    def _channels_to_grouped(
            self,
            channels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Convert flat channels `(B, C, Lon, Lat)` to geoarches grouped tensors.'''
        level = channels[:, :self.level_channel_count].reshape(
            channels.shape[0],
            self.n_level_variables,
            self.level_count,
            channels.shape[-2],
            channels.shape[-1],
        )
        surface = channels[:, self.level_channel_count:].reshape(
            channels.shape[0],
            self.n_surface_variables,
            1,
            channels.shape[-2],
            channels.shape[-1],
        )
        return surface.contiguous(), level.contiguous()

    def _grouped_to_channels(
            self,
            surface: torch.Tensor,
            level: torch.Tensor,
    ) -> torch.Tensor:
        r'''Convert grouped geoarches tensors back to flat channel space.'''
        level_channels = level.reshape(
            level.shape[0],
            self.level_channel_count,
            level.shape[-2],
            level.shape[-1],
        )
        surface_channels = surface.reshape(
            surface.shape[0],
            self.surface_channel_count,
            surface.shape[-2],
            surface.shape[-1],
        )
        return torch.cat(
            [level_channels, surface_channels],
            dim=1,
        )

    def _normalize_truth_to_grouped(
            self,
            truth: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Normalize a truth tensor and split it into grouped geoarches fields.'''
        channels = self._flatten_truth(truth)
        channels = (
            channels - self.channel_mean
        ) / self.channel_std
        return self._channels_to_grouped(channels)

    def _denormalize_grouped_to_truth(
            self,
            surface: torch.Tensor,
            level: torch.Tensor,
            template_truth: torch.Tensor,
    ) -> torch.Tensor:
        r'''Convert grouped normalized predictions back to truth space.'''
        channels = self._grouped_to_channels(
            surface=surface,
            level=level,
        )
        channels = (
            channels * self.channel_std
            + self.channel_mean
        )
        return channels_to_truth(
            channels=channels,
            level_var_indices=self.level_variable_indices,
            surface_var_indices=self.surface_variable_indices,
            level_count=self.level_count,
            surface_level_index=self.surface_level_index,
            template_truth=template_truth,
        )

    def _decode_time_index(
            self,
            time_values: np.ndarray,
    ):
        r'''Decode numeric time values into date-like objects.'''
        flat = np.asarray(time_values, dtype=np.float64).reshape(-1)
        if flat.size == 0:
            return pd.DatetimeIndex([])

        finite_flat = flat[np.isfinite(flat)]
        if finite_flat.size == 0:
            raise ValueError(
                "Encountered only non-finite values in time input."
            )
        max_abs = float(np.max(np.abs(finite_flat)))

        if max_abs > 1e14:
            if max_abs > 1e17:
                seconds = np.rint(flat / 1e9).astype(np.int64)
            elif max_abs > 1e14:
                seconds = np.rint(flat / 1e6).astype(np.int64)
            else:
                seconds = np.rint(flat / 1e3).astype(np.int64)
            return pd.to_datetime(seconds, unit="s")

        if self.time_units is None:
            return pd.to_datetime(
                np.rint(flat).astype(np.int64),
                unit="s",
            )

        calendar = (
            "standard"
            if self.time_calendar is None
            else str(self.time_calendar)
        )
        if cftime is not None:
            try:
                return cftime.num2date(
                    flat.tolist(),
                    units=self.time_units,
                    calendar=calendar,
                )
            except Exception:
                pass

        if calendar not in _PANDAS_CALENDARS:
            raise ValueError(
                "Decoding forecast times for calendar "
                f"{calendar!r} requires cftime."
            )
        match = _TIME_UNIT_RE.match(
            self.time_units.strip()
        )
        if match is None:
            raise ValueError(
                f"Unsupported CF time units: {self.time_units!r}"
            )
        unit = match.group("unit").lower()
        if unit not in _TIME_UNITS:
            raise ValueError(
                f"Unsupported CF time unit {unit!r}."
            )
        origin = pd.Timestamp(match.group("origin").strip())
        timestamps = origin + pd.to_timedelta(
            flat,
            unit=_TIME_UNITS[unit],
        )
        return pd.to_datetime(timestamps)

    def _build_cond_emb(
            self,
            time_tensor: Optional[torch.Tensor],
            *,
            batch_size: int,
            device: torch.device,
            dtype: torch.dtype,
    ) -> torch.Tensor:
        r'''Build the month/hour conditioning embedding.'''
        if not self.use_time_cond:
            return torch.zeros(
                batch_size,
                self.cond_dim,
                device=device,
                dtype=dtype,
            )
        if time_tensor is None:
            raise KeyError(
                f"'{self.time_key}' is required when use_time_cond=True."
            )
        decoded = self._decode_time_index(
            time_tensor.detach().cpu().double().numpy()
        )
        if isinstance(decoded, pd.DatetimeIndex):
            months = decoded.month.to_numpy(dtype=np.float32)
            hours = decoded.hour.to_numpy(dtype=np.float32)
        else:
            months = np.asarray(
                [item.month for item in decoded],
                dtype=np.float32,
            )
            hours = np.asarray(
                [item.hour for item in decoded],
                dtype=np.float32,
            )

        month_tensor = torch.as_tensor(
            months,
            device=device,
            dtype=dtype,
        )
        hour_tensor = torch.as_tensor(
            hours,
            device=device,
            dtype=dtype,
        )
        cond_emb = self.month_embedder(month_tensor)
        cond_emb = cond_emb + self.hour_embedder(hour_tensor)
        return cond_emb.to(dtype=dtype)

    def _weighted_loss(
            self,
            pred_surface: torch.Tensor,
            pred_level: torch.Tensor,
            target_surface: torch.Tensor,
            target_level: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r'''Return total, surface, and level losses in normalized state space.'''
        surface_error = (
            pred_surface - target_surface
        ).abs().pow(self.loss_pow)
        level_error = (
            pred_level - target_level
        ).abs().pow(self.loss_pow)
        lat_weights = self.lat_weights.to(
            dtype=surface_error.dtype,
            device=surface_error.device,
        )
        surface_loss = (
            surface_error * lat_weights
        ).mean()
        level_loss = (
            level_error * lat_weights
        ).mean()
        total_loss = surface_loss + level_loss
        return total_loss, surface_loss, level_loss

    def _log_losses(
            self,
            *,
            prefix: str,
            total_loss: torch.Tensor,
            surface_loss: torch.Tensor,
            level_loss: torch.Tensor,
            batch_size: int,
    ) -> None:
        r'''Log total and component losses.'''
        log_kwargs = dict(
            on_step=(prefix == "train"),
            on_epoch=True,
            prog_bar=(prefix != "train"),
            sync_dist=True,
            batch_size=batch_size,
        )
        self.log(
            f"{prefix}/loss",
            total_loss,
            **log_kwargs,
        )
        self.log(
            f"{prefix}/surface_loss",
            surface_loss,
            **log_kwargs,
        )
        self.log(
            f"{prefix}/level_loss",
            level_loss,
            **log_kwargs,
        )
