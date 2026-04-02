#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Training and forecast modules for level/surface residual models.'''

# System modules
import logging
import re
from typing import Any, Dict, Iterable, Optional, Tuple

# External modules
import numpy as np
import pandas as pd
import torch

try:  # pragma: no cover - optional dependency
    import cftime
except ImportError:  # pragma: no cover
    cftime = None

# Internal modules
from .forecast_module import ForecastModule
from .train_module import TrainingModule
from MyModel.pipelines import PostPipeline, PrePipeline


main_logger = logging.getLogger(__name__)


__all__ = [
    "LevelSurfaceResidualForecastModule",
    "LevelSurfaceResidualTrainingModule",
]


_TIME_UNITS = {
    "day": "D",
    "days": "D",
    "hour": "h",
    "hours": "h",
    "hr": "h",
    "hrs": "h",
    "minute": "m",
    "minutes": "m",
    "min": "m",
    "mins": "m",
    "second": "s",
    "seconds": "s",
    "sec": "s",
    "secs": "s",
}
_TIME_UNIT_RE = re.compile(
    r"^(?P<unit>[A-Za-z]+)\s+since\s+(?P<origin>.+)$",
)
_PANDAS_CALENDARS = {
    "gregorian",
    "proleptic_gregorian",
    "standard",
}


def _load_optional_tensor(
        values: Optional[Iterable[float]],
        tensor_path: Optional[str],
        tensor_key: str,
) -> Optional[torch.Tensor]:
    r'''Load an optional tensor from config values or a stats file.'''
    if values is not None:
        return torch.as_tensor(values, dtype=torch.float32)
    if tensor_path is None:
        return None
    try:
        payload = torch.load(
            tensor_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        payload = torch.load(
            tensor_path,
            map_location="cpu",
        )
    if tensor_key not in payload:
        raise ValueError(
            f"'{tensor_key}' not found in {tensor_path}."
        )
    return torch.as_tensor(
        payload[tensor_key],
        dtype=torch.float32,
    )


def _maybe_register_buffer(
        module: torch.nn.Module,
        name: str,
        tensor: Optional[torch.Tensor],
) -> None:
    r'''Register an optional tensor as a buffer when present.'''
    if tensor is None:
        setattr(module, name, None)
    else:
        module.register_buffer(name, tensor)


def _axis_weight_view(
        error: torch.Tensor,
        weights: torch.Tensor,
        axis: int,
) -> torch.Tensor:
    r'''Reshape a 1D weight tensor for broadcasting.'''
    axis = axis if axis >= 0 else error.ndim + axis
    if axis < 0 or axis >= error.ndim:
        raise ValueError(
            f"Axis {axis} is invalid for shape "
            f"{tuple(error.shape)}."
        )
    view_shape = [1] * error.ndim
    view_shape[axis] = weights.numel()
    return weights.view(*view_shape)


def _select_condition_tensor(
        mapping: Dict[str, Any],
        key: Optional[str],
        time_index: int,
) -> Optional[torch.Tensor]:
    r'''Extract an optional scalar condition tensor from a batch.'''
    if key is None or key not in mapping:
        return None
    value = mapping[key]
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)

    if value.ndim == 0:
        value = value.unsqueeze(0)
    elif value.ndim >= 2:
        value = value[:, time_index, ...]

    if value.ndim > 1:
        value = value.reshape(value.shape[0], -1)
        if value.shape[1] != 1:
            raise ValueError(
                f"Condition '{key}' must resolve to one scalar "
                f"per sample, got shape {tuple(value.shape)}."
            )
        value = value[:, 0]
    return value


def _decode_cf_time_to_month_hour(
        time_values: Any,
        *,
        time_units: str,
        time_calendar: Optional[str],
) -> Tuple[np.ndarray, np.ndarray]:
    r'''Decode CF-encoded numeric time values to month/hour arrays.'''
    if torch.is_tensor(time_values):
        values = time_values.detach().cpu().numpy()
    else:
        values = np.asarray(time_values)
    flat = values.reshape(-1)
    calendar = (
        "standard" if time_calendar is None
        else str(time_calendar)
    )

    if np.issubdtype(flat.dtype, np.datetime64):
        timestamps = pd.DatetimeIndex(
            pd.to_datetime(flat),
        )
        return (
            timestamps.month.to_numpy(
                dtype=np.int64,
            ).reshape(values.shape),
            timestamps.hour.to_numpy(
                dtype=np.int64,
            ).reshape(values.shape),
        )

    if cftime is not None:  # pragma: no branch
        decoded = cftime.num2date(
            flat,
            units=time_units,
            calendar=calendar,
            only_use_cftime_datetimes=False,
            only_use_python_datetimes=True,
        )
        decoded = np.atleast_1d(decoded)
        months = np.asarray(
            [curr.month for curr in decoded],
            dtype=np.int64,
        ).reshape(values.shape)
        hours = np.asarray(
            [curr.hour for curr in decoded],
            dtype=np.int64,
        ).reshape(values.shape)
        return months, hours

    if calendar not in _PANDAS_CALENDARS:
        raise ImportError(
            "Decoding numeric times for calendar "
            f"'{calendar}' requires cftime."
        )

    match = _TIME_UNIT_RE.match(time_units.strip())
    if match is None:
        raise ValueError(
            f"Unsupported CF time units: {time_units}"
        )
    unit = match.group("unit").lower()
    if unit not in _TIME_UNITS:
        raise ValueError(
            f"Unsupported CF time unit '{unit}' in "
            f"{time_units}."
        )
    origin = pd.Timestamp(match.group("origin").strip())
    timestamps = pd.DatetimeIndex(
        origin + pd.to_timedelta(
            flat.astype(np.float64),
            unit=_TIME_UNITS[unit],
        )
    )
    return (
        timestamps.month.to_numpy(
            dtype=np.int64,
        ).reshape(values.shape),
        timestamps.hour.to_numpy(
            dtype=np.int64,
        ).reshape(values.shape),
    )


class _ConditioningMixin(object):
    r'''Shared helpers for optional datetime and pseudo-time inputs.'''

    def _init_conditioning(
            self,
            *,
            calendar_month_key: Optional[str],
            calendar_hour_key: Optional[str],
            time_key: Optional[str],
            time_units: Optional[str],
            time_calendar: Optional[str],
            pseudo_time_key: Optional[str],
            condition_time_index: int,
    ) -> None:
        self.calendar_month_key = calendar_month_key
        self.calendar_hour_key = calendar_hour_key
        self.time_key = time_key
        self.time_units = time_units
        self.time_calendar = time_calendar
        self.pseudo_time_key = pseudo_time_key
        self.condition_time_index = int(condition_time_index)

    def _resolve_calendar_inputs(
            self,
            mapping: Dict[str, Any],
            device: torch.device,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        r'''Resolve optional calendar conditioning tensors.'''
        month = _select_condition_tensor(
            mapping,
            self.calendar_month_key,
            self.condition_time_index,
        )
        hour = _select_condition_tensor(
            mapping,
            self.calendar_hour_key,
            self.condition_time_index,
        )
        if month is not None or hour is not None:
            if month is None or hour is None:
                raise ValueError(
                    "calendar_month_key and "
                    "calendar_hour_key must both be "
                    "provided when one is available."
                )
            return (
                month.to(device=device, dtype=torch.long),
                hour.to(device=device, dtype=torch.long),
            )

        if (
            self.time_key is None
            or self.time_units is None
            or self.time_key not in mapping
        ):
            return None, None

        raw_time = mapping[self.time_key]
        if torch.is_tensor(raw_time):
            if raw_time.ndim == 0:
                raw_time = raw_time.unsqueeze(0)
            elif raw_time.ndim >= 2:
                raw_time = raw_time[
                    :, self.condition_time_index, ...
                ]
            if raw_time.ndim > 1:
                raw_time = raw_time.reshape(
                    raw_time.shape[0], -1,
                )
                if raw_time.shape[1] != 1:
                    raise ValueError(
                        f"Time condition '{self.time_key}' "
                        "must resolve to one scalar per "
                        f"sample, got shape "
                        f"{tuple(raw_time.shape)}."
                    )
                raw_time = raw_time[:, 0]
        else:
            raw_time = np.asarray(raw_time)
            if raw_time.ndim == 0:
                raw_time = raw_time[None]
            elif raw_time.ndim >= 2:
                raw_time = raw_time[
                    :, self.condition_time_index, ...
                ]
            if raw_time.ndim > 1:
                raw_time = raw_time.reshape(
                    raw_time.shape[0], -1,
                )
                if raw_time.shape[1] != 1:
                    raise ValueError(
                        f"Time condition '{self.time_key}' "
                        "must resolve to one scalar per "
                        f"sample, got shape "
                        f"{tuple(raw_time.shape)}."
                    )
                raw_time = raw_time[:, 0]
        month_np, hour_np = _decode_cf_time_to_month_hour(
            raw_time,
            time_units=self.time_units,
            time_calendar=self.time_calendar,
        )
        return (
            torch.as_tensor(
                month_np,
                device=device,
                dtype=torch.long,
            ),
            torch.as_tensor(
                hour_np,
                device=device,
                dtype=torch.long,
            ),
        )

    def _resolve_pseudo_time(
            self,
            mapping: Dict[str, Any],
            device: torch.device,
    ) -> Optional[torch.Tensor]:
        r'''Resolve an optional pseudo-time tensor.'''
        pseudo_time = _select_condition_tensor(
            mapping,
            self.pseudo_time_key,
            self.condition_time_index,
        )
        if pseudo_time is None:
            return None
        return pseudo_time.to(device=device)


class LevelSurfaceResidualTrainingModule(
    _ConditioningMixin,
    TrainingModule,
):
    r'''Training module for split level/surface residual models.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            state_key: str,
            pipeline_key: str = "state",
            calendar_month_key: Optional[str] = None,
            calendar_hour_key: Optional[str] = None,
            time_key: Optional[str] = "time",
            time_units: Optional[str] = None,
            time_calendar: Optional[str] = None,
            pseudo_time_key: Optional[str] = None,
            condition_time_index: int = -1,
            lat_weights: Optional[Iterable[float]] = None,
            lat_weights_path: Optional[str] = None,
            lat_weights_key: str = "lat_weights",
            latitude_dim: int = -1,
            level_weights: Optional[Iterable[float]] = None,
            level_weights_path: Optional[str] = None,
            level_weights_key: str = "level_weights",
            level_dim: int = 2,
            level_variable_weights: Optional[Iterable[float]] = None,
            level_variable_dim: int = 1,
            surface_variable_weights: Optional[Iterable[float]] = None,
            surface_variable_dim: int = 1,
            level_loss_weight: float = 1.0,
            surface_loss_weight: float = 1.0,
            loss_pow: int = 2,
            **kwargs: Any,
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
            **kwargs,
        )
        self.state_key = state_key
        self.pipeline_key = pipeline_key
        self.latitude_dim = int(latitude_dim)
        self.level_dim = int(level_dim)
        self.level_variable_dim = int(level_variable_dim)
        self.surface_variable_dim = int(surface_variable_dim)
        self.level_loss_weight = float(level_loss_weight)
        self.surface_loss_weight = float(
            surface_loss_weight,
        )
        self.loss_pow = int(loss_pow)
        self._init_conditioning(
            calendar_month_key=calendar_month_key,
            calendar_hour_key=calendar_hour_key,
            time_key=time_key,
            time_units=time_units,
            time_calendar=time_calendar,
            pseudo_time_key=pseudo_time_key,
            condition_time_index=condition_time_index,
        )

        _maybe_register_buffer(
            self,
            "lat_weights",
            _load_optional_tensor(
                lat_weights,
                lat_weights_path,
                lat_weights_key,
            ),
        )
        _maybe_register_buffer(
            self,
            "level_weights",
            _load_optional_tensor(
                level_weights,
                level_weights_path,
                level_weights_key,
            ),
        )
        _maybe_register_buffer(
            self,
            "level_variable_weights",
            (
                None if level_variable_weights is None
                else torch.as_tensor(
                    level_variable_weights,
                    dtype=torch.float32,
                )
            ),
        )
        _maybe_register_buffer(
            self,
            "surface_variable_weights",
            (
                None if surface_variable_weights is None
                else torch.as_tensor(
                    surface_variable_weights,
                    dtype=torch.float32,
                )
            ),
        )

    def _reduce_level_error(
            self,
            error: torch.Tensor,
    ) -> torch.Tensor:
        r'''Apply optional weights and reduce level error.'''
        weighted = error
        if getattr(self, "lat_weights", None) is not None:
            weighted = weighted * _axis_weight_view(
                weighted,
                self.lat_weights,
                self.latitude_dim,
            )
        if getattr(self, "level_weights", None) is not None:
            weighted = weighted * _axis_weight_view(
                weighted,
                self.level_weights,
                self.level_dim,
            )
        if (
            getattr(self, "level_variable_weights", None)
            is not None
        ):
            weighted = weighted * _axis_weight_view(
                weighted,
                self.level_variable_weights,
                self.level_variable_dim,
            )
        return weighted.mean()

    def _reduce_surface_error(
            self,
            error: torch.Tensor,
    ) -> torch.Tensor:
        r'''Apply optional weights and reduce surface error.'''
        weighted = error
        if getattr(self, "lat_weights", None) is not None:
            weighted = weighted * _axis_weight_view(
                weighted,
                self.lat_weights,
                self.latitude_dim,
            )
        if (
            getattr(self, "surface_variable_weights", None)
            is not None
        ):
            weighted = weighted * _axis_weight_view(
                weighted,
                self.surface_variable_weights,
                self.surface_variable_dim,
            )
        return weighted.mean()

    def estimate_loss(
            self,
            batch: Dict[str, Any],
            prefix: str = "train",
    ) -> Dict[str, Any]:
        r'''Estimate the loss for a level/surface branch model.'''
        if self.state_key not in batch:
            raise KeyError(
                f"Batch does not contain '{self.state_key}'."
            )
        state = batch[self.state_key]
        if state.ndim < 3 or state.shape[1] < 2:
            raise ValueError(
                f"Expected at least two time steps for "
                f"'{self.state_key}', got "
                f"{tuple(state.shape)}."
            )

        input_window = state[:, :-1]
        initial = input_window[:, -1]
        target = state[:, -1]
        input_level, input_surface = self.pre_pipeline[
            self.pipeline_key
        ](input_window)
        target_level, target_surface = self.post_pipeline[
            self.pipeline_key
        ].to_latent(
            target=target,
            initial=initial,
        )
        calendar_month, calendar_hour = (
            self._resolve_calendar_inputs(
                batch, device=state.device,
            )
        )
        pseudo_time = self._resolve_pseudo_time(
            batch, device=state.device,
        )
        prediction = self.network(
            input_level,
            input_surface,
            pseudo_time=pseudo_time,
            calendar_month=calendar_month,
            calendar_hour=calendar_hour,
        )
        if (
            not isinstance(prediction, (tuple, list))
            or len(prediction) != 2
        ):
            raise ValueError(
                "Network must return a 2-tuple "
                "(pred_level, pred_surface)."
            )
        pred_level, pred_surface = prediction
        loss_level = self._reduce_level_error(
            (pred_level - target_level).abs().pow(
                self.loss_pow,
            )
        )
        loss_surface = self._reduce_surface_error(
            (pred_surface - target_surface).abs().pow(
                self.loss_pow,
            )
        )
        loss = (
            self.level_loss_weight * loss_level
            + self.surface_loss_weight * loss_surface
        )
        self.log(
            f"{prefix}/loss",
            loss,
            on_step=(prefix == "train"),
            on_epoch=True,
            prog_bar=(prefix != "train"),
            sync_dist=True,
            batch_size=state.size(0),
        )
        self.log(
            f"{prefix}/loss_level",
            loss_level,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=True,
            batch_size=state.size(0),
        )
        self.log(
            f"{prefix}/loss_surface",
            loss_surface,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=True,
            batch_size=state.size(0),
        )
        return {
            "loss": loss,
            "loss_level": loss_level,
            "loss_surface": loss_surface,
        }


class LevelSurfaceResidualForecastModule(
    _ConditioningMixin,
    ForecastModule,
):
    r'''Forecast module for split level/surface residual models.'''

    def __init__(
            self,
            network: torch.nn.Module,
            pre_pipeline: PrePipeline,
            post_pipeline: PostPipeline,
            state_key: str,
            pipeline_key: str = "state",
            calendar_month_key: Optional[str] = None,
            calendar_hour_key: Optional[str] = None,
            time_key: Optional[str] = None,
            time_units: Optional[str] = None,
            time_calendar: Optional[str] = None,
            pseudo_time_key: Optional[str] = None,
            condition_time_index: int = -1,
    ) -> None:
        super().__init__(
            network=network,
            pre_pipeline=pre_pipeline,
            post_pipeline=post_pipeline,
        )
        self.state_key = state_key
        self.pipeline_key = pipeline_key
        self._init_conditioning(
            calendar_month_key=calendar_month_key,
            calendar_hour_key=calendar_hour_key,
            time_key=time_key,
            time_units=time_units,
            time_calendar=time_calendar,
            pseudo_time_key=pseudo_time_key,
            condition_time_index=condition_time_index,
        )

    def forward(
            self,
            **kwargs: torch.Tensor,
    ) -> Tuple[torch.Tensor]:
        r'''Advance one autoregressive step in physical space.'''
        if self.state_key not in kwargs:
            raise KeyError(
                f"Forecast inputs do not contain "
                f"'{self.state_key}'."
            )
        state = kwargs[self.state_key]
        input_level, input_surface = self.pre_pipeline[
            self.pipeline_key
        ](state)
        calendar_month, calendar_hour = (
            self._resolve_calendar_inputs(
                kwargs, device=state.device,
            )
        )
        pseudo_time = self._resolve_pseudo_time(
            kwargs, device=state.device,
        )
        prediction = self.network(
            input_level,
            input_surface,
            pseudo_time=pseudo_time,
            calendar_month=calendar_month,
            calendar_hour=calendar_hour,
        )
        next_state = self.post_pipeline[
            self.pipeline_key
        ](
            prediction=prediction,
            initial=state[:, -1],
        )
        return (next_state[:, None],)
