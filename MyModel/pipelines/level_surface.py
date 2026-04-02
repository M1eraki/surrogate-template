#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Pre/post adapters for level/surface branch models.'''

# System modules
import logging
from typing import Dict, Iterable, Optional, Sequence, Tuple

# External modules
import torch

# Internal modules
from .post_module import PostModule
from .pre_module import PreModule


main_logger = logging.getLogger(__name__)


__all__ = [
    "LevelSurfaceResidualPrediction",
    "LevelSurfaceSelectionNormalization",
]


def _load_stats(
        stats_path: Optional[str],
) -> Dict[str, torch.Tensor]:
    r'''Load a statistics dictionary from disk.'''
    if stats_path is None:
        return {}
    try:
        stats = torch.load(
            stats_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        stats = torch.load(
            stats_path,
            map_location="cpu",
        )
    return {
        key: torch.as_tensor(value, dtype=torch.float32)
        for key, value in stats.items()
    }


def _resolve_tensor(
        values: Optional[Iterable[float]],
        stats: Dict[str, torch.Tensor],
        stats_key: str,
        tensor_name: str,
) -> torch.Tensor:
    r'''Resolve a tensor from config values or a stats file.'''
    if values is not None:
        return torch.as_tensor(values, dtype=torch.float32)
    if stats_key in stats:
        return stats[stats_key].to(dtype=torch.float32)
    raise ValueError(
        f"Could not resolve {tensor_name}. Provide it "
        f"explicitly or include '{stats_key}' in stats_path."
    )


def _normalize_indices(
        indices: Sequence[int],
) -> Tuple[int, ...]:
    r'''Convert configured indices to an immutable tuple.'''
    return tuple(int(idx) for idx in indices)


def _select_time_slice(
        state_tensor: torch.Tensor,
        time_index: int,
) -> torch.Tensor:
    r'''Select a single time step when a window is provided.'''
    if state_tensor.ndim == 6:
        return state_tensor[:, time_index]
    if state_tensor.ndim == 5:
        return state_tensor
    raise ValueError(
        "Expected a state tensor with shape "
        f"(B, T, V, L, X, Y) or (B, V, L, X, Y), "
        f"got {tuple(state_tensor.shape)}."
    )


def _extract_level_surface(
        state_tensor: torch.Tensor,
        level_variable_indices: Tuple[int, ...],
        surface_variable_indices: Tuple[int, ...],
        surface_level_index: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r'''Extract split level and surface tensors from a state tensor.'''
    if state_tensor.ndim != 5:
        raise ValueError(
            "Expected state tensor with shape "
            f"(B, V, L, X, Y), got {tuple(state_tensor.shape)}."
        )
    level_tensor = state_tensor[
        :, level_variable_indices, :, ...
    ]
    surface_tensor = state_tensor[
        :, surface_variable_indices, surface_level_index, ...
    ]
    return level_tensor, surface_tensor


def _split_stats(
        stats_tensor: torch.Tensor,
        *,
        level_variable_indices: Tuple[int, ...],
        surface_variable_indices: Tuple[int, ...],
        level_count: int,
        spatial_shape: Tuple[int, int],
        tensor_name: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r'''Split flattened stats into level and surface branches.'''
    n_level_vars = len(level_variable_indices)
    n_surface_vars = len(surface_variable_indices)
    n_level_channels = n_level_vars * int(level_count)
    n_surface_channels = n_surface_vars
    n_required = n_level_channels + n_surface_channels

    if stats_tensor.shape[0] < n_required:
        raise ValueError(
            f"{tensor_name} has only {stats_tensor.shape[0]} channels, "
            f"but {n_required} are required."
        )

    if stats_tensor.ndim == 1:
        level_stats = stats_tensor[
            :n_level_channels
        ].reshape(
            1, n_level_vars, int(level_count), 1, 1,
        )
        surface_stats = stats_tensor[
            n_level_channels:n_required
        ].reshape(
            1, n_surface_vars, 1, 1,
        )
        return level_stats, surface_stats

    if stats_tensor.ndim == 3:
        if tuple(stats_tensor.shape[-2:]) != spatial_shape:
            raise ValueError(
                f"{tensor_name} has spatial shape "
                f"{tuple(stats_tensor.shape[-2:])}, expected "
                f"{spatial_shape}."
            )
        level_stats = stats_tensor[
            :n_level_channels
        ].reshape(
            1, n_level_vars, int(level_count), *spatial_shape,
        )
        surface_stats = stats_tensor[
            n_level_channels:n_required
        ].reshape(
            1, n_surface_vars, *spatial_shape,
        )
        return level_stats, surface_stats

    raise ValueError(
        f"{tensor_name} must be 1D or 3D, got "
        f"shape {tuple(stats_tensor.shape)}."
    )


class LevelSurfaceSelectionNormalization(PreModule):
    r'''Select and normalize separate level/surface branches.'''

    def __init__(
            self,
            level_variable_indices: Sequence[int],
            surface_variable_indices: Sequence[int],
            surface_level_index: int = 0,
            input_time_index: int = -1,
            in_mean: Optional[Iterable[float]] = None,
            in_std: Optional[Iterable[float]] = None,
            stats_path: Optional[str] = None,
            mean_key: str = "in_mean",
            std_key: str = "in_std",
            epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        stats = _load_stats(stats_path)
        self.level_variable_indices = _normalize_indices(
            level_variable_indices,
        )
        self.surface_variable_indices = _normalize_indices(
            surface_variable_indices,
        )
        if not self.level_variable_indices:
            raise ValueError(
                "level_variable_indices must not be empty."
            )
        if not self.surface_variable_indices:
            raise ValueError(
                "surface_variable_indices must not be empty."
            )
        self.surface_level_index = int(surface_level_index)
        self.input_time_index = int(input_time_index)
        self.epsilon = float(epsilon)
        self.register_buffer(
            "mean",
            _resolve_tensor(
                values=in_mean,
                stats=stats,
                stats_key=mean_key,
                tensor_name="input mean",
            ),
        )
        self.register_buffer(
            "std",
            _resolve_tensor(
                values=in_std,
                stats=stats,
                stats_key=std_key,
                tensor_name="input std",
            ),
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            *args: object,
            **kwargs: object,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r'''Return normalized level and surface branch tensors.'''
        state_tensor = _select_time_slice(
            in_tensor, self.input_time_index,
        )
        level_tensor, surface_tensor = _extract_level_surface(
            state_tensor=state_tensor,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            surface_level_index=self.surface_level_index,
        )
        level_mean, surface_mean = _split_stats(
            self.mean,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            level_count=level_tensor.shape[2],
            spatial_shape=tuple(level_tensor.shape[-2:]),
            tensor_name="input mean",
        )
        level_std, surface_std = _split_stats(
            self.std,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            level_count=level_tensor.shape[2],
            spatial_shape=tuple(level_tensor.shape[-2:]),
            tensor_name="input std",
        )
        level_tensor = (
            level_tensor - level_mean
        ) / (level_std + self.epsilon)
        surface_tensor = (
            surface_tensor - surface_mean
        ) / (surface_std + self.epsilon)
        return level_tensor, surface_tensor


class LevelSurfaceResidualPrediction(PostModule):
    r'''Convert split branch predictions back to full state space.'''

    def __init__(
            self,
            level_variable_indices: Sequence[int],
            surface_variable_indices: Sequence[int],
            surface_level_index: int = 0,
            res_mean: Optional[Iterable[float]] = None,
            res_std: Optional[Iterable[float]] = None,
            stats_path: Optional[str] = None,
            mean_key: str = "res_mean",
            std_key: str = "res_std",
            epsilon: float = 1e-6,
            predict_residual: bool = True,
    ) -> None:
        super().__init__()
        stats = _load_stats(stats_path)
        self.level_variable_indices = _normalize_indices(
            level_variable_indices,
        )
        self.surface_variable_indices = _normalize_indices(
            surface_variable_indices,
        )
        if not self.level_variable_indices:
            raise ValueError(
                "level_variable_indices must not be empty."
            )
        if not self.surface_variable_indices:
            raise ValueError(
                "surface_variable_indices must not be empty."
            )
        self.surface_level_index = int(surface_level_index)
        self.epsilon = float(epsilon)
        self.predict_residual = bool(predict_residual)
        self.register_buffer(
            "mean",
            _resolve_tensor(
                values=res_mean,
                stats=stats,
                stats_key=mean_key,
                tensor_name="output mean",
            ),
        )
        self.register_buffer(
            "std",
            _resolve_tensor(
                values=res_std,
                stats=stats,
                stats_key=std_key,
                tensor_name="output std",
            ),
        )

    def to_latent(
            self,
            target: torch.Tensor,
            initial: torch.Tensor,
            *args: object,
            **kwargs: object,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r'''Convert target branches to latent residual space.'''
        target_level, target_surface = _extract_level_surface(
            state_tensor=target,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            surface_level_index=self.surface_level_index,
        )
        initial_level, initial_surface = _extract_level_surface(
            state_tensor=initial,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            surface_level_index=self.surface_level_index,
        )
        if self.predict_residual:
            target_level = target_level - initial_level
            target_surface = target_surface - initial_surface
        level_mean, surface_mean = _split_stats(
            self.mean,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            level_count=initial_level.shape[2],
            spatial_shape=tuple(initial_level.shape[-2:]),
            tensor_name="output mean",
        )
        level_std, surface_std = _split_stats(
            self.std,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            level_count=initial_level.shape[2],
            spatial_shape=tuple(initial_level.shape[-2:]),
            tensor_name="output std",
        )
        latent_level = (
            target_level - level_mean
        ) / (level_std + self.epsilon)
        latent_surface = (
            target_surface - surface_mean
        ) / (surface_std + self.epsilon)
        return latent_level, latent_surface

    def forward(
            self,
            prediction: Tuple[torch.Tensor, torch.Tensor],
            initial: torch.Tensor,
            *args: object,
            **kwargs: object,
    ) -> torch.Tensor:
        r'''Decode split branch predictions back to a full state.'''
        if (
            not isinstance(prediction, (tuple, list))
            or len(prediction) != 2
        ):
            raise ValueError(
                "prediction must be a 2-tuple "
                "(pred_level, pred_surface)."
            )
        pred_level, pred_surface = prediction
        initial_level, initial_surface = _extract_level_surface(
            state_tensor=initial,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            surface_level_index=self.surface_level_index,
        )
        level_mean, surface_mean = _split_stats(
            self.mean,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            level_count=initial_level.shape[2],
            spatial_shape=tuple(initial_level.shape[-2:]),
            tensor_name="output mean",
        )
        level_std, surface_std = _split_stats(
            self.std,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            level_count=initial_level.shape[2],
            spatial_shape=tuple(initial_level.shape[-2:]),
            tensor_name="output std",
        )

        decoded_level = pred_level * level_std + level_mean
        decoded_surface = pred_surface * surface_std + surface_mean
        if self.predict_residual:
            decoded_level = initial_level + decoded_level
            decoded_surface = initial_surface + decoded_surface

        out_tensor = initial.clone()
        out_tensor[:, self.level_variable_indices, :, ...] = (
            decoded_level
        )
        out_tensor[
            :,
            self.surface_variable_indices,
            self.surface_level_index,
            ...,
        ] = decoded_surface
        return out_tensor
