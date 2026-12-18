#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Adapters for single-state residual prediction workflows.

These modules are useful when a model consumes a single zarr
variable that internally contains both multi-level and surface
fields along a shared variable axis, like the existing
``same_arch`` transformer training scripts.
'''

# System modules
import logging
from typing import Dict, Iterable, Optional, Sequence

# External modules
import torch

# Internal modules
from flow_core.post_processing.module import PostModule
from flow_core.pre_processing.module import PreModule


main_logger = logging.getLogger(__name__)


__all__ = [
    "SingleStateSelectionNormalization",
    "SingleStateResidualPrediction",
]


def _load_stats(
        stats_path: Optional[str],
) -> Dict[str, torch.Tensor]:
    r'''Load a statistics dictionary from disk.

    Parameters
    ----------
    stats_path : str or None
        Path to a ``torch.save`` payload. Returns an empty
        dictionary when ``None``.

    Returns
    -------
    Dict[str, torch.Tensor]
        Mapping of statistics keys to float32 tensors.
    '''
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
    numeric_stats: Dict[str, torch.Tensor] = {}
    for key, value in stats.items():
        try:
            numeric_stats[key] = torch.as_tensor(
                value, dtype=torch.float32,
            )
        except (TypeError, ValueError, RuntimeError):
            main_logger.debug(
                "Skipping non-numeric stats entry '%s' "
                "from %s.",
                key,
                stats_path,
            )
    return numeric_stats


def _resolve_tensor(
        values: Optional[Iterable[float]],
        stats: Dict[str, torch.Tensor],
        stats_key: str,
        tensor_name: str,
) -> torch.Tensor:
    r'''Resolve a tensor from config values or a stats file.

    Parameters
    ----------
    values : iterable of float or None
        Explicit values from the config.
    stats : Dict[str, torch.Tensor]
        Previously-loaded statistics dictionary.
    stats_key : str
        Key to look up in ``stats`` when ``values`` is
        ``None``.
    tensor_name : str
        Human-readable tensor name for error messages.

    Returns
    -------
    torch.Tensor
        Resolved float32 tensor.

    Raises
    ------
    ValueError
        If neither explicit values nor the requested stats
        entry are available.
    '''
    if values is not None:
        return torch.as_tensor(values, dtype=torch.float32)
    if stats_key in stats:
        return stats[stats_key].to(dtype=torch.float32)
    raise ValueError(
        f"Could not resolve {tensor_name}. Provide it "
        f"explicitly or include '{stats_key}' in stats_path."
    )


def _prepare_pre_buffer(
        tensor: torch.Tensor,
) -> torch.Tensor:
    r'''Prepare a stats tensor for ``(B, T, C, X, Y)`` inputs.'''
    if tensor.ndim == 1:
        return tensor.view(1, 1, -1, 1, 1)
    if tensor.ndim == 3:
        return tensor.unsqueeze(0).unsqueeze(0)
    raise ValueError(
        "Expected 1D or 3D statistics for pre-processing, "
        f"got shape {tuple(tensor.shape)}."
    )


def _prepare_post_buffer(
        tensor: torch.Tensor,
) -> torch.Tensor:
    r'''Prepare a stats tensor for ``(B, C, X, Y)`` outputs.'''
    if tensor.ndim == 1:
        return tensor.view(1, -1, 1, 1)
    if tensor.ndim == 3:
        return tensor.unsqueeze(0)
    raise ValueError(
        "Expected 1D or 3D statistics for post-processing, "
        f"got shape {tuple(tensor.shape)}."
    )


def _normalize_indices(
        indices: Sequence[int],
) -> tuple[int, ...]:
    r'''Convert indices to an immutable validated tuple.'''
    return tuple(int(idx) for idx in indices)


def _extract_channels(
        state_tensor: torch.Tensor,
        level_variable_indices: tuple[int, ...],
        surface_variable_indices: tuple[int, ...],
        surface_level_index: int,
) -> torch.Tensor:
    r'''Extract flattened level and surface channels.

    Parameters
    ----------
    state_tensor : torch.Tensor
        Tensor shaped either ``(B, T, V, L, X, Y)`` or
        ``(B, V, L, X, Y)``.
    level_variable_indices : tuple of int
        Variable indices that should keep their full vertical
        structure.
    surface_variable_indices : tuple of int
        Variable indices that should be sampled only at the
        configured surface level.
    surface_level_index : int
        Level index used for surface variables.

    Returns
    -------
    torch.Tensor
        Flattened tensor shaped either ``(B, T, C, X, Y)`` or
        ``(B, C, X, Y)``.
    '''
    if state_tensor.ndim not in (5, 6):
        raise ValueError(
            "Expected a 5D or 6D state tensor, got "
            f"shape {tuple(state_tensor.shape)}."
        )

    has_time = state_tensor.ndim == 6
    channel_dim = 2 if has_time else 1
    spatial_shape = state_tensor.shape[-2:]
    pieces = []

    if level_variable_indices:
        if has_time:
            level_state = state_tensor[
                :, :, level_variable_indices, :, ...
            ]
            level_state = level_state.reshape(
                level_state.size(0),
                level_state.size(1),
                -1,
                *spatial_shape,
            )
        else:
            level_state = state_tensor[
                :, level_variable_indices, :, ...
            ]
            level_state = level_state.reshape(
                level_state.size(0),
                -1,
                *spatial_shape,
            )
        pieces.append(level_state)

    if surface_variable_indices:
        if has_time:
            surface_state = state_tensor[
                :, :,
                surface_variable_indices,
                surface_level_index,
                ...,
            ]
        else:
            surface_state = state_tensor[
                :,
                surface_variable_indices,
                surface_level_index,
                ...,
            ]
        pieces.append(surface_state)

    if not pieces:
        raise ValueError(
            "At least one level or surface variable index "
            "must be configured."
        )

    if len(pieces) == 1:
        return pieces[0]
    return torch.cat(pieces, dim=channel_dim)


class SingleStateSelectionNormalization(PreModule):
    r'''Select, flatten, and normalize a single state tensor.'''

    def __init__(
            self,
            level_variable_indices: Sequence[int],
            surface_variable_indices: Sequence[int],
            surface_level_index: int = 0,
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
            level_variable_indices
        )
        self.surface_variable_indices = _normalize_indices(
            surface_variable_indices
        )
        self.surface_level_index = int(surface_level_index)
        self.epsilon = float(epsilon)
        self.mean: torch.Tensor
        self.std: torch.Tensor
        self.register_buffer(
            "mean",
            _prepare_pre_buffer(
                _resolve_tensor(
                    values=in_mean,
                    stats=stats,
                    stats_key=mean_key,
                    tensor_name="input mean",
                )
            ),
        )
        self.register_buffer(
            "std",
            _prepare_pre_buffer(
                _resolve_tensor(
                    values=in_std,
                    stats=stats,
                    stats_key=std_key,
                    tensor_name="input std",
                )
            ),
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            *args: object,
            **kwargs: object,
    ) -> torch.Tensor:
        r'''Return a normalized network-ready tensor.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Input state window shaped ``(B, T, V, L, X, Y)``.

        Returns
        -------
        torch.Tensor
            Tensor shaped ``(B, T * C, X, Y)``.
        '''
        channel_tensor = _extract_channels(
            state_tensor=in_tensor,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            surface_level_index=self.surface_level_index,
        )
        normalized = (
            channel_tensor - self.mean
        ) / (self.std + self.epsilon)
        return normalized.reshape(
            normalized.size(0),
            -1,
            *normalized.shape[-2:],
        )


class SingleStateResidualPrediction(PostModule):
    r'''Convert residual channels back to physical state space.'''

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
    ) -> None:
        super().__init__()
        stats = _load_stats(stats_path)
        self.level_variable_indices = _normalize_indices(
            level_variable_indices
        )
        self.surface_variable_indices = _normalize_indices(
            surface_variable_indices
        )
        self.surface_level_index = int(surface_level_index)
        self.epsilon = float(epsilon)
        self.mean: torch.Tensor
        self.std: torch.Tensor
        self.register_buffer(
            "mean",
            _prepare_post_buffer(
                _resolve_tensor(
                    values=res_mean,
                    stats=stats,
                    stats_key=mean_key,
                    tensor_name="residual mean",
                )
            ),
        )
        self.register_buffer(
            "std",
            _prepare_post_buffer(
                _resolve_tensor(
                    values=res_std,
                    stats=stats,
                    stats_key=std_key,
                    tensor_name="residual std",
                )
            ),
        )

    def _level_count(
            self,
            initial: torch.Tensor,
    ) -> int:
        r'''Return the number of vertical levels in a state tensor.'''
        if initial.ndim != 5:
            raise ValueError(
                "Expected initial state with shape "
                f"(B, V, L, X, Y), got {tuple(initial.shape)}."
            )
        return int(initial.shape[2])

    def _expected_channels(
            self,
            level_count: int,
    ) -> int:
        r'''Return the expected flattened channel count.'''
        return (
            len(self.level_variable_indices) * level_count
            + len(self.surface_variable_indices)
        )

    def to_latent(
            self,
            target: torch.Tensor,
            initial: torch.Tensor,
            *args: object,
            **kwargs: object,
    ) -> torch.Tensor:
        r'''Map a physical target state to latent residual space.'''
        target_channels = _extract_channels(
            state_tensor=target,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            surface_level_index=self.surface_level_index,
        )
        initial_channels = _extract_channels(
            state_tensor=initial,
            level_variable_indices=self.level_variable_indices,
            surface_variable_indices=self.surface_variable_indices,
            surface_level_index=self.surface_level_index,
        )
        residual = target_channels - initial_channels
        return (residual - self.mean) / (self.std + self.epsilon)

    def forward(
            self,
            prediction: torch.Tensor,
            initial: torch.Tensor,
            *args: object,
            **kwargs: object,
    ) -> torch.Tensor:
        r'''Decode latent residual channels to a physical state.'''
        level_count = self._level_count(initial)
        expected_channels = self._expected_channels(level_count)
        if prediction.ndim != 4:
            raise ValueError(
                "Expected prediction with shape "
                f"(B, C, X, Y), got {tuple(prediction.shape)}."
            )
        if prediction.shape[1] != expected_channels:
            raise ValueError(
                f"Prediction has {prediction.shape[1]} channels, "
                f"expected {expected_channels}."
            )

        decoded = prediction * self.std + self.mean
        out_tensor = initial.clone()
        offset = 0

        if self.level_variable_indices:
            n_level_channels = (
                len(self.level_variable_indices) * level_count
            )
            level_residual = decoded[
                :, offset:offset + n_level_channels
            ]
            level_residual = level_residual.reshape(
                decoded.size(0),
                len(self.level_variable_indices),
                level_count,
                *decoded.shape[-2:],
            )
            out_tensor[:, self.level_variable_indices, :, ...] = (
                initial[:, self.level_variable_indices, :, ...]
                + level_residual
            )
            offset += n_level_channels

        if self.surface_variable_indices:
            surface_residual = decoded[:, offset:, ...]
            out_tensor[
                :,
                self.surface_variable_indices,
                self.surface_level_index,
                ...,
            ] = (
                initial[
                    :,
                    self.surface_variable_indices,
                    self.surface_level_index,
                    ...,
                ]
                + surface_residual
            )

        return out_tensor
