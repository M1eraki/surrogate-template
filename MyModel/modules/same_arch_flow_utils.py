#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Utilities for same-arch flow matching modules.'''

# System modules
import logging
import pickle
from typing import Any, Iterable, Optional

# External modules
import torch


main_logger = logging.getLogger(__name__)


__all__ = [
    "broadcast_channel_stats",
    "channels_to_truth",
    "expected_channel_count",
    "flatten_truth_to_channels",
    "load_same_arch_flow_stats",
    "sample_uniform_time",
    "torch_load_weights",
]


def torch_load_weights(path: str, *, trusted: bool = False) -> Any:
    r'''Load a PyTorch payload while tolerating older torch versions.

    Parameters
    ----------
    path : str
        Checkpoint or tensor payload path.
    trusted : bool, default False
        Allow a fallback to ``weights_only=False`` for trusted local
        Lightning checkpoints that contain non-tensor metadata.
    '''
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )
    except pickle.UnpicklingError:
        if not trusted:
            raise
        main_logger.warning(
            "Falling back to torch.load(..., weights_only=False) "
            "for trusted checkpoint '%s'.",
            path,
        )
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )


def load_same_arch_flow_stats(
        stats_path: str,
) -> dict[str, torch.Tensor]:
    r'''Load normalization statistics from disk.'''
    stats = torch_load_weights(stats_path)
    required_keys = (
        "in_mean",
        "in_std",
        "res_mean",
        "res_std",
    )
    missing_keys = [
        key for key in required_keys
        if key not in stats
    ]
    if missing_keys:
        raise KeyError(
            f"Stats file {stats_path} is missing keys "
            f"{tuple(missing_keys)}."
        )
    out_stats = {
        key: torch.as_tensor(stats[key], dtype=torch.float32)
        for key in required_keys
    }
    if "lat_weights" in stats:
        out_stats["lat_weights"] = torch.as_tensor(
            stats["lat_weights"],
            dtype=torch.float32,
        )
    return out_stats


def broadcast_channel_stats(
        stats_tensor: torch.Tensor,
        reference_tensor: torch.Tensor,
) -> torch.Tensor:
    r'''Broadcast channel statistics to match ``reference_tensor``.'''
    if stats_tensor.ndim == 1:
        return stats_tensor.view(
            1,
            -1,
            *([1] * (reference_tensor.ndim - 2)),
        )
    if stats_tensor.ndim == reference_tensor.ndim - 1:
        return stats_tensor.unsqueeze(0)
    raise ValueError(
        "Expected 1D or spatial channel statistics, got "
        f"shape {tuple(stats_tensor.shape)} for reference "
        f"shape {tuple(reference_tensor.shape)}."
    )


def expected_channel_count(
        level_var_indices: Iterable[int],
        surface_var_indices: Iterable[int],
        level_count: int,
) -> int:
    r'''Return the flattened channel count for a truth tensor.'''
    return (
        len(tuple(level_var_indices)) * int(level_count)
        + len(tuple(surface_var_indices))
    )


def flatten_truth_to_channels(
        truth: torch.Tensor,
        level_var_indices: Iterable[int],
        surface_var_indices: Iterable[int],
        level_count: int,
        surface_level_index: int = 0,
) -> torch.Tensor:
    r'''Extract modeled variables from ``truth`` into channel space.'''
    if truth.ndim != 5:
        raise ValueError(
            "Expected truth tensor with shape "
            f"(B, V, L, X, Y), got {tuple(truth.shape)}."
        )
    if int(truth.shape[2]) != int(level_count):
        raise ValueError(
            f"Truth tensor has level_count={truth.shape[2]}, "
            f"expected {level_count}."
        )

    level_var_indices = tuple(int(idx) for idx in level_var_indices)
    surface_var_indices = tuple(int(idx) for idx in surface_var_indices)

    pieces = []
    if level_var_indices:
        level_tensor = truth[:, level_var_indices, :, ...]
        level_tensor = level_tensor.reshape(
            truth.size(0),
            len(level_var_indices) * int(level_count),
            *truth.shape[-2:],
        )
        pieces.append(level_tensor)
    if surface_var_indices:
        surface_tensor = truth[
            :,
            surface_var_indices,
            int(surface_level_index),
            ...,
        ]
        pieces.append(surface_tensor)
    if not pieces:
        raise ValueError(
            "At least one level or surface variable index "
            "must be configured."
        )
    if len(pieces) == 1:
        return pieces[0]
    return torch.cat(pieces, dim=1)


def channels_to_truth(
        channels: torch.Tensor,
        level_var_indices: Iterable[int],
        surface_var_indices: Iterable[int],
        level_count: int,
        surface_level_index: int = 0,
        template_truth: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r'''Map flattened channels back to ``(B, V, L, X, Y)`` truth space.'''
    if channels.ndim != 4:
        raise ValueError(
            "Expected channels tensor with shape "
            f"(B, C, X, Y), got {tuple(channels.shape)}."
        )

    level_var_indices = tuple(int(idx) for idx in level_var_indices)
    surface_var_indices = tuple(int(idx) for idx in surface_var_indices)
    level_count = int(level_count)
    surface_level_index = int(surface_level_index)
    expected_channels = expected_channel_count(
        level_var_indices=level_var_indices,
        surface_var_indices=surface_var_indices,
        level_count=level_count,
    )
    if channels.size(1) != expected_channels:
        raise ValueError(
            f"Channel tensor has {channels.size(1)} channels, "
            f"expected {expected_channels}."
        )

    max_index = -1
    if level_var_indices:
        max_index = max(max_index, max(level_var_indices))
    if surface_var_indices:
        max_index = max(max_index, max(surface_var_indices))
    if max_index < 0:
        raise ValueError(
            "At least one level or surface variable index "
            "must be configured."
        )

    if template_truth is not None:
        if template_truth.ndim != 5:
            raise ValueError(
                "Expected template_truth with shape "
                f"(B, V, L, X, Y), got {tuple(template_truth.shape)}."
            )
        out_truth = template_truth.clone()
    else:
        out_truth = torch.zeros(
            channels.size(0),
            max_index + 1,
            level_count,
            *channels.shape[-2:],
            device=channels.device,
            dtype=channels.dtype,
        )

    offset = 0
    if level_var_indices:
        n_level_channels = len(level_var_indices) * level_count
        level_tensor = channels[:, offset:offset + n_level_channels].to(
            dtype=out_truth.dtype,
        )
        level_tensor = level_tensor.reshape(
            channels.size(0),
            len(level_var_indices),
            level_count,
            *channels.shape[-2:],
        )
        out_truth[:, level_var_indices, :, ...] = level_tensor
        offset += n_level_channels
    if surface_var_indices:
        out_truth[
            :,
            surface_var_indices,
            surface_level_index,
            ...,
        ] = channels[:, offset:, ...].to(dtype=out_truth.dtype)
    return out_truth


def sample_uniform_time(
        reference_tensor: torch.Tensor,
) -> torch.Tensor:
    r'''Draw stratified pseudo-time samples in ``[0, 1)``.'''
    if reference_tensor.ndim < 1:
        raise ValueError(
            "reference_tensor must have at least one dimension."
        )
    batch_size = int(reference_tensor.shape[0])
    base = torch.linspace(
        0.0,
        1.0,
        steps=batch_size + 1,
        device=reference_tensor.device,
        dtype=torch.float32,
    )[:-1]
    shift = torch.rand(
        1,
        device=reference_tensor.device,
        dtype=torch.float32,
    )
    pseudo_time = torch.remainder(base + shift, 1.0)
    return pseudo_time.to(
        dtype=reference_tensor.dtype,
    )
