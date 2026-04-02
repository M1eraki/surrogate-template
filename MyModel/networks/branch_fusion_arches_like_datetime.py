#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Wrapper for the Arches-like branch fusion datetime network.'''

# System modules
from functools import lru_cache
import importlib.util
import logging
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

# External modules
import torch


main_logger = logging.getLogger(__name__)


__all__ = [
    "BranchFusionArchesLikeDateTimeNetwork",
]


@lru_cache(maxsize=1)
def _load_branch_fusion_factory() -> Callable[..., torch.nn.Module]:
    r'''Load the external branch-fusion factory once per process.'''
    repo_root = Path(__file__).resolve().parents[3]
    module_path = (
        repo_root
        / "Transformer"
        / "training_more_level"
        / "transformer_branch_level_surface_global_fusion_"
        "arches_like_constant_masks_datetime_cond.py"
    )
    if not module_path.exists():
        raise FileNotFoundError(
            "Could not find branch fusion transformer source at "
            f"{module_path}."
        )
    spec = importlib.util.spec_from_file_location(
        "branch_fusion_arches_like_datetime",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not load module spec for {module_path}."
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factory_name = (
        "get_net_branch_level_surface_global_fusion_"
        "arches_like_constant_masks_datetime_cond"
    )
    if not hasattr(module, factory_name):
        raise AttributeError(
            f"{module_path} does not expose {factory_name}."
        )
    return getattr(module, factory_name)


class BranchFusionArchesLikeDateTimeNetwork(torch.nn.Module):
    r'''Instantiate the external Arches-like branch-fusion model.'''

    def __init__(
            self,
            branch_features: int = 192,
            branch_blocks: Union[str, int, Sequence[int]] = 4,
            fusion_blocks: Union[str, int, Sequence[int]] = (
                2, 6, 6, 2,
            ),
            branch_heads: int = 8,
            fusion_heads: int = 8,
            fusion_features: int = 192,
            n_embedding: int = 256,
            mult: int = 2,
            rope_max_l: int = 7,
            rope_alpha: float = 0.025,
            use_time: bool = False,
            use_calendar_time: bool = True,
            wave_length: float = 0.1,
            dropout: float = 0.0,
            constant_masks_path: Optional[str] = None,
            constant_masks_tensor: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        factory = _load_branch_fusion_factory()
        kwargs: dict[str, Any] = {
            "branch_features": branch_features,
            "branch_blocks": branch_blocks,
            "fusion_blocks": fusion_blocks,
            "branch_heads": branch_heads,
            "fusion_heads": fusion_heads,
            "fusion_features": fusion_features,
            "n_embedding": n_embedding,
            "mult": mult,
            "rope_max_l": rope_max_l,
            "rope_alpha": rope_alpha,
            "use_time": use_time,
            "use_calendar_time": use_calendar_time,
            "wave_length": wave_length,
            "dropout": dropout,
            "device": torch.device("cpu"),
            "dtype": torch.float32,
        }
        if constant_masks_path is not None:
            kwargs["constant_masks_path"] = constant_masks_path
        if constant_masks_tensor is not None:
            kwargs["constant_masks_tensor"] = (
                constant_masks_tensor
            )
        self.model = factory(**kwargs)

    def forward(
            self,
            x_lev: torch.Tensor,
            x_sfc: torch.Tensor,
            pseudo_time: Optional[torch.Tensor] = None,
            calendar_month: Optional[torch.Tensor] = None,
            calendar_hour: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Forward to the wrapped external network.'''
        return self.model(
            x_lev,
            x_sfc,
            pseudo_time=pseudo_time,
            calendar_month=calendar_month,
            calendar_hour=calendar_hour,
        )
