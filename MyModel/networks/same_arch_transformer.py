#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Thin wrapper around the existing same-arch transformer network.'''

# System modules
from functools import lru_cache
import importlib.util
import logging
from pathlib import Path
from typing import Callable, Sequence

# External modules
import torch

# Internal modules


main_logger = logging.getLogger(__name__)


__all__ = ["SameArchTransformer"]


@lru_cache(maxsize=1)
def _load_same_arch_factory() -> Callable[..., torch.nn.Module]:
    r'''Load the external ``get_net`` factory once per process.'''
    repo_root = Path(__file__).resolve().parents[3]
    module_path = (
        repo_root
        / "Transformer"
        / "training_more_level"
        / "transformer.py"
    )
    if not module_path.exists():
        raise FileNotFoundError(
            "Could not find same-arch transformer source at "
            f"{module_path}."
        )

    spec = importlib.util.spec_from_file_location(
        "same_arch_external_transformer",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not load module spec for {module_path}."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "get_net"):
        raise AttributeError(
            f"{module_path} does not expose get_net."
        )
    return module.get_net


class SameArchTransformer(torch.nn.Module):
    r'''Instantiate the existing same-arch transformer in-template.'''

    def __init__(
            self,
            n_input: int | None = None,
            n_output: int | None = None,
            level_variable_indices: Sequence[int] = (
                0, 1, 2, 3, 4, 5,
            ),
            surface_variable_indices: Sequence[int] = (
                6, 7, 8, 9,
            ),
            level_count: int = 13,
            n_blocks: int = 16,
            n_features: int = 1024,
            n_heads: int = 8,
            mult: int = 2,
            rope_max_l: int = 7,
            rope_alpha: float = 0.025,
            use_time: bool = False,
            n_embedding: int = 256,
            wave_length: float = 0.1,
    ) -> None:
        super().__init__()
        if n_input is None:
            n_input = (
                len(tuple(level_variable_indices))
                * int(level_count)
                + len(tuple(surface_variable_indices))
            )
        if n_output is None:
            n_output = n_input

        factory = _load_same_arch_factory()
        self.model = factory(
            n_input=n_input,
            n_output=n_output,
            n_blocks=n_blocks,
            n_features=n_features,
            n_heads=n_heads,
            mult=mult,
            rope_max_l=rope_max_l,
            rope_alpha=rope_alpha,
            use_time=use_time,
            n_embedding=n_embedding,
            wave_length=wave_length,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''Forward to the wrapped external transformer.'''
        return self.model(in_tensor)
