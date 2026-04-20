#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Forecast entry point that treats local training checkpoints as trusted.

This wrapper leaves ``MyModel.forecast.checkpoint`` untouched and
monkey-patches ``torch.load`` so calls that explicitly request
``weights_only=True`` fall back to ``weights_only=False``.
Use this only for checkpoints you produced locally and trust.
'''

# System modules
from pathlib import Path
from typing import Any

# External modules
import hydra
import torch
from omegaconf import DictConfig

# Internal modules
from scripts.forecast import _launch_forecast


_ORIGINAL_TORCH_LOAD = torch.load


def _is_local_checkpoint(path_like: Any) -> bool:
    if not isinstance(path_like, (str, Path)):
        return False
    return str(path_like).endswith(".ckpt")


def _trusted_torch_load(*args: Any, **kwargs: Any) -> Any:
    path_arg = args[0] if args else kwargs.get("f")
    if (
        kwargs.get("weights_only", None) is True
        and _is_local_checkpoint(path_arg)
    ):
        kwargs["weights_only"] = False
    return _ORIGINAL_TORCH_LOAD(*args, **kwargs)


torch.load = _trusted_torch_load


@hydra.main(
    version_base=None,
    config_path='../configs/',
    config_name='forecast',
)
def main_forecast_trusted(
        cfg: DictConfig,
) -> None:
    r'''Hydra entry point for trusted local forecast checkpoints.'''
    _launch_forecast(cfg)


if __name__ == "__main__":
    main_forecast_trusted()
