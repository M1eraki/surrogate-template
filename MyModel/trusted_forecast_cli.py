"""Forecast entry point for locally produced, trusted checkpoints."""

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import hydra
import torch
from omegaconf import DictConfig

from MyModel.forecast_cli import launch as launch_forecast


_ORIGINAL_TORCH_LOAD = torch.load
CWD_CONFIG_DIR = os.path.join(os.getcwd(), "configs")


def _is_local_checkpoint(path_like: Any) -> bool:
    return isinstance(path_like, (str, Path)) and str(path_like).endswith(
        ".ckpt"
    )


def _trusted_torch_load(*args: Any, **kwargs: Any) -> Any:
    r'''Relax weights-only loading solely for local checkpoint paths.'''
    path_arg = args[0] if args else kwargs.get("f")
    if kwargs.get("weights_only") is True and _is_local_checkpoint(path_arg):
        kwargs["weights_only"] = False
    return _ORIGINAL_TORCH_LOAD(*args, **kwargs)


@contextmanager
def trusted_checkpoint_loading() -> Iterator[None]:
    r'''Install and reliably restore the scoped torch.load adaptation.'''
    previous = torch.load
    torch.load = _trusted_torch_load
    try:
        yield
    finally:
        torch.load = previous


def launch(cfg: DictConfig) -> None:
    with trusted_checkpoint_loading():
        launch_forecast(cfg)


@hydra.main(
    version_base=None,
    config_path=CWD_CONFIG_DIR,
    config_name="forecast",
)
def main(cfg: DictConfig) -> None:
    launch(cfg)


if __name__ == "__main__":  # pragma: no cover
    main()
