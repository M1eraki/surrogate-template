"""Project forecast entry point layered on flow-forecast."""

import logging
import os
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from flow_forecast.__main__ import _launch_forecast
from MyModel.forecast_config import resolve_forecast_config


main_logger = logging.getLogger(__name__)
CWD_CONFIG_DIR = os.path.join(os.getcwd(), "configs")


def _write_resolved_config(cfg: DictConfig) -> None:
    r'''Persist the post-resolution config when running under Hydra.'''
    if not HydraConfig.initialized():
        return
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    hydra_dir = output_dir / "hydra"
    hydra_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = hydra_dir / "resolved_config.yaml"
    resolved_path.write_text(
        OmegaConf.to_yaml(cfg, resolve=True),
        encoding="utf-8",
    )
    main_logger.info("Resolved forecast config written to %s", resolved_path)


def launch(cfg: DictConfig) -> None:
    r'''Resolve project conventions before delegating execution to Flow.'''
    resolved = resolve_forecast_config(cfg)
    _write_resolved_config(resolved)
    _launch_forecast(resolved)


@hydra.main(
    version_base=None,
    config_path=CWD_CONFIG_DIR,
    config_name="forecast",
)
def main(cfg: DictConfig) -> None:
    launch(cfg)


if __name__ == "__main__":  # pragma: no cover
    main()
