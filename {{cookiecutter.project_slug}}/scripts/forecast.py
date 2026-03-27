#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: {{cookiecutter.author_name}}, {{cookiecutter.author_email}}
#
#    Copyright (C) {{cookiecutter.project_year}}  {{cookiecutter.author_name}}

r'''Hydra entry point for the forecast pipeline.'''

# System modules
import logging

# External modules
import hydra
import lightning.fabric
from omegaconf import DictConfig

# Internal modules
from {{cookiecutter.project_slug}}.forecast.checkpoint import (
    load_forecast_model,
)
from {{cookiecutter.project_slug}}.forecast.config import (
    generate_forecast_configs,
)
from {{cookiecutter.project_slug}}.forecast.environment import (
    setup_environment,
    initialize_client,
)
from {{cookiecutter.project_slug}}.forecast.runner import (
    run_forecast,
    initialize_io,
)
from {{cookiecutter.project_slug}}.forecast.restart import (
    validate_restart_config,
    check_written_regions,
    filter_forecast_configs,
)


main_logger = logging.getLogger(__name__)


def run_forecast_pipeline(
        fabric: lightning.fabric.Fabric,
        cfg: DictConfig,
) -> None:
    r'''
    Run the complete forecast pipeline.

    Orchestrates the forecasting workflow by calling
    setup, model loading, IO initialisation, config
    generation, and the forecast loop.

    Parameters
    ----------
    fabric : lightning.fabric.Fabric
        Configured Fabric instance for device placement
        and mixed-precision inference.
    cfg : DictConfig
        Full Hydra configuration for the forecast
        pipeline.
    '''
    setup_environment(cfg)
    model = load_forecast_model(cfg, fabric)
    if cfg.get("io") is not None:
        validate_restart_config(cfg)
    input_reader, output_writer = initialize_io(cfg)
    forecast_configs = generate_forecast_configs(cfg)
    if (
        cfg.get("io") is not None
        and cfg.io.restart
    ):
        written_regions = check_written_regions(
            cfg.io.store_path,
            cfg.io.state_variables,
        )
        forecast_configs = filter_forecast_configs(
            list(forecast_configs),
            output_writer,
            written_regions,
        )
    with initialize_client(cfg) as client:
        run_forecast(
            client=client,
            model=model,
            input_reader=input_reader,
            output_writer=output_writer,
            forecast_configs=forecast_configs,
            n_prefetch_init=cfg.dask.n_prefetch_init,
            n_prefetch_forcing=(
                cfg.dask.n_prefetch_forcing
            ),
        )


def _launch_forecast(cfg: DictConfig) -> None:
    r'''
    Create Fabric and launch the forecast pipeline.

    Instantiates a ``lightning.fabric.Fabric`` from the
    trainer section of the config and launches
    ``run_forecast_pipeline`` via ``fabric.launch()``,
    which passes the Fabric instance as the first
    argument to the pipeline function.

    Parameters
    ----------
    cfg : DictConfig
        Full Hydra configuration.  Must contain
        ``trainer.accelerator``, ``trainer.devices``,
        and ``trainer.precision``.
    '''
    fabric = lightning.fabric.Fabric(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
        strategy="dp"
    )
    fabric.launch(run_forecast_pipeline, cfg)


@hydra.main(
    version_base=None,
    config_path='../configs/',
    config_name='forecast',
)
def main_forecast(cfg: DictConfig) -> None:
    r'''
    Hydra entry point for the forecast pipeline.

    Parameters
    ----------
    cfg : DictConfig
        Configuration composed by Hydra.
    '''
    _launch_forecast(cfg)


if __name__ == "__main__":  # pragma: no cover
    main_forecast()
