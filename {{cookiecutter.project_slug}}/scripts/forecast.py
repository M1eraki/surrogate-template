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


main_logger = logging.getLogger(__name__)


def run_forecast_pipeline(cfg: DictConfig) -> None:
    r'''
    Run the complete forecast pipeline.

    Orchestrates the forecasting workflow by calling
    setup, model loading, IO initialisation, config
    generation, and the forecast loop.

    Parameters
    ----------
    cfg : DictConfig
        Full Hydra configuration for the forecast
        pipeline.
    '''
    fabric = setup_environment(cfg)
    model = load_forecast_model(cfg, fabric)
    input_reader, output_writer = initialize_io(cfg)
    forecast_configs = generate_forecast_configs(cfg)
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
    run_forecast_pipeline(cfg)


if __name__ == "__main__":  # pragma: no cover
    main_forecast()
