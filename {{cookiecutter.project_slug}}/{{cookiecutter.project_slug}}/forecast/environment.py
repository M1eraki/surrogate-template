#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: {{cookiecutter.author_name}}, {{cookiecutter.author_email}}
#
#    Copyright (C) {{cookiecutter.project_year}}  {{cookiecutter.author_name}}

r'''Environment setup for the forecast pipeline.'''

# System modules
import logging

# External modules
import distributed
import lightning.fabric
import numpy as np
import torch
from omegaconf import DictConfig


main_logger = logging.getLogger(__name__)


__all__ = ["setup_environment", "initialize_client"]


def setup_environment(
        cfg: DictConfig,
) -> lightning.fabric.Fabric:
    r'''
    Set up the runtime environment for forecasting.

    Configures logging, random seeds, and constructs a
    ``lightning.fabric.Fabric`` instance for device placement and
    mixed-precision inference.

    Parameters
    ----------
    cfg : DictConfig
        Configuration object containing:

        - logging_level : str
            Logging level (e.g. ``"INFO"``, ``"WARNING"``).
        - seed : int, optional
            Random seed for reproducibility.
        - trainer.accelerator : str
            Fabric accelerator, e.g. ``"cpu"``, ``"gpu"``.
        - trainer.devices : int or list of int
            Number of devices or list of device indices.
        - trainer.precision : str
            Precision mode, e.g. ``"32-true"``,
            ``"bf16-mixed"``.

    Returns
    -------
    lightning.fabric.Fabric
        Configured Fabric instance for device placement and
        mixed-precision autocast during inference.
    '''
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, cfg.logging_level),
        format=(
            '%(asctime)s - %(name)s'
            ' - %(levelname)s - %(message)s'
        ),
    )

    if cfg.get("seed"):
        # Set random seed for reproducibility
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

    # Set torch matmul precision and cuDNN benchmark
    torch.set_float32_matmul_precision("medium")
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True

    fabric = lightning.fabric.Fabric(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
    )
    main_logger.info(
        "Environment configured for forecasting"
    )
    return fabric


def initialize_client(
        cfg: DictConfig,
) -> distributed.Client:
    r'''
    Initialize the Dask distributed client.

    Parameters
    ----------
    cfg : DictConfig
        Configuration object containing:

        - dask.scheduler : str or None
            Dask scheduler address. If None, a local
            cluster is created.
        - dask.n_workers : int
            Number of workers for the local cluster.
        - dask.dashboard_address : str or None
            Dashboard address.
        - dask.processes : bool
            Whether to use processes or threads.

    Returns
    -------
    distributed.Client
        The initialized Dask distributed client.
    '''
    if cfg.dask.scheduler is not None:
        main_logger.info(
            "Connecting to Dask scheduler at "
            "%s", cfg.dask.scheduler,
        )
        client = distributed.Client(cfg.dask.scheduler)
    else:
        main_logger.info(
            "Creating local Dask cluster with "
            "%d workers", cfg.dask.n_workers,
        )
        cluster = distributed.LocalCluster(
            n_workers=cfg.dask.n_workers,
            threads_per_worker=1,
            dashboard_address=cfg.dask.dashboard_address,
            processes=cfg.dask.processes,
        )
        client = distributed.Client(cluster)
    main_logger.info("Dask client initialized successfully")
    return client
