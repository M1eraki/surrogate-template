# -*- coding: utf-8 -*-
r'''Tests for forecast/environment.py -- setup_environment
and initialize_client.'''

# System modules
from typing import Any, Optional
from unittest.mock import patch

# External modules
import lightning.fabric
import pytest
from omegaconf import OmegaConf

# Internal modules
from {{cookiecutter.project_slug}}.forecast.environment import (  # TDD: implementation pending
    setup_environment,
    initialize_client,
)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _env_cfg(
        accelerator: str = "cpu",
        devices: int = 1,
        precision: str = "32-true",
        seed: Optional[int] = None,
) -> OmegaConf:
    r'''Build a minimal setup_environment config.

    Parameters
    ----------
    accelerator : str, optional
        Fabric accelerator, e.g. "cpu" or "gpu".
        Default is "cpu".
    devices : int, optional
        Number of devices. Default is 1.
    precision : str, optional
        Precision mode. Default is "32-true".
    seed : int or None, optional
        Random seed. If None, seed is omitted.
        Default is None.

    Returns
    -------
    OmegaConf
        Minimal configuration for setup_environment.
    '''
    d: dict[str, Any] = {
        "logging_level": "WARNING",
        "trainer": {
            "accelerator": accelerator,
            "devices": devices,
            "precision": precision,
        },
    }
    if seed is not None:
        d["seed"] = seed
    return OmegaConf.create(d)


def _make_client_cfg(
        scheduler: Optional[str] = None,
) -> OmegaConf:
    r'''Build minimal client configuration.

    Parameters
    ----------
    scheduler : str or None, optional
        Dask scheduler address. Default is None.

    Returns
    -------
    OmegaConf
        Minimal configuration for initialize_client.
    '''
    return OmegaConf.create({
        "dask": {
            "scheduler": scheduler,
            "n_workers": 2,
            "dashboard_address": None,
            "processes": False,
        },
    })


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestEnvironmentFunctional:
    r'''End-to-end tests for environment setup functions.'''

    def test_setup_environment_returns_fabric(
            self,
    ) -> None:
        r'''setup_environment returns a Fabric instance.'''
        # Arrange
        cfg = _env_cfg(
            accelerator="cpu",
            devices=1,
            precision="32-true",
        )

        # Act
        result = setup_environment(cfg)

        # Assert
        assert isinstance(result, lightning.fabric.Fabric)

    def test_seed_sets(self) -> None:
        r'''seed=42 calls torch.manual_seed with 42.'''
        # Arrange
        cfg = _env_cfg(seed=42)

        # Act & Assert
        with patch("torch.manual_seed") as mock_seed:
            setup_environment(cfg)
            mock_seed.assert_called_once_with(42)

    def test_no_seed(self) -> None:
        r'''Omitting seed skips torch.manual_seed.'''
        # Arrange
        cfg = _env_cfg()

        # Act & Assert
        with patch("torch.manual_seed") as mock_seed:
            setup_environment(cfg)
            mock_seed.assert_not_called()


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestEnvironmentUnittest:
    r'''Isolated unit tests for environment helpers.'''

    def test_multi_cuda_does_not_init_process_group(
            self,
    ) -> None:
        r'''Multi-GPU cfg does not call init_process_group.'''
        # Arrange
        cfg = _env_cfg(accelerator="gpu", devices=2)

        # Act & Assert
        with patch.object(
            lightning.fabric.Fabric,
            "__init__",
            return_value=None,
        ):
            with patch(
                "torch.cuda.is_available",
                return_value=True,
            ):
                with patch(
                    "torch.distributed"
                    ".init_process_group",
                ) as mock_init:
                    setup_environment(cfg)

        mock_init.assert_not_called()

    def test_multi_cuda(self) -> None:
        r'''Multi-GPU config returns a Fabric instance.'''
        # Arrange
        cfg = _env_cfg(accelerator="gpu", devices=2)

        # Act
        with patch.object(
            lightning.fabric.Fabric,
            "__init__",
            return_value=None,
        ):
            with patch(
                "torch.cuda.is_available",
                return_value=True,
            ):
                result = setup_environment(cfg)

        # Assert
        assert isinstance(result, lightning.fabric.Fabric)

    def test_scheduler_path(self) -> None:
        r'''Scheduler path uses distributed.Client.'''
        # Arrange
        scheduler = "tcp://127.0.0.1:8786"
        cfg = _make_client_cfg(scheduler=scheduler)

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.environment"
            ".distributed.LocalCluster",
        ) as mock_cluster:
            with patch(
                "{{cookiecutter.project_slug}}"
                ".forecast.environment"
                ".distributed.Client",
            ) as mock_client:
                initialize_client(cfg)

        # Assert
        mock_cluster.assert_not_called()
        mock_client.assert_called_once_with(scheduler)

    def test_local_cluster(self) -> None:
        r'''No scheduler creates LocalCluster then Client.'''
        # Arrange
        cfg = _make_client_cfg(scheduler=None)
        fake_cluster = object()

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.environment"
            ".distributed.LocalCluster",
            return_value=fake_cluster,
        ) as mock_cluster:
            with patch(
                "{{cookiecutter.project_slug}}"
                ".forecast.environment"
                ".distributed.Client",
            ) as mock_client:
                initialize_client(cfg)

        # Assert
        mock_cluster.assert_called_once_with(
            n_workers=2,
            threads_per_worker=1,
            dashboard_address=None,
            processes=False,
        )
        mock_client.assert_called_once_with(
            fake_cluster,
        )


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestEnvironmentEdgeCases:
    r'''Boundary condition tests for environment functions.'''

    def test_list_of_devices(self) -> None:
        r'''Multi-device config returns a Fabric instance.'''
        # Arrange
        cfg = _env_cfg(accelerator="cpu", devices=2)

        # Act
        result = setup_environment(cfg)

        # Assert
        assert isinstance(result, lightning.fabric.Fabric)
