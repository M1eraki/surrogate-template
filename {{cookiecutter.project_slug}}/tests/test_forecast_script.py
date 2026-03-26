# -*- coding: utf-8 -*-
r'''Tests for scripts/forecast.py -- run_forecast_pipeline
orchestration and YAML config defaults.'''

# System modules
import contextlib
import os
import sys
from typing import Any
from unittest.mock import MagicMock, patch

# Path setup for scripts/ directory
sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "scripts"),
)

# External modules
import pytest
from omegaconf import OmegaConf

# Internal modules
from tests.conftest import make_fabric

# Import functions under test
from forecast import run_forecast_pipeline


_make_test_fabric = make_fabric


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestForecastScriptFunctional:
    r'''End-to-end tests for forecast script functions.'''

    def test_run_forecast_pipeline_orchestrates(
            self,
    ) -> None:
        r'''run_forecast_pipeline calls submodules in order.'''
        assert run_forecast_pipeline is not None, (
            "run_forecast_pipeline not yet importable"
        )

        # Arrange
        cfg = OmegaConf.create({
            "logging_level": "WARNING",
            "trainer": {
                "accelerator": "cpu",
                "devices": 1,
                "precision": "32-true",
            },
            "dask": {
                "scheduler": None,
                "n_workers": 1,
                "dashboard_address": None,
                "processes": False,
                "n_prefetch_init": 1,
                "n_prefetch_forcing": 3,
            },
        })

        fabric = _make_test_fabric()
        mock_model = MagicMock()
        mock_reader = MagicMock()
        mock_writer = MagicMock()
        mock_configs = [MagicMock(), MagicMock()]
        mock_client = MagicMock()

        call_order: list[str] = []

        def _setup(c: Any) -> Any:
            call_order.append("setup_environment")
            return fabric

        def _load(c: Any, f: Any) -> Any:
            call_order.append(
                "load_forecast_model"
            )
            return mock_model

        def _init_io(c: Any) -> tuple:
            call_order.append("initialize_io")
            return mock_reader, mock_writer

        def _gen_configs(c: Any) -> list:
            call_order.append(
                "generate_forecast_configs"
            )
            return mock_configs

        def _run(
                **kwargs: Any,
        ) -> None:
            call_order.append("run_forecast")

        # Act
        with patch(
            "forecast.setup_environment",
            side_effect=_setup,
        ) as p_setup:
            with patch(
                "forecast.load_forecast_model",
                side_effect=_load,
            ) as p_load:
                with patch(
                    "forecast.initialize_io",
                    side_effect=_init_io,
                ) as p_io:
                    with patch(
                        "forecast"
                        ".generate_forecast_configs",
                        side_effect=_gen_configs,
                    ) as p_gen:
                        with patch(
                            "forecast"
                            ".initialize_client",
                            return_value=(
                                contextlib
                                .nullcontext(
                                    mock_client,
                                )
                            ),
                        ) as p_client:
                            with patch(
                                "forecast"
                                ".run_forecast",
                                side_effect=(
                                    _run
                                ),
                            ) as p_run:
                                run_forecast_pipeline(
                                    cfg,
                                )

        # Assert -- each function called once
        p_setup.assert_called_once_with(cfg)
        p_load.assert_called_once_with(
            cfg, fabric,
        )
        p_io.assert_called_once_with(cfg)
        p_gen.assert_called_once_with(cfg)
        p_client.assert_called_once_with(cfg)

        # Assert -- run_forecast called with all
        # expected keyword arguments
        p_run.assert_called_once()
        run_kwargs = p_run.call_args.kwargs
        assert run_kwargs["client"] is mock_client
        assert run_kwargs["model"] is mock_model
        assert (
            run_kwargs["input_reader"]
            is mock_reader
        )
        assert (
            run_kwargs["output_writer"]
            is mock_writer
        )
        assert (
            run_kwargs["forecast_configs"]
            == mock_configs
        )
        assert (
            run_kwargs["n_prefetch_init"]
            == cfg.dask.n_prefetch_init
        )
        assert (
            run_kwargs["n_prefetch_forcing"]
            == cfg.dask.n_prefetch_forcing
        )

        # Assert -- correct call order
        assert call_order == [
            "setup_environment",
            "load_forecast_model",
            "initialize_io",
            "generate_forecast_configs",
            "run_forecast",
        ]


# -----------------------------------------------------------
# YAML defaults tests
# -----------------------------------------------------------

class TestForecastYamlDefaults:
    r'''Tests for default values in configs/forecast.yaml.'''

    def _yaml_path(self) -> str:
        r'''Return absolute path to configs/forecast.yaml.

        Returns
        -------
        str
            Absolute path to the forecast YAML config file.
        '''
        return os.path.join(
            os.path.dirname(__file__),
            "..",
            "configs",
            "forecast.yaml",
        )

    def test_forecast_yaml_has_trainer_section(
            self,
    ) -> None:
        r'''forecast.yaml has trainer with cpu/1/32-true defaults.'''
        # Act
        cfg = OmegaConf.load(self._yaml_path())

        # Assert
        assert cfg.trainer.accelerator == "cpu"
        assert cfg.trainer.devices == 1
        assert cfg.trainer.precision == "32-true"

    def test_forecast_yaml_no_devices_key(
            self,
    ) -> None:
        r'''forecast.yaml has no top-level devices or amp_dtype.'''
        # Act
        cfg = OmegaConf.load(self._yaml_path())

        # Assert
        assert "devices" not in cfg
        assert "amp_dtype" not in cfg

    def test_forecast_yaml_has_n_prefetch_init_default(
            self,
    ) -> None:
        r'''dask.n_prefetch_init defaults to 1.'''
        # Act
        cfg = OmegaConf.load(self._yaml_path())

        # Assert
        assert cfg.dask.n_prefetch_init == 1

    def test_forecast_yaml_has_n_prefetch_forcing_default(
            self,
    ) -> None:
        r'''dask.n_prefetch_forcing defaults to 3.'''
        # Act
        cfg = OmegaConf.load(self._yaml_path())

        # Assert
        assert cfg.dask.n_prefetch_forcing == 3

    def test_trainer_config_overridable_with_gpu_values(
            self,
    ) -> None:
        r'''trainer section accepts a multi-CUDA GPU override.'''
        # Arrange
        gpu_override = OmegaConf.create({
            "trainer": {
                "accelerator": "gpu",
                "devices": [0, 1],
                "precision": "bf16-mixed",
            },
        })

        # Act — merge base config with the GPU override dict,
        # simulating what computer/modern_multicuda.yaml would do
        base_cfg = OmegaConf.load(self._yaml_path())
        cfg = OmegaConf.merge(base_cfg, gpu_override)

        # Assert
        assert cfg.trainer.accelerator == "gpu"
        assert cfg.trainer.devices == [0, 1]
        assert cfg.trainer.precision == "bf16-mixed"
