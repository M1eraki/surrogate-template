#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Tests for longitude-RoPE same-arch training configurations.'''

# System modules
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

# External modules
from omegaconf import DictConfig, OmegaConf
import pytest

# Internal modules


ROOT = Path(__file__).resolve().parents[1]
NETWORK_TARGET = (
    "MyModel.networks.SameArchLonRopeLatPETransformer"
)


@lru_cache(maxsize=None)
def _compose_experiment(experiment: str) -> DictConfig:
    r'''Compose through the same Hydra CLI path used for training.'''
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.train",
            "--cfg",
            "job",
            f"experiments={experiment}",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    config = OmegaConf.create(result.stdout)
    if not isinstance(config, DictConfig):
        raise TypeError("Hydra CLI did not return a mapping config.")
    return config


@lru_cache(maxsize=None)
def _compose_forecast_experiment(experiment: str) -> DictConfig:
    r'''Compose through the same Hydra CLI path used for forecasting.'''
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.forecast_trusted_ckpt",
            "--cfg",
            "job",
            f"experiments={experiment}",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    config = OmegaConf.create(result.stdout)
    if not isinstance(config, DictConfig):
        raise TypeError("Hydra CLI did not return a mapping config.")
    return config


def test_deterministic_experiment_uses_new_positional_network() -> None:
    r'''Deterministic training selects the new no-time architecture.'''
    config = _compose_experiment(
        "same_arch_det_lon_rope_lat_pe_train"
    )

    assert config.network._target_ == NETWORK_TARGET
    assert config.network.use_time is False
    assert config.network.token_grid_shape == [32, 16]
    assert config.network.longitude_max_wavenumber == 16
    assert config.network.latitude_embedding_std == 0.02
    assert config.train_module._target_ == (
        "MyModel.modules.SameArchTrainModule"
    )


def test_flow_experiment_uses_new_positional_network() -> None:
    r'''Flow training selects the time-conditioned channel contract.'''
    config = _compose_experiment(
        "same_arch_flow_lon_rope_lat_pe_train"
    )

    assert config.network._target_ == NETWORK_TARGET
    assert config.network.n_input == 164
    assert config.network.n_output == 82
    assert config.network.use_time is True
    assert config.network.token_grid_shape == [32, 16]
    assert config.network.longitude_max_wavenumber == 16
    assert config.network.latitude_embedding_std == 0.02
    assert config.train_module._target_ == (
        "MyModel.modules.SameArchFlowTrainModule"
    )


def test_existing_experiments_keep_original_network() -> None:
    r'''Adding variants does not redirect either existing baseline.'''
    deterministic = _compose_experiment("same_arch_det_train")
    flow = _compose_experiment("same_arch_flow_train")

    assert deterministic.network._target_ == (
        "MyModel.networks.SameArchTransformer"
    )
    assert flow.network._target_ == (
        "MyModel.networks.SameArchTransformer"
    )


def test_deterministic_forecast_experiment_defaults() -> None:
    r'''LonRoPE forecast defaults identify the trained run and FP32 mode.'''
    config = _compose_forecast_experiment(
        "same_arch_det_lon_rope_lat_pe_forecast"
    )

    assert config.exp_name == "det_forecast_lonrope_fp32"
    assert config.training_run_dir == "data/models/det_lonrope"
    assert config.load_ema is True
    assert config.inference_module._target_ == (
        "MyModel.modules.SameArchForecastModule"
    )
    assert config.ensemble_size == 1
    assert config.trainer.devices == 1
    assert config.trainer.strategy == "auto"
    assert config.trainer.precision == "32-true"


def test_circular_forecast_experiment_defaults() -> None:
    r'''Circular forecast defaults identify the trained run and FP32 mode.'''
    config = _compose_forecast_experiment(
        "same_arch_det_lon_circular_forecast"
    )

    assert config.exp_name == "det_forecast_lon_circular_001_fp32"
    assert config.training_run_dir == (
        "data/models/det_lon_circular_001"
    )
    assert config.load_ema is True
    assert config.inference_module._target_ == (
        "MyModel.modules.SameArchForecastModule"
    )
    assert config.ensemble_size == 1
    assert config.trainer.devices == 1
    assert config.trainer.strategy == "auto"
    assert config.trainer.precision == "32-true"


@pytest.mark.parametrize(
    ("script_name", "experiment"),
    [
        (
            "submit_det_lon_rope_lat_pe_train.sh",
            "same_arch_det_lon_rope_lat_pe_train",
        ),
        (
            "submit_flow_lon_rope_lat_pe_train.sh",
            "same_arch_flow_lon_rope_lat_pe_train",
        ),
    ],
)
def test_submit_script_selects_experiment_and_accepts_overrides(
        script_name: str,
        experiment: str,
) -> None:
    r'''Each launcher selects its variant and forwards CLI overrides.'''
    script_path = ROOT / "scripts" / script_name
    text = script_path.read_text()

    assert f"experiments={experiment}" in text
    assert 'CMD+=("$@")' in text
    subprocess.run(
        ["bash", "-n", str(script_path)],
        check=True,
    )
