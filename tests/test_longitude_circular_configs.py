#!/bin/env python
# -*- coding: utf-8 -*-

r'''Tests for longitude-circular training configurations and launchers.'''

from functools import lru_cache
from pathlib import Path
import subprocess
import sys

from omegaconf import DictConfig, OmegaConf
import pytest


ROOT = Path(__file__).resolve().parents[1]
NETWORK_TARGET = (
    "MyModel.networks.same_arch_transformer_lon_circular."
    "SameArchTransformerLonCircular"
)


@lru_cache(maxsize=None)
def _compose_experiment(experiment: str) -> DictConfig:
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


def test_deterministic_experiment_selects_circular_network() -> None:
    config = _compose_experiment("same_arch_det_lon_circular_train")

    assert config.network._target_ == NETWORK_TARGET
    assert config.network.use_time is False
    assert config.train_module._target_ == (
        "MyModel.modules.SameArchTrainModule"
    )


def test_flow_experiment_selects_circular_network() -> None:
    config = _compose_experiment("same_arch_flow_lon_circular_train")

    assert config.network._target_ == NETWORK_TARGET
    assert config.network.n_input == 164
    assert config.network.n_output == 82
    assert config.network.use_time is True
    assert config.train_module._target_ == (
        "MyModel.modules.SameArchFlowTrainModule"
    )


def test_existing_baseline_experiments_are_unchanged() -> None:
    deterministic = _compose_experiment("same_arch_det_train")
    flow = _compose_experiment("same_arch_flow_train")

    assert deterministic.network._target_ == (
        "MyModel.networks.SameArchTransformer"
    )
    assert flow.network._target_ == "MyModel.networks.SameArchTransformer"


@pytest.mark.parametrize(
    ("script_name", "experiment"),
    [
        (
            "submit_det_lon_circular_train.sh",
            "same_arch_det_lon_circular_train",
        ),
        (
            "submit_flow_lon_circular_train.sh",
            "same_arch_flow_lon_circular_train",
        ),
    ],
)
def test_submit_script_selects_variant_and_explicit_seed(
        script_name: str,
        experiment: str,
) -> None:
    script_path = ROOT / "scripts" / script_name
    text = script_path.read_text()

    assert f"experiments={experiment}" in text
    assert 'SEED="${SEED:-42}"' in text
    assert 'seed="${SEED}"' in text
    assert 'CMD+=("$@")' in text
    subprocess.run(["bash", "-n", str(script_path)], check=True)
