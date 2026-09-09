from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import subprocess
import sys

from omegaconf import DictConfig, OmegaConf


ROOT = Path(__file__).resolve().parents[1]
NETWORK_TARGET = (
    "MyModel.networks.same_arch_factorised_rope_transformer."
    "SameArchFactorisedRopeTransformer"
)


@lru_cache(maxsize=None)
def compose(experiment: str) -> DictConfig:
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
    assert isinstance(config, DictConfig)
    return config


def assert_factorised_geometry(config: DictConfig) -> None:
    assert config.network._target_ == NETWORK_TARGET
    assert config.network.token_grid_shape == [32, 16]
    assert config.network.n_zonal_pairs == 32
    assert config.network.n_meridional_pairs == 32
    assert config.network.longitude_max_wavenumber == 16
    assert config.network.meridional_max_wavenumber == 16
    assert config.network.latitude_gain_normalize is True
    assert config.network.gain_epsilon == 1.0e-6


def test_deterministic_factorised_training_config() -> None:
    config = compose("same_arch_det_factorised_rope_train")
    assert_factorised_geometry(config)
    assert "n_input" not in config.network
    assert "n_output" not in config.network
    assert config.network.use_time is False
    assert config.train_module._target_ == (
        "MyModel.modules.SameArchTrainModule"
    )
    assert config.pre_pipeline._target_ == "MyModel.pipelines.PrePipeline"
    assert config.post_pipeline._target_ == "MyModel.pipelines.PostPipeline"


def test_flow_factorised_training_config() -> None:
    config = compose("same_arch_flow_factorised_rope_train")
    assert_factorised_geometry(config)
    assert config.network.n_input == 164
    assert config.network.n_output == 82
    assert config.network.use_time is True
    assert config.train_module._target_ == (
        "MyModel.modules.SameArchFlowTrainModule"
    )
    assert config.pre_pipeline._target_ == "MyModel.pipelines.PrePipeline"
    assert config.post_pipeline._target_ == "MyModel.pipelines.PostPipeline"


def test_existing_positional_experiments_keep_their_targets() -> None:
    baseline = compose("same_arch_det_train")
    longitude_latitude = compose("same_arch_det_lon_rope_lat_pe_train")
    assert baseline.network._target_ == "MyModel.networks.SameArchTransformer"
    assert longitude_latitude.network._target_ == (
        "MyModel.networks.SameArchLonRopeLatPETransformer"
    )
