from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys

from omegaconf import DictConfig, OmegaConf
import pytest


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
            "flow_train",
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
    assert config.pre_pipeline._target_ == "flow_core.pre_processing.PrePipeline"
    assert config.post_pipeline._target_ == "flow_core.post_processing.PostPipeline"


def test_flow_factorised_training_config() -> None:
    config = compose("same_arch_flow_factorised_rope_train")
    assert_factorised_geometry(config)
    assert config.network.n_input == 164
    assert config.network.n_output == 82
    assert config.network.use_time is True
    assert config.train_module._target_ == (
        "MyModel.modules.SameArchFlowTrainModule"
    )
    assert config.pre_pipeline._target_ == "flow_core.pre_processing.PrePipeline"
    assert config.post_pipeline._target_ == "flow_core.post_processing.PostPipeline"


def test_existing_positional_experiments_keep_their_targets() -> None:
    baseline = compose("same_arch_det_train")
    longitude_latitude = compose("same_arch_det_lon_rope_lat_pe_train")
    assert baseline.network._target_ == "MyModel.networks.SameArchTransformer"
    assert longitude_latitude.network._target_ == (
        "MyModel.networks.SameArchLonRopeLatPETransformer"
    )


@pytest.mark.parametrize(
    "script_name, experiment",
    [
        (
            "submit_det_factorised_rope_train.sh",
            "same_arch_det_factorised_rope_train",
        ),
        (
            "submit_flow_factorised_rope_train.sh",
            "same_arch_flow_factorised_rope_train",
        ),
    ],
)
def test_factorised_launcher_routes_and_accepts_overrides(
    tmp_path: Path,
    script_name: str,
    experiment: str,
) -> None:
    script = ROOT / "scripts" / script_name
    subprocess.run(["/usr/bin/bash", "-n", str(script)], check=True)

    record_path = tmp_path / "bash-invocation.json"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_bash = fake_bin / "bash"
    fake_bash.write_text(
        "#!/usr/bin/python3\n"
        "import json, os, pathlib, sys\n"
        "payload = {'argv': sys.argv[1:], "
        "'session_name': os.environ.get('SESSION_NAME')}\n"
        "pathlib.Path(os.environ['FAKE_BASH_RECORD']).write_text("
        "json.dumps(payload))\n"
    )
    fake_bash.chmod(0o755)
    environment = os.environ.copy()
    environment.update({
        "PATH": f"{fake_bin}:{environment['PATH']}",
        "FAKE_BASH_RECORD": str(record_path),
        "SESSION_NAME": "factorised-test-session",
        "EXP_NAME": "factorised-test-exp",
        "TRAINER_DEVICES": "3",
    })

    subprocess.run(
        [
            "/usr/bin/bash",
            str(script),
            "trainer.precision=32-true",
        ],
        cwd=ROOT,
        env=environment,
        check=True,
    )
    invocation = json.loads(record_path.read_text())

    assert invocation["argv"][0] == "scripts/run_train_tmux.sh"
    assert f"experiments={experiment}" in invocation["argv"]
    assert "exp_name=factorised-test-exp" in invocation["argv"]
    assert "trainer.devices=3" in invocation["argv"]
    assert invocation["argv"][-1] == "trainer.precision=32-true"
    assert invocation["session_name"] == "factorised-test-session"
