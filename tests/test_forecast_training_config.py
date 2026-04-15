# -*- coding: utf-8 -*-
r'''Tests for forecast config resolution from training runs.'''

# System modules
from pathlib import Path

# External modules
from omegaconf import OmegaConf

# Internal modules
from MyModel.forecast.training_config import (
    resolve_forecast_config,
)


def _forecast_yaml_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "forecast.yaml"


def _write_training_config(
        run_dir: Path,
) -> Path:
    hydra_dir = run_dir / "hydra"
    hydra_dir.mkdir(parents=True)
    (run_dir / "best.ckpt").write_text("placeholder")

    training_cfg = OmegaConf.create({
        "data": {
            "_target_": "MyModel.data.TrainDataModule",
            "data_path": "/tmp/data",
            "test_path": "/tmp/test.zarr",
            "stats_path": "/tmp/stats.pt",
            "state_variables": ["truth"],
            "forcing_variables": None,
            "auxiliary_path": None,
            "auxiliary_variables": None,
        },
        "network": {
            "_target_": "MyModel.networks.SameArchTransformer",
            "n_input": 164,
            "n_output": 82,
        },
        "pre_pipeline": {
            "_target_": "MyModel.pipelines.PrePipeline",
        },
        "post_pipeline": {
            "_target_": "MyModel.pipelines.PostPipeline",
        },
        "train_module": {
            "_target_": "MyModel.modules.SameArchTrainModule",
            "state_key": "truth",
            "pipeline_key": "state",
            "lat_weights_path": "/tmp/stats.pt",
            "loss_pow": 2,
            "lr": 3e-4,
        },
    })
    config_path = hydra_dir / "config.yaml"
    OmegaConf.save(training_cfg, config_path)
    return config_path


def test_resolve_forecast_config_from_training_run_dir(
        tmp_path: Path,
) -> None:
    r'''Missing forecast sections are filled from hydra/config.yaml.'''
    run_dir = tmp_path / "same_arch_run"
    _write_training_config(run_dir)

    cfg = OmegaConf.load(_forecast_yaml_path())
    cfg.training_run_dir = str(run_dir)
    cfg.exp_name = "forecast_out_name"
    cfg.ckpt_path = "data/models/forecast_out_name/best.ckpt"

    resolved = resolve_forecast_config(cfg)

    assert resolved.training_run_dir == str(run_dir)
    assert resolved.ckpt_path == str(run_dir / "best.ckpt")
    assert resolved.data._target_ == "MyModel.data.TrainDataModule"
    assert resolved.network._target_ == "MyModel.networks.SameArchTransformer"
    assert (
        resolved.forecast_module._target_
        == "MyModel.modules.SameArchForecastModule"
    )
    assert resolved.forecast_module.state_key == "truth"
    assert "lat_weights_path" not in resolved.forecast_module


def test_resolve_forecast_config_leaves_complete_cfg_unchanged(
        tmp_path: Path,
) -> None:
    r'''Explicit forecast config is not overridden by an unrelated exp_name.'''
    run_dir = tmp_path / "same_arch_run"
    _write_training_config(run_dir)

    cfg = OmegaConf.load(_forecast_yaml_path())
    cfg.exp_name = "nonexistent_run"
    cfg.data = OmegaConf.create({
        "_target_": "MyModel.data.TrainDataModule",
        "test_path": "/tmp/explicit_test.zarr",
        "state_variables": ["truth"],
        "forcing_variables": None,
        "auxiliary_path": None,
        "auxiliary_variables": None,
    })
    cfg.pre_pipeline = OmegaConf.create({
        "_target_": "MyModel.pipelines.PrePipeline",
    })
    cfg.post_pipeline = OmegaConf.create({
        "_target_": "MyModel.pipelines.PostPipeline",
    })
    cfg.network = OmegaConf.create({
        "_target_": "MyModel.networks.SameArchTransformer",
    })
    cfg.forecast_module = OmegaConf.create({
        "_target_": "MyModel.modules.SameArchForecastModule",
        "state_key": "explicit_truth",
        "network": "${network}",
        "pre_pipeline": "${pre_pipeline}",
        "post_pipeline": "${post_pipeline}",
    })
    cfg.ckpt_path = "/tmp/explicit.ckpt"

    resolved = resolve_forecast_config(cfg)

    assert resolved.ckpt_path == "/tmp/explicit.ckpt"
    assert resolved.forecast_module.state_key == "explicit_truth"
