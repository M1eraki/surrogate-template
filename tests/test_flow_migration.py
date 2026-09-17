"""Integration contract for the Flow framework migration."""

import inspect
from pathlib import Path
import shlex
from types import SimpleNamespace
import tomllib

import torch
from omegaconf import OmegaConf
import pytest

from flow_train.data import TrainDataset
from flow_train import TrainingModule
from flow_core.inference import InferenceModule
from flow_core.post_processing.module import PostModule
from flow_core.pre_processing.module import PreModule

from MyModel.data import TrainDataModule
from MyModel.modules.data_module import (
    MyModelTrainDataModule,
    _ReplicatedDistributedSampler,
)
from MyModel.modules.single_state_processing import (
    SingleStateResidualPrediction,
    SingleStateSelectionNormalization,
)


def test_legacy_data_export_points_to_project_adapter() -> None:
    assert TrainDataModule is MyModelTrainDataModule


def test_legacy_data_submodules_are_thin_flow_compatibility_exports() -> None:
    from MyModel.data.data_module import TrainDataModule as LegacyDataModule
    from MyModel.data.dataset import TrainDataset as LegacyDataset

    assert LegacyDataModule is MyModelTrainDataModule
    assert LegacyDataset is TrainDataset


def test_project_data_adapter_uses_flow_dataset() -> None:
    module = MyModelTrainDataModule(
        data_path="root",
        train_path="train.zarr",
        val_path="val.zarr",
        test_path="test.zarr",
        stats_path="stats.pt",
        state_variables=["truth"],
        n_workers=0,
    )
    assert module.dataset_class is TrainDataset
    assert module._resolve_split_path("train") == "train.zarr"
    assert module._resolve_split_path("val") == "val.zarr"
    assert module.test_path == "test.zarr"
    assert module.stats_path == "stats.pt"


def test_replicated_sampler_remains_project_owned() -> None:
    assert _ReplicatedDistributedSampler.__module__ == (
        "MyModel.modules.data_module"
    )


def test_single_state_processors_use_flow_bases() -> None:
    assert issubclass(SingleStateSelectionNormalization, PreModule)
    assert issubclass(SingleStateResidualPrediction, PostModule)


def test_project_modules_use_flow_bases() -> None:
    from MyModel.modules import (
        GeoArchesDetForecastModule,
        GeoArchesDetTrainModule,
        SameArchForecastModule,
        SameArchTrainModule,
    )

    assert issubclass(SameArchTrainModule, TrainingModule)
    assert issubclass(GeoArchesDetTrainModule, TrainingModule)
    assert issubclass(SameArchForecastModule, InferenceModule)
    assert issubclass(GeoArchesDetForecastModule, InferenceModule)


def test_legacy_module_bases_are_flow_aliases() -> None:
    from MyModel.modules.forecast_module import ForecastModule
    from MyModel.modules.train_module import TrainingModule as LegacyTraining

    assert ForecastModule is InferenceModule
    assert LegacyTraining is TrainingModule


def test_project_residual_training_preserves_configured_adamw_betas() -> None:
    from MyModel.modules.single_state_residual import (
        SingleStateResidualTrainingModule,
    )
    from MyModel.pipelines import PostPipeline, PrePipeline

    module = SingleStateResidualTrainingModule(
        network=torch.nn.Linear(2, 2),
        pre_pipeline=PrePipeline(state=torch.nn.Identity()),
        post_pipeline=PostPipeline(state=torch.nn.Identity()),
        state_key="state",
        betas=(0.9, 0.999),
        lr_warmup_steps=0,
        total_steps=1,
    )
    optimizer = module.configure_optimizers()["optimizer"]

    assert {group["betas"] for group in optimizer.param_groups} == {
        (0.9, 0.999)
    }


def test_forecast_namespace_forwards_to_flow() -> None:
    from flow_forecast.forecast.checkpoint import load_forecast_model
    from flow_forecast.forecast.forecast_model import ForecastModel
    from MyModel.forecast.checkpoint import (
        load_forecast_model as compatibility_loader,
    )
    from MyModel.forecast.forecast_model import (
        ForecastModel as CompatibilityForecastModel,
    )
    from MyModel.forecast.training_config import resolve_forecast_config

    assert compatibility_loader is load_forecast_model
    assert CompatibilityForecastModel is ForecastModel
    assert callable(resolve_forecast_config)


def test_resolver_links_new_and_legacy_inference_keys() -> None:
    from MyModel.forecast.training_config import resolve_forecast_config

    cfg = OmegaConf.create(
        {
            "data": {"state_variables": ["truth"]},
            "network": {"_target_": "torch.nn.Identity"},
            "pre_pipeline": {"_target_": "torch.nn.Identity"},
            "post_pipeline": {"_target_": "torch.nn.Identity"},
            "inference_module": {
                "_target_": "MyModel.modules.SameArchForecastModule",
                "state_key": "truth",
            },
            "forecast_module": {"pipeline_key": "state"},
        }
    )

    resolved = resolve_forecast_config(cfg)

    for key in ("inference_module", "forecast_module"):
        assert resolved[key]._target_.endswith("SameArchForecastModule")
        assert resolved[key].state_key == "truth"
        assert resolved[key].pipeline_key == "state"
        assert resolved[key].network == resolved.network
        assert resolved[key].pre_pipeline == resolved.pre_pipeline
        assert resolved[key].post_pipeline == resolved.post_pipeline


def test_project_forecast_entry_resolves_before_flow_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from MyModel import forecast_cli

    cfg = OmegaConf.create({"marker": "raw"})
    resolved = OmegaConf.create({"marker": "resolved"})
    calls: list[tuple[str, str]] = []

    monkeypatch.setattr(
        forecast_cli,
        "resolve_forecast_config",
        lambda value: resolved if value is cfg else None,
    )
    monkeypatch.setattr(
        forecast_cli,
        "_write_resolved_config",
        lambda value: calls.append(("write", value.marker)),
    )
    monkeypatch.setattr(
        forecast_cli,
        "_launch_forecast",
        lambda value: calls.append(("launch", value.marker)),
    )

    forecast_cli.launch(cfg)

    assert calls == [("write", "resolved"), ("launch", "resolved")]


@pytest.mark.parametrize(
    ("path", "expected"),
    [("local.ckpt", False), ("weights.pt", True)],
)
def test_trusted_loader_only_relaxes_local_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    expected: bool,
) -> None:
    from MyModel import trusted_forecast_cli

    received: dict[str, object] = {}

    def fake_load(*args: object, **kwargs: object) -> object:
        received.update(kwargs)
        return object()

    monkeypatch.setattr(trusted_forecast_cli, "_ORIGINAL_TORCH_LOAD", fake_load)
    trusted_forecast_cli._trusted_torch_load(path, weights_only=True)

    assert received["weights_only"] is expected


def test_sae_cache_uses_flow_inference_checkpoint_contract() -> None:
    from MyModel.interpret.cache_activations import _load_module

    source = inspect.getsource(_load_module)
    assert "flow_core.inference.checkpoint" in source
    assert "cfg.inference_module" in source
    assert "inference_module=module" in source
    assert "forecast_module=module" not in source


def test_sae_forecast_uses_flow_runtime() -> None:
    from evaluation.sae import forecast_sae

    assert forecast_sae.load_forecast_model.__module__.startswith(
        "flow_forecast"
    )
    assert forecast_sae.initialize_client.__module__.startswith("flow_core")
    assert forecast_sae.setup_environment.__module__.startswith("flow_core")
    assert forecast_sae.check_written_regions.__module__.startswith(
        "flow_forecast"
    )
    assert forecast_sae.run_forecast.__module__.startswith("flow_forecast")
    source = inspect.getsource(forecast_sae.run_local_forecast_sae)
    assert "n_persist_flush=cfg.dask.n_persist_flush" in source


def test_project_tensor_helpers_remain_owned_and_functional() -> None:
    from MyModel.modules.utils import preprocess_data, process_inputs
    from MyModel.pipelines import PostPipeline, PrePipeline

    class DifferencePost(torch.nn.Module):
        def to_latent(
            self,
            target: torch.Tensor,
            initial: torch.Tensor,
            *args: object,
            **kwargs: object,
        ) -> torch.Tensor:
            return target - initial

        def forward(
            self,
            prediction: torch.Tensor,
            initial: torch.Tensor,
            *args: object,
            **kwargs: object,
        ) -> torch.Tensor:
            return prediction + initial

    states_surface = torch.arange(2 * 3 * 2 * 2 * 2).reshape(
        2, 3, 2, 2, 2
    ).float()
    states_levels = torch.arange(2 * 3 * 2 * 3 * 2 * 2).reshape(
        2, 3, 2, 3, 2, 2
    ).float()
    pre_pipeline = PrePipeline(
        states_surface=torch.nn.Identity(),
        states_levels=torch.nn.Identity(),
    )
    post_pipeline = PostPipeline(
        states_surface=DifferencePost(),
        states_levels=DifferencePost(),
    )

    inputs = process_inputs(
        states_surface[:, :-1], states_levels[:, :-1], pre_pipeline
    )
    prepared, latent_surface, latent_levels = preprocess_data(
        states_surface,
        states_levels,
        pre_pipeline,
        post_pipeline,
    )

    assert inputs.shape == (2, 16, 2, 2)
    torch.testing.assert_close(prepared, inputs)
    torch.testing.assert_close(
        latent_surface,
        states_surface[:, -1] - states_surface[:, -2],
    )
    torch.testing.assert_close(
        latent_levels,
        states_levels[:, -1] - states_levels[:, -2],
    )


def test_forecast_compatibility_exports_point_to_flow() -> None:
    from flow_forecast.forecast.output import OutputWriter
    from flow_forecast.forecast.validation import ForecastStoreBuilder
    from MyModel.forecast.output import OutputWriter as CompatibilityWriter
    from MyModel.forecast.validation import (
        ForecastStoreBuilder as CompatibilityBuilder,
    )

    assert CompatibilityWriter is OutputWriter
    assert CompatibilityBuilder is ForecastStoreBuilder


def test_flow_test_runs_each_suite_in_an_isolated_pytest_process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    from MyModel import _testing

    calls: list[list[str]] = []

    def fake_run(command: list[str], cwd: str):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(_testing, "_project_root", lambda: tmp_path)
    monkeypatch.setattr(
        _testing,
        "_discover_targets",
        lambda root: (
            ["tests", "flow-core/tests", "flow-train/tests"],
            ["MyModel", "flow_core", "flow_train"],
        ),
    )
    monkeypatch.setattr(_testing.subprocess, "run", fake_run)

    assert _testing.main() == 0
    assert len(calls) == 3
    assert ["tests", "flow-core/tests", "flow-train/tests"] == [
        call[3] for call in calls
    ]
    assert ["--cov=MyModel", "--cov=flow_core", "--cov=flow_train"] == [
        call[4] for call in calls
    ]


def test_default_pytest_excludes_only_local_evaluation_tests() -> None:
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as stream:
        config = tomllib.load(stream)
    addopts = config["tool"]["pytest"]["ini_options"]["addopts"]
    if isinstance(addopts, str):
        addopts = shlex.split(addopts)
    ignored = {
        option.removeprefix("--ignore=")
        for option in addopts
        if option.startswith("--ignore=")
    }
    expected = {
        "tests/test_build_laf_lime_perturbations.py",
        "tests/test_build_laf_perturbations_for_blocking_events.py",
        "tests/test_det_crps_ens4_ensemble_metrics_config.py",
        "tests/test_det_crps_forecast_evaluation_config.py",
        "tests/test_estimate_importance_flow003.py",
        "tests/test_group_shap_flow_ensemble_binx.py",
        "tests/test_group_shap_flow_ensemble_binx_uncertainty.py",
        "tests/test_identify_ural_blocking_binx.py",
        "tests/test_lime_variable_grouping.py",
        "tests/test_lime_z500_fullfield_common.py",
        "tests/test_lime_z500_fullfield_fit.py",
        "tests/test_lime_z500_fullfield_forecasts.py",
        "tests/test_lime_z500_fullfield_viz.py",
        "tests/test_lon_rope_forecast_evaluation_config.py",
        "tests/test_plot_continuous_mask_lime_binx_events_summary.py",
        "tests/test_plot_flow_forecast_003_ens10_ensemble_metrics.py",
        "tests/test_plot_group_shap_flow_ensemble_binx.py",
        "tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py",
        "tests/test_plot_importance_flow003.py",
        "tests/test_plot_lime_official_binx_events_summary.py",
        "tests/test_plot_lime_official_binx_fit_scatter.py",
        "tests/test_plot_lime_official_binx_single_event.py",
        "tests/test_plot_ural_blocking_event_binx_forecasts.py",
        "tests/test_run_continuous_mask_lime_binx_single_member.py",
        "tests/test_run_group_shap_flow_ensemble_binx_all_2020.py",
        "tests/test_run_group_shap_flow_ensemble_binx_uncertainty.py",
        "tests/test_run_lime_official_binx_single_event.py",
    }

    assert ignored == expected
