"""Integration contract for the Flow framework migration."""

import torch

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
