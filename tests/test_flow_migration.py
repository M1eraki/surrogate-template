"""Integration contract for the Flow framework migration."""

from flow_train.data import TrainDataset

from MyModel.data import TrainDataModule
from MyModel.modules.data_module import (
    MyModelTrainDataModule,
    _ReplicatedDistributedSampler,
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
