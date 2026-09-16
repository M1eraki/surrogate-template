"""Compatibility exports for project data configuration targets."""

from flow_train.data import TrainDataset

from MyModel.modules.data_module import MyModelTrainDataModule

TrainDataModule = MyModelTrainDataModule

__all__ = ["MyModelTrainDataModule", "TrainDataModule", "TrainDataset"]
