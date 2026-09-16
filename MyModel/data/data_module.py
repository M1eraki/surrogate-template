"""Compatibility module for historical data-module import paths."""

from MyModel.modules.data_module import MyModelTrainDataModule

TrainDataModule = MyModelTrainDataModule

__all__ = ["MyModelTrainDataModule", "TrainDataModule"]
