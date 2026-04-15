#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

# System modules
import logging
import os.path
from typing import Optional, Iterable

# External modules
import lightning.pytorch as pl
import torch.cuda
from torch.utils.data import DataLoader

# Internal modules
from .dataset import TrainDataset

__all__ = [
    "TrainDataModule",
]


main_logger = logging.getLogger(__name__)


class TrainDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for training data stored in zarr format.

    Provides train and validation dataloaders for the surrogate model training
    pipeline.
    """
    def __init__(
            self,
            data_path: str,
            state_variables: Iterable[str],
            train_path: Optional[str] = None,
            val_path: Optional[str] = None,
            test_path: Optional[str] = None,
            stats_path: Optional[str] = None,
            time_units: Optional[str] = None,
            time_calendar: Optional[str] = None,
            forcing_variables: Optional[Iterable[str]] = None,
            auxiliary_path: Optional[str] = None,
            auxiliary_variables: Optional[Iterable[str]] = None,
            n_steps: int = 2,
            n_step_size: int = 1,
            batch_size: int = 64,
            val_batch_size: int = 16,
            n_workers: int = 4,
            pin_memory: bool = True,
    ):
        r'''
        Initialize the DataModule.

        Parameters
        ----------
        data_path : str
            Base path to the dataset directory containing `train.zarr` and
            `val.zarr`. Used as the fallback location when explicit
            ``train_path`` or ``val_path`` are not provided.
        state_variables : Iterable[str]
            List of state variable names to include in the samples.
        train_path : str, optional, default None
            Explicit path to the training zarr store. Overrides
            ``data_path/train.zarr`` when provided.
        val_path : str, optional, default None
            Explicit path to the validation zarr store. Overrides
            ``data_path/val.zarr`` when provided.
        test_path : str, optional, default None
            Optional path to a test zarr store. Stored on the
            datamodule for compatibility with shared train/forecast
            data configs.
        stats_path : str, optional, default None
            Optional path to statistics used by pipelines or modules.
            Stored for compatibility with shared data configs.
        time_units : str, optional, default None
            Optional CF-style time units metadata stored for shared
            train/forecast data configs.
        time_calendar : str, optional, default None
            Optional CF calendar metadata stored for shared
            train/forecast data configs.
        forcing_variables : Iterable[str], optional, default None
            List of forcing variable names to include in the samples. If None,
            no forcing variables are included.
        auxiliary_path : str, optional, default None
            Path to an auxiliary netCDF dataset containing static variables
            (e.g. mesh, land-sea mask). If None, no auxiliary data is included.
        auxiliary_variables : Iterable[str], optional, default None
            List of variable names to retrieve from the auxiliary dataset. Only
            used if auxiliary_path is not None.
        n_steps : int, default 2
            Number of time steps to include in each sample.
        n_step_size : int, default 1
            Step size between consecutive time steps in each sample.
        batch_size : int, default 64
            Batch size for training.
        val_batch_size : int, default 16
            Batch size for validation.
        n_workers : int, default 4
            Number of data loading workers.
        pin_memory : bool, default True
            Whether to pin memory for faster GPU transfer, suitable for Nvidia
            GPUs devices. Is ignored if CUDA is not available.
        '''
        super().__init__()
        self._train_dataset: Optional[TrainDataset] = None
        self._val_dataset: Optional[TrainDataset] = None
        self.data_path = data_path
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.stats_path = stats_path
        self.time_units = time_units
        self.time_calendar = time_calendar
        self.state_variables = state_variables
        self.forcing_variables = forcing_variables
        self.auxiliary_path = auxiliary_path
        self.auxiliary_variables = auxiliary_variables
        self.n_steps = n_steps
        self.n_step_size = n_step_size
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.n_workers = n_workers
        self.pin_memory = pin_memory

    def _resolve_split_path(
            self,
            split_name: str,
    ) -> str:
        r'''
        Resolve the zarr path for a dataset split.

        Parameters
        ----------
        split_name : str
            Either ``"train"`` or ``"val"``.

        Returns
        -------
        str
            Absolute or relative path to the requested split.
        '''
        if split_name == "train" and self.train_path is not None:
            return self.train_path
        if split_name == "val" and self.val_path is not None:
            return self.val_path
        return os.path.join(
            self.data_path, f"{split_name}.zarr",
        )

    def setup(self, stage: str) -> None:
        """
        Set up datasets for the given stage.

        Parameters
        ----------
        stage : str
            One of 'fit', 'validate', or 'predict'.
        """
        if stage == "fit":
            self._train_dataset = TrainDataset(
                self._resolve_split_path("train"),
                state_variables=self.state_variables,
                forcing_variables=self.forcing_variables,
                auxiliary_path=self.auxiliary_path,
                auxiliary_variables=self.auxiliary_variables,
                n_steps=self.n_steps,
                n_step_size=self.n_step_size
            )
        if stage in ("fit", "validate"):
            self._val_dataset = TrainDataset(
                self._resolve_split_path("val"),
                state_variables=self.state_variables,
                forcing_variables=self.forcing_variables,
                auxiliary_path=self.auxiliary_path,
                auxiliary_variables=self.auxiliary_variables,
                n_steps=self.n_steps,
                n_step_size=self.n_step_size
            )

    def train_dataloader(self) -> DataLoader:
        """Return training dataloader."""
        return DataLoader(
            self._train_dataset, batch_size=self.batch_size,
            shuffle=True,
            pin_memory=self.pin_memory and torch.cuda.is_available(),
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
            drop_last=False,
        )

    def val_dataloader(self) -> DataLoader:
        """Return validation dataloader."""
        return DataLoader(
            self._val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            pin_memory=self.pin_memory and torch.cuda.is_available(),
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
        )
