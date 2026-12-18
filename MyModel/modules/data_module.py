#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

# System modules
import logging
import os.path
from typing import Optional, Iterable

# External modules
import lightning.pytorch as pl
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler

# Internal modules
from flow_train.data import TrainDataset

__all__ = [
    "MyModelTrainDataModule",
    "TrainDataModule",
]


main_logger = logging.getLogger(__name__)


class _ReplicatedDistributedSampler(Sampler[int]):
    r'''Shard samples by replica groups while repeating each shard in-group.

    Ranks in the same replica group receive identical sample indices. Different
    replica groups receive disjoint shards. This is useful for ensemble-style
    DDP where ranks in one group produce different stochastic members for the
    same target sample.
    '''

    def __init__(
            self,
            dataset: TrainDataset,
            group_size: Optional[int] = None,
            shuffle: bool = True,
            seed: int = 0,
            drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.group_size = group_size
        self.shuffle = shuffle
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def _distributed_info(self) -> tuple[int, int, int, int]:
        if not dist.is_available() or not dist.is_initialized():
            return 1, 0, 1, 0

        world_size = dist.get_world_size()
        rank = dist.get_rank()
        group_size = (
            world_size
            if self.group_size is None
            else int(self.group_size)
        )
        group_size = min(group_size, world_size)
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}.")
        if world_size % group_size != 0:
            raise ValueError(
                "DDP world_size must be divisible by replicated group size, "
                f"got world_size={world_size}, group_size={group_size}."
            )
        num_groups = world_size // group_size
        group_id = rank // group_size
        return world_size, rank, num_groups, group_id

    def __iter__(self):
        _, _, num_groups, group_id = self._distributed_info()
        n_items = len(self.dataset)

        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(n_items, generator=generator).tolist()
        else:
            indices = list(range(n_items))

        if self.drop_last:
            total_size = (n_items // num_groups) * num_groups
            indices = indices[:total_size]
        else:
            total_size = (
                (n_items + num_groups - 1) // num_groups
            ) * num_groups
            padding = total_size - len(indices)
            if padding > 0:
                indices += indices[:padding]

        return iter(indices[group_id:total_size:num_groups])

    def __len__(self) -> int:
        _, _, num_groups, _ = self._distributed_info()
        n_items = len(self.dataset)
        if self.drop_last:
            return n_items // num_groups
        return (n_items + num_groups - 1) // num_groups

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


class MyModelTrainDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for training data stored in zarr format.

    Provides train and validation dataloaders for the surrogate model training
    pipeline.
    """

    dataset_class = TrainDataset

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
            ddp_replicate_batches: bool = False,
            ddp_replica_group_size: Optional[int] = None,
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
        self.ddp_replicate_batches = bool(ddp_replicate_batches)
        self.ddp_replica_group_size = ddp_replica_group_size

    def _replicated_sampler(
            self,
            dataset: TrainDataset,
            shuffle: bool,
    ) -> Optional[_ReplicatedDistributedSampler]:
        if not self.ddp_replicate_batches:
            return None
        return _ReplicatedDistributedSampler(
            dataset,
            group_size=self.ddp_replica_group_size,
            shuffle=shuffle,
            seed=0,
            drop_last=False,
        )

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
            self._train_dataset = self.dataset_class(
                self._resolve_split_path("train"),
                state_variables=self.state_variables,
                forcing_variables=self.forcing_variables,
                auxiliary_path=self.auxiliary_path,
                auxiliary_variables=self.auxiliary_variables,
                n_steps=self.n_steps,
                n_step_size=self.n_step_size
            )
        if stage in ("fit", "validate"):
            self._val_dataset = self.dataset_class(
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
        sampler = self._replicated_sampler(self._train_dataset, shuffle=True)
        return DataLoader(
            self._train_dataset, batch_size=self.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            pin_memory=self.pin_memory and torch.cuda.is_available(),
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
            drop_last=False,
        )

    def val_dataloader(self) -> DataLoader:
        """Return validation dataloader."""
        sampler = self._replicated_sampler(self._val_dataset, shuffle=False)
        return DataLoader(
            self._val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            sampler=sampler,
            pin_memory=self.pin_memory and torch.cuda.is_available(),
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
        )


# Historical configs used both ``MyModel.data.TrainDataModule`` and
# ``MyModel.modules.data_module.TrainDataModule``.  Keep those targets as
# aliases while making the project-owned adapter explicit.
TrainDataModule = MyModelTrainDataModule
