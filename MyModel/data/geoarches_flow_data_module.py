#!/bin/env python
# -*- coding: utf-8 -*-

r'''Lightning DataModule for geoarches flow training.'''

from __future__ import annotations

import os.path
from typing import Iterable, Optional

import lightning.pytorch as pl
import torch.cuda
from torch.utils.data import DataLoader

from .geoarches_flow_dataset import GeoArchesFlowDataset


__all__ = ["GeoArchesFlowDataModule"]


class GeoArchesFlowDataModule(pl.LightningDataModule):
    r'''Train/validation dataloaders with offline deterministic predictions.'''

    def __init__(
            self,
            data_path: str,
            state_variables: Iterable[str],
            pred_state_train_path: str,
            pred_state_val_path: str,
            pred_state_variable: str = "pred_state",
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
    ) -> None:
        super().__init__()
        self._train_dataset: Optional[GeoArchesFlowDataset] = None
        self._val_dataset: Optional[GeoArchesFlowDataset] = None
        self.data_path = data_path
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.stats_path = stats_path
        self.time_units = time_units
        self.time_calendar = time_calendar
        self.state_variables = state_variables
        self.pred_state_train_path = pred_state_train_path
        self.pred_state_val_path = pred_state_val_path
        self.pred_state_variable = pred_state_variable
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
        if split_name == "train" and self.train_path is not None:
            return self.train_path
        if split_name == "val" and self.val_path is not None:
            return self.val_path
        return os.path.join(self.data_path, f"{split_name}.zarr")

    def setup(
            self,
            stage: str,
    ) -> None:
        if stage == "fit":
            self._train_dataset = GeoArchesFlowDataset(
                self._resolve_split_path("train"),
                state_variables=self.state_variables,
                pred_state_path=self.pred_state_train_path,
                pred_state_variable=self.pred_state_variable,
                forcing_variables=self.forcing_variables,
                auxiliary_path=self.auxiliary_path,
                auxiliary_variables=self.auxiliary_variables,
                n_steps=self.n_steps,
                n_step_size=self.n_step_size,
            )
        if stage in ("fit", "validate"):
            self._val_dataset = GeoArchesFlowDataset(
                self._resolve_split_path("val"),
                state_variables=self.state_variables,
                pred_state_path=self.pred_state_val_path,
                pred_state_variable=self.pred_state_variable,
                forcing_variables=self.forcing_variables,
                auxiliary_path=self.auxiliary_path,
                auxiliary_variables=self.auxiliary_variables,
                n_steps=self.n_steps,
                n_step_size=self.n_step_size,
            )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self._train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=self.pin_memory and torch.cuda.is_available(),
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
            drop_last=False,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self._val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            pin_memory=self.pin_memory and torch.cuda.is_available(),
            num_workers=self.n_workers,
            persistent_workers=self.n_workers > 0,
        )
