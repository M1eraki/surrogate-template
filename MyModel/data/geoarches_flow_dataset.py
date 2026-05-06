#!/bin/env python
# -*- coding: utf-8 -*-

r'''Datasets for geoarches flow training with offline deterministic means.'''

from __future__ import annotations

import logging
from typing import Dict, Iterable, Optional, Union

import numpy as np
import tensorstore as ts
import xarray as xr

from .dataset import TrainDataset


main_logger = logging.getLogger(__name__)


__all__ = ["GeoArchesFlowDataset"]


class GeoArchesFlowDataset(TrainDataset):
    r'''
    Training dataset that adds an offline deterministic ensemble mean.

    The base ``truth`` window is read exactly like :class:`TrainDataset`.
    ``pred_state`` is read from a separate zarr store at the sample start
    index and is expected to contain the deterministic ensemble-mean forecast
    for the target step in the same MyModel layout, without any geoarches
    latitude/longitude transpose or latitude roll.
    '''

    def __init__(
            self,
            data_path: str,
            state_variables: Iterable[str],
            pred_state_path: str,
            pred_state_variable: str = "pred_state",
            forcing_variables: Optional[Iterable[str]] = None,
            auxiliary_path: Optional[str] = None,
            auxiliary_variables: Optional[Iterable[str]] = None,
            n_steps: int = 2,
            n_step_size: int = 1,
            threads_limit: Union[str, int] = "shared",
    ) -> None:
        self.pred_state_path = str(pred_state_path)
        self.pred_state_variable = str(pred_state_variable)
        self._pred_state_dataset: Optional[ts.TensorStore] = None
        super().__init__(
            data_path=data_path,
            state_variables=state_variables,
            forcing_variables=forcing_variables,
            auxiliary_path=auxiliary_path,
            auxiliary_variables=auxiliary_variables,
            n_steps=n_steps,
            n_step_size=n_step_size,
            threads_limit=threads_limit,
        )
        self._check_pred_state_metadata()

    @property
    def pred_state_dataset(self) -> ts.TensorStore:
        r'''Lazily open the offline deterministic forecast array.'''
        if self._pred_state_dataset is None:
            context = ts.Context({
                "file_io_concurrency": {"limit": self.threads_limit},
                "data_copy_concurrency": {"limit": self.threads_limit},
            })
            self._pred_state_dataset = ts.open(
                {
                    "driver": "zarr",
                    "metadata_key": ".zarray",
                    "kvstore": {
                        "driver": "file",
                        "path": (
                            f"{self.pred_state_path}/"
                            f"{self.pred_state_variable}"
                        ),
                    },
                },
                context=context,
            ).result()
        return self._pred_state_dataset

    def _check_pred_state_metadata(self) -> None:
        r'''Validate pred_state store length and leading dimensions.'''
        with xr.open_zarr(self.pred_state_path) as ds:
            if self.pred_state_variable not in ds:
                raise KeyError(
                    f"Variable {self.pred_state_variable!r} is missing "
                    f"from pred_state store {self.pred_state_path!r}."
                )
            pred = ds[self.pred_state_variable]
            if pred.dims[0] not in ("time", "init_time"):
                raise ValueError(
                    f"{self.pred_state_variable!r} must have leading "
                    "dimension 'time' or 'init_time', got "
                    f"{pred.dims[0]!r}."
                )
            required = self.n_times - self._step_shift
            if pred.sizes[pred.dims[0]] < required:
                raise ValueError(
                    f"pred_state store has only "
                    f"{pred.sizes[pred.dims[0]]} samples, but the "
                    f"training dataset requires at least {required}."
                )
            reference = self.state_variables[0]
            with xr.open_zarr(self.data_path) as state_ds:
                state_var = state_ds[reference]
                leading_dims = (
                    ("time", "ensemble")
                    if self.use_ensemble
                    else ("time",)
                )
                n_leading = len(leading_dims)
                ref_shape = tuple(state_var.shape[n_leading:])
            if tuple(pred.shape[1:]) != ref_shape:
                raise ValueError(
                    f"pred_state trailing shape {tuple(pred.shape[1:])} "
                    f"does not match state trailing shape {ref_shape}."
                )
        main_logger.info(
            "Using offline deterministic predictions from %s/%s",
            self.pred_state_path,
            self.pred_state_variable,
        )

    def _get_pred_state(
            self,
            time_idx: int,
    ) -> np.ndarray:
        r'''Read one deterministic ensemble-mean prediction.'''
        pred = self.pred_state_dataset[time_idx].read().result()
        pred = np.asarray(pred, dtype=np.float32)
        return np.nan_to_num(pred, nan=0.0)

    def __getitem__(
            self,
            idx: int,
    ) -> Dict[str, np.ndarray]:
        r'''Return base sample plus ``pred_state`` aligned to ``time_idx``.'''
        sample = super().__getitem__(idx)
        time_idx = idx // self.n_ensemble
        sample["pred_state"] = self._get_pred_state(time_idx)
        return sample
