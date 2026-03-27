#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: {{cookiecutter.author_name}}, {{cookiecutter.author_email}}
#
#    Copyright (C) {{cookiecutter.project_year}}  {{cookiecutter.author_name}}

# System modules
import logging
from typing import Dict, Iterable, List, Optional, Tuple
from pathlib import Path

# External modules
import dask.array
import zarr
import xarray as xr
import pandas as pd
import numpy as np
from dask.delayed import Delayed
from numpy.typing import ArrayLike

# Internal modules


main_logger = logging.getLogger(__name__)


__all__ = [
    "OutputWriter"
]


class OutputWriter(object):
    r'''
    Write forecast predictions to a zarr output store.

    Parameters
    ----------
    data_path : str
        Path to the reference zarr store for coordinate
        and dimension metadata.
    state_variables : Iterable[str]
        List of state variable names to write.
    store_path : str
        Path where the output zarr store will be created
        or appended to.
    init_times : pd.DatetimeIndex
        All possible initialization times.
    lead_times : pd.TimedeltaIndex
        All possible lead times.
    ens_mems : ArrayLike or int, optional
        Ensemble member indices or count. Default is 1.
    recreate : bool, optional
        If True, create a new zarr store. Default is True.
    '''
    def __init__(
            self,
            data_path: str,
            state_variables: Iterable[str],
            store_path: str,
            init_times: pd.DatetimeIndex,
            lead_times: pd.TimedeltaIndex,
            ens_mems: ArrayLike | int = 1,
            recreate: bool = True
    ) -> None:
        self.data_path = data_path
        self.state_variables = list(state_variables)
        self.store_path = store_path
        self.init_times = init_times
        self.lead_times = lead_times

        ens_array = np.asarray(ens_mems)
        if ens_array.ndim == 0:
            self.ens_mems = np.arange(
                int(ens_array.item())
            )
        else:
            self.ens_mems = np.unique(ens_array)

        self.recreate = recreate
        self._reference_ds = xr.open_zarr(data_path)
        self._ensure_zarr_store()

    def _get_spatial_dims(self) -> List[str]:
        r'''
        Return spatial dimension names from the reference.

        Returns
        -------
        list of str
            Dimension names excluding ``time`` and
            ``ensemble``.
        '''
        return [
            dim for dim in self._reference_ds.dims
            if dim not in ['time', 'ensemble']
        ]

    def _get_variable_spatial_info(
            self,
            var: str,
            spatial_dims: List[str],
    ) -> Tuple[List[str], List[int]]:
        r'''
        Get spatial dimension names and sizes for a variable.

        Parameters
        ----------
        var : str
            Variable name in the reference dataset.
        spatial_dims : list of str
            Spatial dimension names.

        Returns
        -------
        ref_dims : list of str
            Spatial dimension names for this variable.
        ref_shape : list of int
            Corresponding sizes.
        '''
        ref_var = self._reference_ds[var]
        valid_indices = [
            k for k, d in enumerate(ref_var.dims)
            if d in spatial_dims
        ]
        ref_dims = [
            ref_var.dims[k] for k in valid_indices
        ]
        ref_shape = [
            ref_var.shape[k] for k in valid_indices
        ]
        return ref_dims, ref_shape

    def _ensure_zarr_store(self) -> None:
        r'''
        Ensure the output zarr store exists correctly.

        Raises
        ------
        ValueError
            If recreate=False and store has wrong shape.
        '''
        store_path_obj = Path(self.store_path)

        if self.recreate:
            self._create_empty_zarr()
        else:
            if not store_path_obj.exists():
                main_logger.info(
                    "Output zarr store does not exist; "
                    "creating new store even though "
                    "recreate=False was specified"
                )
                self._create_empty_zarr()
                return

            try:
                output_ds = xr.open_zarr(
                    str(self.store_path),
                    consolidated=False,
                )
                self._verify_store_shape(output_ds)
            except Exception as e:
                raise ValueError(
                    f"Failed to verify output zarr "
                    f"store at {self.store_path}: {e}"
                )

    def _create_empty_zarr(self) -> None:
        r'''Create an empty NaN-filled zarr store.'''
        main_logger.info(
            f"Creating empty zarr store at "
            f"{self.store_path}"
        )

        spatial_dims = self._get_spatial_dims()

        coords = {}
        for dim in spatial_dims:
            if dim in self._reference_ds.coords:
                coords[dim] = (
                    self._reference_ds.coords[dim].values
                )

        coords['init_time'] = self.init_times
        coords['lead_time'] = self.lead_times
        coords['ensemble'] = self.ens_mems

        data_vars = {}
        encoding = {}
        for var in self.state_variables:
            ref_dims, ref_shape = (
                self._get_variable_spatial_info(
                    var, spatial_dims,
                )
            )
            ref_dtype = self._reference_ds[var].dtype

            shape = (
                len(self.init_times),
                len(self.lead_times),
                len(self.ens_mems),
                *ref_shape,
            )
            data_vars[var] = (
                (
                    "init_time", "lead_time",
                    "ensemble", *ref_dims,
                ),
                np.full(shape, np.nan, dtype=ref_dtype),
            )

            chunks = (
                1,
                len(self.lead_times),
                1,
                *ref_shape,
            )
            encoding[var] = {"chunks": chunks}

        ds = xr.Dataset(data_vars, coords=coords)
        ds.to_zarr(
            self.store_path, mode='w',
            consolidated=True,
            encoding=encoding,
        )
        zarr.consolidate_metadata(self.store_path)

        main_logger.info(
            f"Empty zarr store created with shape: "
            f"(init_time={len(self.init_times)}, "
            f"lead_time={len(self.lead_times)}, "
            f"ensemble={len(self.ens_mems)}, "
            f"spatial_dims={ref_shape})"
        )

    def _verify_store_shape(
            self,
            output_ds: xr.Dataset,
    ) -> None:
        r'''
        Verify that the output zarr store has correct shape.

        Parameters
        ----------
        output_ds : xr.Dataset
            The output xarray Dataset to verify.

        Raises
        ------
        ValueError
            If any dimension size does not match.
        '''
        var_name = self.state_variables[0]
        if var_name not in output_ds:
            raise ValueError(
                f"State variable '{var_name}' not "
                f"found in output store"
            )

        var_data = output_ds[var_name]
        expected_dims = {
            'init_time': len(self.init_times),
            'lead_time': len(self.lead_times),
            'ensemble': len(self.ens_mems),
        }

        for dim_name, expected_len in (
            expected_dims.items()
        ):
            if dim_name not in var_data.dims:
                raise ValueError(
                    f"Dimension '{dim_name}' not "
                    f"found in variable '{var_name}'"
                )
            actual_len = var_data.sizes[dim_name]
            if actual_len != expected_len:
                raise ValueError(
                    f"Dimension mismatch for "
                    f"'{dim_name}': expected "
                    f"{expected_len}, got "
                    f"{actual_len}"
                )

        main_logger.info(
            f"Verified output zarr store shape: "
            f"init_time="
            f"{expected_dims['init_time']}, "
            f"lead_time="
            f"{expected_dims['lead_time']}, "
            f"ensemble="
            f"{expected_dims['ensemble']}"
        )

    def _write_batch_element(
            self,
            predictions: Dict[str, np.ndarray],
            batch_idx: int,
            init_idx: int,
            ens_idx: int,
            lead_indices: np.ndarray,
            spatial_dims: List[str],
    ) -> Optional[Delayed]:
        r'''
        Write a single batch element to the zarr store.

        Parameters
        ----------
        predictions : Dict[str, np.ndarray]
            Variable names to prediction arrays.
        batch_idx : int
            Batch index to write.
        init_idx : int
            Init time index in the output store.
        ens_idx : int
            Ensemble index in the output store.
        lead_indices : np.ndarray
            Lead time indices in the output store.
        spatial_dims : list of str
            Spatial dimension names.

        Returns
        -------
        Delayed or None
            Delayed write object, or None if no variables
            are present.
        '''
        lead_start = lead_indices[0]
        lead_end = lead_indices[-1] + 1

        data_vars = {}
        for var in self.state_variables:
            if var not in predictions:
                continue
            batch_data = predictions[var][batch_idx]
            write_data = batch_data[
                np.newaxis, :, np.newaxis, ...
            ]

            ref_dims, _ = (
                self._get_variable_spatial_info(
                    var, spatial_dims,
                )
            )
            dims = (
                "init_time", "lead_time",
                "ensemble", *ref_dims,
            )
            dask_data = dask.array.from_array(
                write_data, chunks=-1,
            )
            data_vars[var] = (dims, dask_data)

        if not data_vars:
            return None

        coords = {
            "init_time": self.init_times[
                init_idx:init_idx + 1
            ],
            "lead_time": self.lead_times[
                lead_start:lead_end
            ],
            "ensemble": self.ens_mems[
                ens_idx:ens_idx + 1
            ],
        }

        ds = xr.Dataset(data_vars, coords=coords)

        region = {
            "init_time": slice(
                init_idx, init_idx + 1,
            ),
            "lead_time": slice(
                lead_start, lead_end,
            ),
            "ensemble": slice(
                ens_idx, ens_idx + 1,
            ),
        }

        return ds.to_zarr(
            self.store_path,
            region=region,
            compute=False,
            safe_chunks=False,
        )

    def write(
            self,
            predictions: Dict[str, np.ndarray],
            init_times: pd.DatetimeIndex,
            ens_mems: ArrayLike,
            lead_times: pd.TimedeltaIndex,
    ) -> List[Delayed]:
        r'''
        Write forecast trajectories as lazy Delayed writes.

        Wraps predictions into dask-backed xr.Datasets and
        calls to_zarr with compute=False. Returns Delayed
        objects that must be computed to materialize writes.

        Parameters
        ----------
        predictions : Dict[str, np.ndarray]
            Variable names to prediction arrays with shape
            (batch, lead_time, ...).
        init_times : pd.DatetimeIndex
            Initialization times for each batch element.
        ens_mems : ArrayLike
            Ensemble member indices for each batch element.
        lead_times : pd.TimedeltaIndex
            Lead times for the forecast trajectory.

        Returns
        -------
        List[Delayed]
            Delayed objects for each batch element write.
        '''
        main_logger.info(
            f"Writing predictions to zarr store at "
            f"{self.store_path} for "
            f"{len(init_times)} init times"
        )

        init_times = pd.DatetimeIndex(init_times)
        ens_mems = np.asarray(ens_mems)
        lead_times = pd.TimedeltaIndex(lead_times)

        init_indices = np.array([
            np.where(self.init_times == t)[0][0]
            for t in init_times
        ])
        lead_indices = np.array([
            np.where(self.lead_times == t)[0][0]
            for t in lead_times
        ])
        ens_indices = np.array([
            np.where(self.ens_mems == e)[0][0]
            for e in ens_mems
        ])

        # Validate shapes
        for var in self.state_variables:
            if var not in predictions:
                main_logger.warning(
                    f"Variable '{var}' not found in "
                    f"predictions, skipping"
                )
                continue

            pred_data = predictions[var]
            batch_size = pred_data.shape[0]
            n_lead = pred_data.shape[1]

            if batch_size != len(init_times):
                raise ValueError(
                    f"Batch size mismatch for "
                    f"'{var}': predictions has "
                    f"batch={batch_size} but "
                    f"init_times has length "
                    f"{len(init_times)}"
                )
            if n_lead != len(lead_times):
                raise ValueError(
                    f"Lead time mismatch for "
                    f"'{var}': predictions has "
                    f"lead_time={n_lead} but "
                    f"lead_times has length "
                    f"{len(lead_times)}"
                )

        spatial_dims = self._get_spatial_dims()

        delayed_list: List[Delayed] = []
        batch_size = len(init_times)

        for batch_idx in range(batch_size):
            delayed = self._write_batch_element(
                predictions,
                batch_idx,
                init_indices[batch_idx],
                ens_indices[batch_idx],
                lead_indices,
                spatial_dims,
            )
            if delayed is not None:
                delayed_list.append(delayed)

        return delayed_list
