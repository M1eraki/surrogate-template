#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: {{cookiecutter.author_name}}, {{cookiecutter.author_email}}
#
#    Copyright (C) {{cookiecutter.project_year}}  {{cookiecutter.author_name}}

# System modules
import logging
from typing import Iterable, Dict
from pathlib import Path

# External modules
import zarr
import xarray as xr
import pandas as pd
import numpy as np
from numpy.typing import ArrayLike

# Internal modules


main_logger = logging.getLogger(__name__)


__all__ = [
    "OutputWriter"
]


class OutputWriter(object):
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
        r'''
        Initialize the OutputWriter for storing forecast predictions.

        Parameters
        ----------
        data_path : str
            Path to the reference zarr store to extract coordinate and
            dimension
            metadata from.
        state_variables : Iterable[str]
            List of state variable names to write.
        store_path : str
            Path where the output zarr store will be created or appended to.
        init_times : pd.DatetimeIndex
            All possible initialization times for the output zarr store.
        lead_times : pd.TimedeltaIndex
            All possible lead times for the output zarr store.
        ens_mems : ArrayLike or int, optional
            Ensemble member indices or count. If array-like, the unique values
            are used. If int, interpreted as total number of ensemble members.
            Default is 1 (single member).
        recreate : bool, optional
            If True, create a new zarr store (overwriting any existing store).
            If False, verify that the existing store has the expected shape.
            Default is True.
        '''
        self.data_path = data_path
        self.state_variables = list(state_variables)
        self.store_path = store_path
        self.init_times = init_times
        self.lead_times = lead_times

        # Convert ensemble_members to array and get unique values
        ens_array = np.asarray(ens_mems)
        if ens_array.ndim == 0:
            # Scalar: interpret as count
            self.ens_mems = np.arange(int(ens_array.item()))
        else:
            # Array: use unique values
            self.ens_mems = np.unique(ens_array)

        # Store the recreate flag
        self.recreate = recreate

        # Open reference zarr as xarray Dataset to extract spatial dimensions
        # and coordinates
        self._reference_ds = xr.open_zarr(data_path)

        # Ensure the output zarr store is properly initialized
        self._ensure_zarr_store()

    def _ensure_zarr_store(self) -> None:
        r'''
        Ensure the output zarr store exists with the correct shape.

        If recreate=True, creates a new empty zarr store filled with NaN.
        If recreate=False, verifies that the existing store has the expected
        shape. If the store is missing, it will be created (same as
        recreate=True).

        Raises
        ------
        ValueError
            If recreate=False and the existing store has an unexpected shape.
        '''
        store_path_obj = Path(self.store_path)

        if self.recreate:
            # Create a new zarr store with full dimensions initialized to NaN
            self._create_empty_zarr()
        else:
            # Verify existing store has the correct shape.
            # If the store is missing, create it (same as recreate=True).
            if not store_path_obj.exists():
                main_logger.info(
                    "Output zarr store does not exist; creating new store "
                    "even though recreate=False was specified"
                )
                self._create_empty_zarr()
                return

            # Open and verify shape
            try:
                output_ds = xr.open_zarr(
                    str(self.store_path), consolidated=False
                )
                self._verify_store_shape(output_ds)
            except Exception as e:
                raise ValueError(
                    f"Failed to verify output zarr store at "
                    f"{self.store_path}: {e}"
                )

    def _create_empty_zarr(self) -> None:
        r'''
        Create an empty zarr store with the full shape dimensions.

        The store is initialized with NaN values to indicate unwritten regions.
        Uses xarray for dimension and coordinate inference from reference
        store.
        '''
        main_logger.info(f"Creating empty zarr store at {self.store_path}")

        spatial_dims = [
            dim for dim in self._reference_ds.dims
            if dim not in ['time', 'ensemble']
        ]

        # Extract spatial coordinates from reference Dataset
        # Use .values to strip zarr encoding metadata, which would
        # otherwise cause VLenUTF8 encoding errors for string coords
        coords = {}
        for dim in spatial_dims:
            if dim in self._reference_ds.coords:
                coords[dim] = self._reference_ds.coords[dim].values

        # Add forecast-specific coordinates
        coords['init_time'] = self.init_times
        coords['lead_time'] = self.lead_times
        coords['ensemble'] = self.ens_mems

        # Build data variables with NaN fill
        data_vars = {}
        for var in self.state_variables:
            ref_var = self._reference_ds[var]
            ref_valid_dims = [
                k for k, d in enumerate(ref_var.dims)
                if d in spatial_dims
            ]
            ref_dims = [ref_var.dims[k] for k in ref_valid_dims]
            ref_shape = [ref_var.shape[k] for k in ref_valid_dims]
            ref_dtype = ref_var.dtype

            # Build shape: (init_time, lead_time, ensemble, *spatial)
            shape = (
                len(self.init_times),
                len(self.lead_times),
                len(self.ens_mems),
                *ref_shape
            )
            data_vars[var] = (
                ("init_time", "lead_time", "ensemble", *ref_dims),
                np.full(shape, np.nan, dtype=ref_dtype)
            )

        # Create xarray Dataset and write to zarr with consolidated metadata
        ds = xr.Dataset(data_vars, coords=coords)
        ds.to_zarr(self.store_path, mode='w', consolidated=True)

        # Explicitly consolidate metadata for clarity
        zarr.consolidate_metadata(self.store_path)

        main_logger.info(
            f"Empty zarr store created with shape: "
            f"(init_time={len(self.init_times)}, "
            f"lead_time={len(self.lead_times)}, "
            f"ensemble={len(self.ens_mems)}, spatial_dims={ref_shape})"
        )

    def _verify_store_shape(self, output_ds: xr.Dataset) -> None:
        '''
        Verify that the output zarr store has the expected shape.

        Parameters
        ----------
        output_ds : xr.Dataset
            The output xarray Dataset to verify.

        Raises
        ------
        ValueError
            If any dimension size does not match the expected values.
        '''
        # Check that first variable exists and has expected shape
        var_name = self.state_variables[0]
        if var_name not in output_ds:
            raise ValueError(
                f"State variable '{var_name}' not found in output store"
            )

        var_data = output_ds[var_name]
        expected_dims = {
            'init_time': len(self.init_times),
            'lead_time': len(self.lead_times),
            'ensemble': len(self.ens_mems)
        }

        for dim_name, expected_len in expected_dims.items():
            if dim_name not in var_data.dims:
                raise ValueError(
                    f"Dimension '{dim_name}' not found in variable '{var_name}'"
                )
            actual_len = var_data.sizes[dim_name]
            if actual_len != expected_len:
                raise ValueError(
                    f"Dimension mismatch for '{dim_name}': "
                    f"expected {expected_len}, got {actual_len}"
                )

        main_logger.info(
            f"Verified output zarr store shape: "
            f"init_time={expected_dims['init_time']}, "
            f"lead_time={expected_dims['lead_time']}, "
            f"ensemble={expected_dims['ensemble']}"
        )

    def write(
            self,
            predictions: Dict[str, np.ndarray],
            init_times: pd.DatetimeIndex,
            ens_mems: ArrayLike,
            lead_times: pd.TimedeltaIndex
    ) -> None:
        r'''
        Write the forecast trajectories into the zarr store at the specified
        regions.

        The predictions array should have shape (batch, lead_time, ...) where
        batch corresponds to the batch elements being written. The batch
        dimension is mapped to (init_time, ensemble) coordinates via the
        init_times, lead_times, and ens_mems parameters.

        Parameters
        ----------
        predictions : Dict[str, np.ndarray]
            Dictionary mapping variable names to prediction arrays with shape
            (batch, lead_time, ...). The latter dimensions must match the
            spatial dimensions of the variables in the zarr store.
        init_times : pd.DatetimeIndex
            The initialization times for each batch element. Length must match
            the batch dimension of predictions.
        ens_mems : ArrayLike
            The ensemble member indices for each batch element. Length must
            match the batch dimension of predictions.
        lead_times : pd.TimedeltaIndex
            The lead times for the forecast trajectory. Length must match the
            lead_time dimension of predictions.
        '''
        main_logger.info(
            f"Writing predictions to zarr store at {self.store_path} "
            f"for {len(init_times)} init times"
        )

        # Convert inputs to proper format
        init_times = pd.DatetimeIndex(init_times)
        ens_mems = np.asarray(ens_mems)
        lead_times = pd.TimedeltaIndex(lead_times)

        # Find indices in the stored coordinate arrays
        init_indices = np.array([
            np.where(self.init_times == t)[0][0] for t in init_times
        ])
        lead_indices = np.array([
            np.where(self.lead_times == t)[0][0] for t in lead_times
        ])
        ens_indices = np.array([
            np.where(self.ens_mems == e)[0][0] for e in ens_mems
        ])

        # Open the output store for writing
        output_zarr = zarr.open_group(str(self.store_path), mode='r+')

        # Write each variable
        for var in self.state_variables:
            if var not in predictions:
                main_logger.warning(
                    f"Variable '{var}' not found in predictions, skipping"
                )
                continue

            pred_data = predictions[var]  # Shape: (batch, lead_time, ...)
            batch_size = pred_data.shape[0]
            n_lead = pred_data.shape[1]

            if batch_size != len(init_times):
                raise ValueError(
                    f"Batch size mismatch for '{var}': "
                    f"predictions has batch={batch_size} but "
                    f"init_times has length {len(init_times)}"
                )
            if n_lead != len(lead_times):
                raise ValueError(
                    f"Lead time mismatch for '{var}': "
                    f"predictions has lead_time={n_lead} but "
                    f"lead_times has length {len(lead_times)}"
                )

            var_zarr = output_zarr[var]

            # Write batch elements one at a time to handle potentially
            # different ensemble member indices
            for batch_idx in range(batch_size):
                init_idx = init_indices[batch_idx]
                ens_idx = ens_indices[batch_idx]

                # Extract data for this batch element
                batch_data = pred_data[batch_idx]  # Shape: (lead_time, ...)

                # Write directly using zarr region parameter
                # Region: (init, lead, ens, ...)
                # lead_indices are contiguous chunks from ForecastConfig
                region = (
                    slice(init_idx, init_idx + 1),
                    slice(lead_indices[0], lead_indices[-1] + 1),
                    slice(ens_idx, ens_idx + 1),
                    *tuple(slice(None) for _ in range(len(batch_data.shape)-1))
                )

                # Reshape data for assignment (add init and ens dimensions)
                write_data = batch_data[np.newaxis, :, np.newaxis, ...]

                var_zarr[region] = write_data
