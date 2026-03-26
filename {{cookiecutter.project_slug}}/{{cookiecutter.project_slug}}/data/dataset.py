#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: {{cookiecutter.author_name}}, {{cookiecutter.author_email}}
#
#    Copyright (C) {{cookiecutter.project_year}}  {{cookiecutter.author_name}}

# System modules
import logging
from typing import Dict, Iterable, Optional, List

# External modules
from torch.utils.data import Dataset

import numpy as np
import xarray as xr
import zarr

# Internal modules


main_logger = logging.getLogger(__name__)


__all__ = [
    "TrainDataset",
]


class TrainDataset(Dataset):
    r'''
    Dataset class for training using zarr datasets. Samples include both input
    and output time steps for state and forcing variables. The auxiliary data
    (e.g. mesh or land-sea mask) can be loaded from an auxiliary netCDF dataset
    and added to the batch.
    '''
    def __init__(
            self,
            data_path: str,
            state_variables: Iterable[str],
            forcing_variables: Optional[Iterable[str]] = None,
            auxiliary_path: Optional[str] = None,
            auxiliary_variables: Optional[Iterable[str]] = None,
            n_steps: int = 2,
            n_step_size: int = 1,
    ) -> None:
        r'''
        Initialize the TrainDataset.

        Parameters
        ----------
        data_path : str
            Path to the zarr dataset.
        state_variables : Iterable[str]
            List of state variable names to include in the samples.
        forcing_variables : Iterable[str], optional
            List of forcing variable names to include in the samples.
            If ``None``, no forcing variables are included.
        auxiliary_path : str, optional
            Path to an auxiliary netCDF dataset containing static variables
            (e.g. mesh, land-sea mask). If ``None``, no auxiliary data is
            included.
        auxiliary_variables : Iterable[str], optional
            List of variable names to retrieve from the auxiliary dataset.
            Only used if ``auxiliary_path`` is not ``None``.
        n_steps : int, optional
            Number of time steps to include in each sample (default is 2).
        n_step_size : int, optional
            Step size between time steps (default is 1).

        Raises
        ------
        ValueError
            If any of the specified state or forcing variables are not found in
            the dataset, if any of the specified auxiliary variables are not
            found in the auxiliary dataset, or if an auxiliary dataset's
            ensemble size does not match the main dataset's ensemble size.
        '''
        self._dataset: zarr.Group
        self._auxiliary_dataset: Optional[xr.Dataset] = None

        self.n_times: int
        self.n_ensemble: int = 1
        self.use_ensemble: bool = False

        self.data_path = data_path
        self.state_variables = list(state_variables)
        self.forcing_variables = (
            list(forcing_variables)
            if forcing_variables is not None
            else []
        )
        self.auxiliary_path = auxiliary_path
        self.auxiliary_variables = (
            list(auxiliary_variables)
            if auxiliary_variables is not None
            else []
        )
        self.n_steps = n_steps
        self.n_step_size = n_step_size
        self._step_shift = (self.n_steps - 1) * self.n_step_size

        self._load_dataset()
        self._load_auxiliary_dataset()

    def _load_dataset(self) -> None:
        r'''
        Open zarr metadata, infer dimensions and validate requested
        variables, then open the dataset group for reading.

        Raises
        ------
        ValueError
            If required variables are missing or if inferred dimensions are
            inconsistent (for example, if the dataset is too short).
        '''
        with xr.open_zarr(
            self.data_path, consolidated=True,
            decode_times=False, decode_cf=False, decode_coords=False,
        ) as meta_dataset:
            self._infer_dataset_dimensions(meta_dataset)
            self._check_variables_in_dataset(
                meta_dataset,
                self.variables,
                dimensions=(
                    ["time", "ensemble"] if self.use_ensemble else ["time"]
                ),
            )
        self._dataset: zarr.Group = zarr.open_group(self.data_path, mode='r')

    def _infer_dataset_dimensions(self, dataset: xr.Dataset) -> None:
        r'''
        Infer and store dataset-level dimensions used by the dataset.

        Parameters
        ----------
        dataset : xr.Dataset
            xarray Dataset opened for metadata inspection.

        Raises
        ------
        ValueError
            If the dataset contains fewer time steps than required to
            construct a sample given ``n_steps`` and ``n_step_size``.
        '''
        self.n_times = int(dataset["time"].shape[0])
        if self.n_times < self._step_shift + 1:
            raise ValueError(
                f"Dataset has only {self.n_times} time steps, but "
                f"n_steps={self.n_steps} and "
                f"n_step_size={self.n_step_size} require at least "
                f"{self._step_shift + 1} steps to construct a sample"
            )
        if "ensemble" in dataset.dims:
            self.use_ensemble = True
            self.n_ensemble = int(dataset["ensemble"].shape[0])

    def _load_auxiliary_dataset(self) -> None:
        r'''
        Load auxiliary/static variables from a netCDF dataset if provided.

        The auxiliary dataset is subset to ``auxiliary_variables`` and loaded
        into memory. If the auxiliary dataset contains an ``ensemble``
        dimension, its size is validated against the main dataset's ensemble
        size when ensembles are in use.

        Raises
        ------
        ValueError
            If the auxiliary dataset's ensemble size does not match the main
            dataset's ensemble size, or if required auxiliary variables are
            missing.
        '''
        if self.auxiliary_path is not None and self.auxiliary_variables:
            auxiliary_dataset: xr.Dataset = xr.open_dataset(
                self.auxiliary_path, engine="netcdf4"
            )
            if "ensemble" in auxiliary_dataset.dims and self.use_ensemble:
                n_aux_ens = len(auxiliary_dataset["ensemble"])
                if n_aux_ens != self.n_ensemble:
                    raise ValueError(
                        f"Auxiliary dataset has ensemble size {n_aux_ens}, "
                        f"but expected {self.n_ensemble} from the dataset"
                    )
            self._check_variables_in_dataset(
                auxiliary_dataset,
                self.auxiliary_variables,
                dimensions=(
                    ["ensemble"] if "ensemble" in auxiliary_dataset.dims
                    else []
                ),
            )
            self._auxiliary_dataset = (
                auxiliary_dataset[self.auxiliary_variables]
            )
            self._auxiliary_dataset.load()
        elif self.auxiliary_path is not None:
            main_logger.warning(
                "Auxiliary path provided but no auxiliary variables "
                "specified. No auxiliary data will be included in "
                "the samples."
            )
        elif self.auxiliary_variables:
            main_logger.warning(
                "Auxiliary variables specified but no auxiliary path "
                "provided. No auxiliary data will be included in "
                "the samples."
            )
        else:
            main_logger.info(
                "No auxiliary data will be included in the samples."
            )

    def _check_variables_in_dataset(
            self,
            dataset: xr.Dataset,
            variables: List[str],
            dimensions: List[str]
    ) -> None:
        r'''
        Verify that the given variables exist in ``dataset`` and that their
        leading dimensions match ``dimensions``.

        Parameters
        ----------
        dataset : xr.Dataset
            Dataset to check for the presence of variables.
        variables : List[str]
            Variable names to verify.
        dimensions : List[str]
            Expected leading dimensions for each variable 
            (e.g. ["time", "ensemble"]).

        Raises
        ------
        ValueError
            If a variable is missing or if its leading dimensions do not match
            the expected ones.
        '''
        for var in variables:
            if var not in dataset:
                raise ValueError(f"Variable '{var}' not found in dataset")
            var_dims = dataset[var].dims
            if var_dims[:len(dimensions)] != tuple(dimensions):
                raise ValueError(
                    f"Variable '{var}' has dimensions {var_dims}, but "
                    f"expected leading dimensions {dimensions}"
                )

    @property
    def variables(self) -> List[str]:
        r'''
        List of variable names included in the samples.

        Returns
        -------
        List[str]
            List of variable names.
        '''
        return self.state_variables + self.forcing_variables

    def __len__(self) -> int:
        r'''
        Total number of samples, determined by the time axis length,
        the ``n_steps`` and ``n_step_size`` constructor parameters, and the
        number of ensemble members when an ensemble dimension is present.

        Returns
        -------
        int
            Total number of samples in the dataset.
        '''
        curr_len = self.n_times - self._step_shift
        curr_len = curr_len * self.n_ensemble
        return curr_len

    def _get_var(
            self,
            var_name: str,
            time_idx: int,
            ens_idx: int = 0,
    ) -> np.ndarray:
        r'''
        Retrieve samples for a specific variable at given time indices.

        Parameters
        ----------
        var_name : str
            Name of the variable to retrieve.
        time_idx : int
            Starting time index for the samples.
        ens_idx : int, optional
            Index of the ensemble member to retrieve (default is 0).
            Slicing by ensemble is only applied when an ensemble dimension was
            detected in the dataset.

        Returns
        -------
        np.ndarray
            Retrieved variable samples with shape ``(n_steps, *spatial_dims)``.
        '''
        time_indices = slice(
            time_idx,
            time_idx + self.n_steps * self.n_step_size,
            self.n_step_size,
        )
        var_data: zarr.Array = self._dataset[var_name]
        if self.use_ensemble:
            return var_data[time_indices, ens_idx, ...]
        else:
            return var_data[time_indices, ...]

    def _get_data_sample(
            self,
            time_idx: int,
            ens_idx: int = 0,
    ) -> Dict[str, np.ndarray]:
        r'''
        Retrieve a mapping of variable names to their sampled arrays for a
        given starting time index and ensemble index.

        Parameters
        ----------
        time_idx : int
            Starting time index for the sample.
        ens_idx : int, optional
            Ensemble member index to retrieve (default is 0).

        Returns
        -------
        Dict[str, np.ndarray]
            Mapping from variable name to ndarray shaped ``(n_steps, ...)``.
        '''
        sample = {}
        for var in self.variables:
            sample[var] = self._get_var(
                var, time_idx, ens_idx=ens_idx,
            )
        return sample

    def _get_auxiliary_sample(self, ens_idx: int = 0) -> Dict[str, np.ndarray]:
        r'''
        Retrieve auxiliary/static variables for a given ensemble member.

        Parameters
        ----------
        ens_idx : int, optional
            Ensemble member index to retrieve (default is 0).

        Returns
        -------
        Dict[str, np.ndarray]
            Mapping from auxiliary variable name to ndarray. Returns an empty
            dictionary if no auxiliary dataset or variables are configured.
        '''
        sample = {}
        if self._auxiliary_dataset is None or not self.auxiliary_variables:
            return sample
        for var in self.auxiliary_variables:
            var_data = self._auxiliary_dataset[var]
            if self.use_ensemble and "ensemble" in var_data.dims:
                sample[var] = var_data[ens_idx].values
            else:
                sample[var] = var_data.values
        return sample

    def _get_time_value(self, time_idx: int) -> np.ndarray:
        r'''
        Retrieve the raw (CF-encoded) time value at a given time index.

        Parameters
        ----------
        time_idx : int
            Time index to retrieve the time value for.

        Returns
        -------
        np.ndarray
            Raw time value at the specified time index.
        '''
        return self._dataset["time"][time_idx + self._step_shift]

    def __getitem__(
            self, idx: int
    ) -> Dict[str, np.ndarray]:
        r'''
        Retrieve a sample consisting of state and forcing variables.

        The returned dictionary also contains a ``"time"`` key with the
        raw (CF-encoded) time value at the last input time step.

        When an ensemble dimension is present, ``idx`` is decomposed as:
        ``time_idx = idx // n_ensemble`` and
        ``ensemble_idx = idx % n_ensemble``.

        Parameters
        ----------
        idx : int
            Index of the sample to retrieve.

        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary with one entry per variable plus ``"time"``.
        '''
        time_idx = idx // self.n_ensemble
        ens_idx = idx % self.n_ensemble

        sample = self._get_data_sample(time_idx, ens_idx)
        sample["time"] = self._get_time_value(time_idx)
        sample.update(self._get_auxiliary_sample(ens_idx))
        return sample
