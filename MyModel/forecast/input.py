#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

# System modules
import logging
import re
from typing import Dict, Iterable, Optional

# External modules
import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import ArrayLike

try:
    import cftime
except ImportError:  # pragma: no cover
    cftime = None

# Internal modules


main_logger = logging.getLogger(__name__)


__all__ = [
    "InputReader",
    "dataset_to_numpy_dict",
]


_TIME_UNIT_RE = re.compile(
    r"^(?P<unit>\w+)\s+since\s+(?P<origin>.+)$"
)
_TIME_UNITS = {
    "second": "s",
    "seconds": "s",
    "sec": "s",
    "secs": "s",
    "minute": "m",
    "minutes": "m",
    "min": "m",
    "mins": "m",
    "hour": "h",
    "hours": "h",
    "hr": "h",
    "hrs": "h",
    "day": "D",
    "days": "D",
}
_PANDAS_CALENDARS = {
    "standard",
    "gregorian",
    "proleptic_gregorian",
}


def dataset_to_numpy_dict(
        ds: xr.Dataset,
) -> Dict[str, np.ndarray]:
    r'''
    Convert an in-memory xr.Dataset to a dict of arrays.

    Parameters
    ----------
    ds : xr.Dataset
        In-memory Dataset (already computed).

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary mapping variable names to numpy arrays.
    '''
    return {
        var: ds[var].values for var in ds.data_vars
    }


class InputReader(object):
    r'''
    Read initial conditions, forcings, and auxiliary data.

    Opens the state dataset (and optionally separate
    forcing/auxiliary datasets) at construction time and
    provides methods for loading batches of data indexed by
    initialization time and ensemble member.

    Parameters
    ----------
    data_path : str
        Path to the primary zarr store containing state
        variables.
    state_variables : Iterable[str]
        Names of the state variables to load.
    forcing_path : str or None, optional
        Path to a separate zarr store for forcings. If
        ``None``, forcings are loaded from the primary
        store. Default is ``None``.
    forcing_variables : Iterable[str] or None, optional
        Names of the forcing variables. Set to ``None`` to
        disable forcing loading. Default is ``None``.
    auxiliary_path : str or None, optional
        Path to a netCDF file for auxiliary data. Auxiliary
        loading is disabled when ``None``.
        Default is ``None``.
    auxiliary_variables : Iterable[str] or None, optional
        Names of the auxiliary variables. Set to ``None``
        to disable auxiliary loading. Default is ``None``.
    n_in_steps : int, optional
        Number of input time steps to load for initial
        conditions and forcing history. Default is ``1``.
    step_freq : str or None, optional
        Frequency string (e.g. ``"6h"``) for spacing
        between input steps. Required when
        ``n_in_steps > 1``. Default is ``None``.
    time_variable : str or None, optional
        Name of an auto-generated forcing variable
        containing the per-step forecast time. When set,
        forcings are considered enabled even if
        ``forcing_variables`` is ``None``. Default is
        ``None``.
    time_units : str or None, optional
        CF-style time units used when encoding decoded time
        coordinates back to numeric values. Required when
        ``time_variable`` is set and forecast inputs expose
        decoded datetimes. Default is ``None``.
    time_calendar : str or None, optional
        Calendar name used together with ``time_units`` for
        encoding forecast-step times. Default is ``None``.
    '''
    def __init__(
            self,
            data_path: str,
            state_variables: Iterable[str],
            forcing_path: Optional[str] = None,
            forcing_variables: Optional[
                Iterable[str]
            ] = None,
            auxiliary_path: Optional[str] = None,
            auxiliary_variables: Optional[
                Iterable[str]
            ] = None,
            n_in_steps: int = 1,
            step_freq: Optional[str] = None,
            time_variable: Optional[str] = None,
            time_units: Optional[str] = None,
            time_calendar: Optional[str] = None,
    ) -> None:
        self._state_dataset: xr.Dataset
        self._forcing_dataset: Optional[
            xr.Dataset
        ] = None
        self._auxiliary_dataset: Optional[
            xr.Dataset
        ] = None
        self.data_path = data_path
        self.state_variables = state_variables
        self.forcing_path = forcing_path
        self.forcing_variables = forcing_variables
        self.auxiliary_path = auxiliary_path
        self.auxiliary_variables = auxiliary_variables
        self.n_in_steps = n_in_steps
        self.step_freq = step_freq
        self.time_variable = time_variable
        self.time_units = time_units
        self.time_calendar = time_calendar
        self._open_datasets()

    @property
    def use_auxiliary(self) -> bool:
        r'''Return True if auxiliary data is configured.'''
        return self._auxiliary_dataset is not None

    @property
    def use_forcings(self) -> bool:
        r'''Return True if forcing data is configured.'''
        return (
            self._forcing_dataset is not None
            or self.time_variable is not None
        )

    def _encode_time_coord(
            self,
            time_coord: xr.DataArray,
    ) -> np.ndarray:
        r'''
        Encode a decoded forecast time coordinate to numeric values.

        Parameters
        ----------
        time_coord : xr.DataArray
            Time coordinate with dims typically
            ``("batch", "time_step")``.

        Returns
        -------
        np.ndarray
            Numeric time values with the same shape as
            ``time_coord``.
        '''
        values = np.asarray(time_coord.values)
        if np.issubdtype(values.dtype, np.number):
            return values
        if self.time_units is None:
            raise ValueError(
                "time_units must be provided when "
                "time_variable is enabled and forecast "
                "times are decoded datetimes."
            )

        calendar = (
            "standard" if self.time_calendar is None
            else str(self.time_calendar)
        )
        flat = values.reshape(-1)
        if flat.size == 0:
            return values.astype(np.float64)

        if cftime is not None:
            try:
                encoded = cftime.date2num(
                    flat.tolist(),
                    units=self.time_units,
                    calendar=calendar,
                )
                return np.asarray(
                    encoded, dtype=np.float64,
                ).reshape(values.shape)
            except Exception:  # pragma: no cover
                pass

        if calendar not in _PANDAS_CALENDARS:
            raise ValueError(
                "Encoding forecast times for calendar "
                f"'{calendar}' requires cftime."
            )
        match = _TIME_UNIT_RE.match(
            self.time_units.strip()
        )
        if match is None:
            raise ValueError(
                f"Unsupported CF time units: "
                f"{self.time_units}"
            )
        unit = match.group("unit").lower()
        if unit not in _TIME_UNITS:
            raise ValueError(
                f"Unsupported CF time unit '{unit}' in "
                f"{self.time_units}."
            )
        origin = pd.Timestamp(match.group("origin").strip())
        timestamps = pd.to_datetime(flat)
        delta = timestamps - origin
        scale = pd.to_timedelta(1, unit=_TIME_UNITS[unit])
        encoded = (
            delta / scale
        ).to_numpy(dtype=np.float64)
        return encoded.reshape(values.shape)

    def _attach_time_variable(
            self,
            ds: xr.Dataset,
    ) -> xr.Dataset:
        r'''
        Materialize the selected forecast times as a data variable.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset with a ``time`` coordinate on
            ``("batch", "time_step")``.

        Returns
        -------
        xr.Dataset
            Dataset containing ``self.time_variable`` as a
            regular data variable.
        '''
        if self.time_variable is None or "time" not in ds.coords:
            return ds

        encoded = self._encode_time_coord(ds.coords["time"])
        time_var = xr.DataArray(
            encoded,
            dims=ds.coords["time"].dims,
            attrs=ds.coords["time"].attrs,
        )
        temp_name = "__generated_time__"
        ds = ds.assign({temp_name: time_var})
        ds = self._drop_time_coord(ds)
        return ds.rename({temp_name: self.time_variable})

    def _open_optional_dataset(
            self,
            variables: Optional[list],
            path: Optional[str],
            default_dataset: Optional[xr.Dataset]
    ) -> Optional[xr.Dataset]:
        r'''
        Open a dataset for optional variables.

        Parameters
        ----------
        variables : list of str or None
            Variable names to select. Returns ``None``
            when empty or ``None``.
        path : str or None
            Path to a zarr store to open. When ``None``,
            uses *default_dataset* instead.
        default_dataset : xr.Dataset or None
            Fallback dataset used when *path* is ``None``.

        Returns
        -------
        xr.Dataset or None
            Resulting dataset, or ``None`` if *variables*
            is empty.
        '''
        if not variables:
            return None
        if path is not None:
            ds = xr.open_zarr(path, chunks="auto")
        else:
            ds = default_dataset
        ds = ds[list(variables)]
        if "ensemble" not in ds.dims:
            ds = ds.expand_dims(ensemble=[0])
        return ds

    def _open_auxiliary_dataset(
            self,
    ) -> Optional[xr.Dataset]:
        r'''
        Open the auxiliary dataset when fully configured.

        Auxiliary loading is enabled only when both
        ``self.auxiliary_variables`` and
        ``self.auxiliary_path`` are set. The auxiliary
        source is expected to be a netCDF file.

        Returns
        -------
        xr.Dataset or None
            Loaded auxiliary dataset, or ``None`` when
            auxiliary loading is disabled.

        Raises
        ------
        ValueError
            If one of the requested auxiliary variables
            is missing.
        '''
        if not self.auxiliary_variables:
            return None
        if self.auxiliary_path is None:
            main_logger.warning(
                "Auxiliary variables specified but no "
                "auxiliary path provided. Auxiliary "
                "loading is disabled."
            )
            return None

        dataset = xr.open_dataset(
            self.auxiliary_path, chunks="auto",
        )
        dataset = dataset[list(self.auxiliary_variables)]
        if "ensemble" not in dataset.dims:
            dataset = dataset.expand_dims(ensemble=[0])
        return dataset

    def _open_datasets(self) -> None:
        r'''Open all configured datasets with chunking.'''
        dataset = forcing_dataset = xr.open_zarr(
            self.data_path, chunks="auto",
        )

        self._state_dataset = dataset[
            list(self.state_variables)
        ]
        if "ensemble" not in self._state_dataset.dims:
            self._state_dataset = (
                self._state_dataset.expand_dims(
                    ensemble=[0]
                )
            )

        self._forcing_dataset = (
            self._open_optional_dataset(
                variables=self.forcing_variables,
                path=self.forcing_path,
                default_dataset=forcing_dataset,
            )
        )

        self._auxiliary_dataset = (
            self._open_auxiliary_dataset()
        )

    def _build_time_indexer(
            self,
            init_times: pd.DatetimeIndex,
            lead_times: Optional[
                pd.TimedeltaIndex
            ] = None,
    ) -> xr.DataArray:
        r'''
        Build a batch-first time indexer for selection.

        Parameters
        ----------
        init_times : pd.DatetimeIndex
            Initial times defining the end of each input
            window.
        lead_times : pd.TimedeltaIndex or None, optional
            Lead times to append after the historical
            input window. Default is ``None``.

        Returns
        -------
        xr.DataArray
            Two-dimensional time indexer with dimensions
            ``("batch", "time_step")``.

        Raises
        ------
        ValueError
            If ``n_in_steps > 1`` and ``step_freq`` is
            not configured.
        '''
        n_lead_times = (
            0 if lead_times is None else len(lead_times)
        )
        total_steps = self.n_in_steps + n_lead_times
        time_array = np.empty(
            (len(init_times), total_steps),
            dtype="datetime64[ns]",
        )

        step_delta = pd.Timedelta(0)
        if self.n_in_steps > 1:
            if self.step_freq is None:
                raise ValueError(
                    "step_freq must be set when "
                    "n_in_steps > 1"
                )
            step_delta = pd.Timedelta(self.step_freq)

        for step_index in range(self.n_in_steps):
            offset = (
                (self.n_in_steps - 1 - step_index)
                * step_delta
            )
            time_array[:, step_index] = (
                init_times - offset
            ).values

        if lead_times is not None:
            for lead_index, lead_time in enumerate(
                lead_times
            ):
                time_array[
                    :, self.n_in_steps + lead_index
                ] = (init_times + lead_time).values

        return xr.DataArray(
            time_array,
            dims=["batch", "time_step"],
        )

    def _build_ensemble_indexer(
            self,
            dataset: xr.Dataset,
            ens_mems: ArrayLike,
    ) -> xr.DataArray:
        r'''
        Build an ensemble indexer for vectorised selection.

        Parameters
        ----------
        dataset : xr.Dataset
            Dataset with an ``ensemble`` dimension.
        ens_mems : ArrayLike
            Ensemble member indices to select.

        Returns
        -------
        xr.DataArray
            One-dimensional indexer with dim ``"batch"``.
        '''
        n_ens = len(dataset["ensemble"])
        ens_mems = np.asarray(ens_mems) % n_ens
        return xr.DataArray(ens_mems, dims="batch")

    @staticmethod
    def _drop_time_coord(
            ds: xr.Dataset,
    ) -> xr.Dataset:
        r'''
        Drop the ``time`` coordinate if present.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset potentially containing a ``time``
            coordinate.

        Returns
        -------
        xr.Dataset
            Dataset without a ``time`` coordinate.
        '''
        if "time" in ds.coords:  # pragma: no branch
            ds = ds.drop_vars("time")
        return ds

    def load_states(
            self,
            init_times: pd.DatetimeIndex,
            ens_mems: ArrayLike,
    ) -> xr.Dataset:
        r'''
        Load lazy initial conditions as xr.Dataset.

        Parameters
        ----------
        init_times : pd.DatetimeIndex
            The initial times for which to load data.
        ens_mems : ArrayLike
            The ensemble member indices to load.

        Returns
        -------
        xr.Dataset
            Lazy dask-backed Dataset with dims
            ``(batch, time_step, ...)``.
        '''
        time_indexer = self._build_time_indexer(
            init_times,
        )
        ens_indexer = self._build_ensemble_indexer(
            self._state_dataset, ens_mems,
        )

        ds = self._state_dataset.sel(
            time=time_indexer, method="nearest",
        ).isel(
            ensemble=ens_indexer,
        ).transpose(
            "batch", "time_step", ...,
        )
        return self._drop_time_coord(ds)

    def load_auxiliary(
            self,
            ens_mems: ArrayLike,
    ) -> xr.Dataset:
        r'''
        Load lazy auxiliary data as xr.Dataset.

        Parameters
        ----------
        ens_mems : ArrayLike
            The ensemble member indices to load.

        Returns
        -------
        xr.Dataset
            Lazy dask-backed Dataset with dims
            ``(batch, ...)``.
        '''
        if (
            self._auxiliary_dataset is None
            or self.auxiliary_variables is None
        ):
            raise ValueError(
                "No auxiliary dataset configured "
                "for loading"
            )

        ens_indexer = self._build_ensemble_indexer(
            self._auxiliary_dataset, ens_mems,
        )

        ds = self._auxiliary_dataset.isel(
            ensemble=ens_indexer,
        ).transpose(
            "batch", ...,
        )
        return ds

    def load_forcings(
            self,
            init_times: pd.DatetimeIndex,
            ens_mems: ArrayLike,
            lead_times: pd.TimedeltaIndex,
    ) -> xr.Dataset:
        r'''
        Load lazy forcings as xr.Dataset.

        Parameters
        ----------
        init_times : pd.DatetimeIndex
            The initial times for which to load data.
        ens_mems : ArrayLike
            The ensemble member indices to load.
        lead_times : pd.TimedeltaIndex
            The lead times for which to load data.

        Returns
        -------
        xr.Dataset
            Lazy dask-backed Dataset with dims
            ``(batch, time_step, ...)``.
        '''
        if (
            self._forcing_dataset is None
            and self.time_variable is None
        ):
            raise ValueError(
                "No forcing dataset configured "
                "for loading"
            )

        source_dataset = (
            self._forcing_dataset
            if self._forcing_dataset is not None
            else self._state_dataset
        )

        time_indexer = self._build_time_indexer(
            init_times=init_times,
            lead_times=lead_times,
        )
        ens_indexer = self._build_ensemble_indexer(
            source_dataset, ens_mems,
        )

        ds = source_dataset.sel(
            time=time_indexer, method="nearest",
        ).isel(
            ensemble=ens_indexer,
        ).transpose(
            "batch", "time_step", ...,
        )
        ds = self._attach_time_variable(ds)
        if (
            self._forcing_dataset is None
            and self.forcing_variables is None
            and self.time_variable is not None
        ):
            ds = ds[[self.time_variable]]
        return self._drop_time_coord(ds)
