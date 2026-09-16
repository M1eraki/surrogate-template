"""Compatibility helpers backed by Flow's forecast store builder."""

from typing import Iterable

import pandas as pd
from numpy.typing import ArrayLike

from flow_core.inference import (
    validate_auxiliary,
    validate_checkpoint,
    validate_dask_addresses,
    validate_forcing,
    validate_initial_conditions,
    validate_restart_config,
)
from flow_forecast.forecast.validation import ForecastStoreBuilder


def _builder(
    *,
    data_path: str,
    state_variables: Iterable[str],
    store_path: str,
    init_times: pd.DatetimeIndex,
    lead_times: pd.TimedeltaIndex,
    ens_mems: ArrayLike,
    n_store_freq: int = 1,
) -> ForecastStoreBuilder:
    return ForecastStoreBuilder(
        data_path=data_path,
        state_variables=state_variables,
        store_path=store_path,
        init_times=init_times,
        lead_times=lead_times,
        ens_mems=ens_mems,
        n_store_freq=n_store_freq,
    )


def create_output_store(
    data_path: str,
    state_variables: Iterable[str],
    store_path: str,
    init_times: pd.DatetimeIndex,
    lead_times: pd.TimedeltaIndex,
    ens_mems: ArrayLike,
    n_store_freq: int,
    recreate: bool = True,
) -> None:
    r'''Create the historical forecast store through Flow's builder.'''
    _builder(
        data_path=data_path,
        state_variables=state_variables,
        store_path=store_path,
        init_times=init_times,
        lead_times=lead_times,
        ens_mems=ens_mems,
        n_store_freq=n_store_freq,
    ).create_store(recreate=recreate)


def validate_output_store(
    store_path: str,
    state_variables: Iterable[str],
    init_times: pd.DatetimeIndex,
    lead_times: pd.TimedeltaIndex,
    ens_mems: ArrayLike,
) -> None:
    r'''Validate the historical forecast store through Flow's builder.'''
    _builder(
        data_path=store_path,
        state_variables=state_variables,
        store_path=store_path,
        init_times=init_times,
        lead_times=lead_times,
        ens_mems=ens_mems,
    ).validate_store()


__all__ = [
    "ForecastStoreBuilder",
    "create_output_store",
    "validate_auxiliary",
    "validate_checkpoint",
    "validate_dask_addresses",
    "validate_forcing",
    "validate_initial_conditions",
    "validate_output_store",
    "validate_restart_config",
]
