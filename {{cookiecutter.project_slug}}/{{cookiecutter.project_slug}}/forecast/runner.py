#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: {{cookiecutter.author_name}}, {{cookiecutter.author_email}}
#
#    Copyright (C) {{cookiecutter.project_year}}  {{cookiecutter.author_name}}

r'''Forecast runner with futures-based orchestration.

Provides the main forecast loop with priority-based prefetching
of states, auxiliary data, and forcings via a Dask distributed
client.
'''

from __future__ import annotations

# System modules
import collections
import logging
import math
import uuid
from typing import (
    Any,
    TYPE_CHECKING,
    List,
    Optional,
    Tuple,
)

# External modules
import distributed
import numpy as np
import pandas as pd
from omegaconf import DictConfig

# Internal modules
from .config import _total_init_ens_pairs
from .input import InputReader
from .output import OutputWriter

if TYPE_CHECKING:
    from .config import ForecastConfig
    from .forecast_model import ForecastModel


main_logger = logging.getLogger(__name__)


__all__ = [
    "run_forecast",
    "run_forecast_batch",
    "initialize_io",
]


def _ensure_callable_name(
        fn: Any,
        name: str,
) -> None:
    r'''
    Ensure a callable has ``__name__`` for Dask task naming.

    Dask uses ``__name__`` to generate human-readable task keys.
    Bound methods have ``__name__`` by default, but proxies or
    wrappers may not. This helper sets the attribute when absent.

    Parameters
    ----------
    fn : Any
        Callable to check.
    name : str
        Fallback name to assign if ``__name__`` is missing.
    '''
    if not hasattr(fn, '__name__'):
        try:
            fn.__name__ = name
        except (AttributeError, TypeError):
            pass


def initialize_io(
        cfg: DictConfig,
) -> Tuple[InputReader, OutputWriter]:
    r'''
    Initialize the input reader and output writer.

    Parameters
    ----------
    cfg : DictConfig
        Configuration object containing io, init, lead time,
        and ensemble settings.

    Returns
    -------
    input_reader : InputReader
        Reader for initial conditions, auxiliary, and forcings.
    output_writer : OutputWriter
        Writer for forecast trajectories.
    '''
    input_reader = InputReader(
        data_path=cfg.io.data_path,
        state_variables=cfg.io.state_variables,
        auxiliary_path=cfg.io.auxiliary_path,
        auxiliary_variables=cfg.io.auxiliary_variables,
        forcing_path=cfg.io.forcing_path,
        forcing_variables=cfg.io.forcing_variables,
        n_in_steps=cfg.get("n_in_steps", 1),
        step_freq=cfg.get("step_freq", None),
    )
    init_times = pd.date_range(
        start=cfg.init_start,
        end=cfg.init_end,
        freq=cfg.init_freq,
    )
    lead_times = pd.timedelta_range(
        start=cfg.step_freq,
        end=cfg.lead_time,
        freq=cfg.step_freq,
    )
    ensemble_members = np.arange(cfg.ensemble_size)
    output_writer = OutputWriter(
        data_path=cfg.io.data_path,
        state_variables=cfg.io.state_variables,
        store_path=cfg.io.store_path,
        init_times=init_times,
        lead_times=lead_times,
        ens_mems=ensemble_members,
        recreate=cfg.io.recreate_store,
    )
    return input_reader, output_writer


def _count_forecast_batches(
        cfg: DictConfig,
) -> int:
    r'''
    Return the total number of forecast batches.

    Parameters
    ----------
    cfg : DictConfig
        Hydra forecast configuration.

    Returns
    -------
    int
        Number of batches.
    '''
    init_start = cfg.get("init_start")
    init_end = cfg.get("init_end")
    init_freq = cfg.get("init_freq")
    if init_start is None or init_end is None or (
        init_freq is None
    ):
        return 1
    n_total = _total_init_ens_pairs(cfg)
    batch_size = cfg.get("batch_size", 1)
    return math.ceil(n_total / batch_size)


def _submit_states_aux(
        client: distributed.Client,
        input_reader: InputReader,
        config: ForecastConfig,
        priority: int = 1,
) -> Tuple[distributed.Future, Optional[distributed.Future]]:
    r'''
    Submit states and optional auxiliary loading as futures.

    Parameters
    ----------
    client : distributed.Client
        Dask distributed client.
    input_reader : InputReader
        Input reader instance.
    config : ForecastConfig
        Forecast configuration with init_times, ens_mems.
    priority : int, optional
        Dask submission priority. Default is 1.

    Returns
    -------
    states_future : Future
        Future for loading states.
    aux_future : Future or None
        Future for loading auxiliary, or None.
    '''
    _ensure_callable_name(
        input_reader.load_states, "load_states",
    )
    states_future = client.submit(
        input_reader.load_states,
        config.init_times,
        config.ens_mems,
        priority=priority,
    )
    aux_future = None
    if input_reader.use_auxiliary:
        _ensure_callable_name(
            input_reader.load_auxiliary,
            "load_auxiliary",
        )
        aux_future = client.submit(
            input_reader.load_auxiliary,
            config.ens_mems,
            priority=priority,
        )
    return states_future, aux_future


def run_forecast(
        client: distributed.Client,
        model: ForecastModel,
        input_reader: InputReader,
        output_writer: OutputWriter,
        forecast_configs: List[ForecastConfig],
        n_prefetch_init: int = 1,
        n_prefetch_forcing: int = 3,
) -> None:
    r'''
    Run the forecast loop with prefetched states and auxiliary.

    Parameters
    ----------
    client : distributed.Client
        Dask distributed client.
    model : ForecastModel
        Forecast model for inference.
    input_reader : InputReader
        Input reader for states, auxiliary, forcings.
    output_writer : OutputWriter
        Output writer for trajectories.
    forecast_configs : iterable
        Iterable of forecast configurations.
    n_prefetch_init : int, optional
        Number of configs to prefetch ahead. Default is 1.
    n_prefetch_forcing : int, optional
        Number of forcing chunks to prefetch. Default is 3.
    '''
    configs = list(forecast_configs)
    if not configs:
        return

    all_write_futures: List[distributed.Future] = []
    pending: collections.deque = collections.deque()

    # Pre-submit states+aux for first configs
    n_pre = min(n_prefetch_init + 1, len(configs))
    for i in range(n_pre):
        pending.append(
            _submit_states_aux(
                client, input_reader, configs[i],
                priority=1,
            )
        )

    next_idx = n_pre
    for i, config in enumerate(configs):
        states_future, aux_future = pending.popleft()

        # Pre-submit next config if within window
        if next_idx < len(configs):
            pending.append(
                _submit_states_aux(
                    client, input_reader,
                    configs[next_idx],
                    priority=1,
                )
            )
            next_idx += 1

        write_futures = run_forecast_batch(
            client=client,
            model=model,
            input_reader=input_reader,
            output_writer=output_writer,
            config=config,
            states_future=states_future,
            aux_future=aux_future,
            n_prefetch_forcing=n_prefetch_forcing,
        )
        all_write_futures.extend(write_futures)

    if all_write_futures:
        distributed.wait(all_write_futures)
        client.gather(all_write_futures, errors="raise")


def _compute_forcing_args(
        config: ForecastConfig,
        chunk: pd.TimedeltaIndex,
        offset: pd.Timedelta,
) -> Tuple[pd.DatetimeIndex, pd.TimedeltaIndex]:
    r'''
    Compute shifted init times and relative lead times.

    Parameters
    ----------
    config : ForecastConfig
        Forecast configuration.
    chunk : pd.TimedeltaIndex
        Lead-time chunk for forcing.
    offset : pd.Timedelta
        Cumulative offset from previous chunks.

    Returns
    -------
    shifted_init_times : DatetimeIndex
        Init times shifted by offset.
    relative_lead_times : TimedeltaIndex
        Lead times relative to offset.
    '''
    if offset == pd.Timedelta(0):
        return config.init_times, chunk
    shifted = config.init_times + offset
    relative = chunk - offset
    return shifted, relative


def run_forecast_batch(
        client: distributed.Client,
        model: ForecastModel,
        input_reader: InputReader,
        output_writer: OutputWriter,
        config: ForecastConfig,
        states_future: distributed.Future,
        aux_future: Optional[distributed.Future] = None,
        n_prefetch_forcing: int = 3,
) -> List[distributed.Future]:
    r'''
    Run a single forecast batch over lead-time chunks.

    Parameters
    ----------
    client : distributed.Client
        Dask distributed client.
    model : ForecastModel
        Forecast model for inference.
    input_reader : InputReader
        Input reader for forcings.
    output_writer : OutputWriter
        Output writer for trajectories.
    config : ForecastConfig
        Forecast configuration for this batch.
    states_future : Future
        Future for initial states.
    aux_future : Future or None, optional
        Future for auxiliary data. Default is None.
    n_prefetch_forcing : int, optional
        Number of forcing chunks to prefetch. Default is 3.

    Returns
    -------
    list of Future
        Write futures for all chunks in this batch.
    '''
    chunks = list(config.get_leadtime_iterator())
    if not chunks:
        return []

    # Compute cumulative offsets for each chunk
    # offset[i] is the cumulative offset BEFORE chunk i
    offsets: List[pd.Timedelta] = [pd.Timedelta(0)]
    for chunk in chunks[:-1]:
        offsets.append(chunk[-1])

    # Pre-submit forcings for first chunks
    forcing_deque: collections.deque = collections.deque()
    if input_reader.use_forcings:
        _ensure_callable_name(
            input_reader.load_forcings,
            "load_forcings",
        )
        n_pre_f = min(
            max(n_prefetch_forcing, 1), len(chunks)
        )
        for j in range(n_pre_f):
            shifted, relative = _compute_forcing_args(
                config, chunks[j], offsets[j],
            )
            forcing_deque.append(
                client.submit(
                    input_reader.load_forcings,
                    shifted,
                    config.ens_mems,
                    relative,
                    priority=2,
                )
            )

    # Block on states
    states_data = states_future.result()
    model.set_state(states_data)

    # Block on auxiliary
    if aux_future is not None:
        aux_data = aux_future.result()
        model.set_auxiliary(aux_data)

    next_forcing_idx = (
        min(max(n_prefetch_forcing, 1), len(chunks))
        if input_reader.use_forcings
        else len(chunks)
    )

    write_futures: List[distributed.Future] = []
    for i, chunk in enumerate(chunks):
        # Consume forcing
        forcings = None
        if input_reader.use_forcings and forcing_deque:
            forcings = forcing_deque.popleft().result()

        # Submit next forcing if available
        if (
            input_reader.use_forcings
            and next_forcing_idx < len(chunks)
        ):
            shifted, relative = _compute_forcing_args(
                config,
                chunks[next_forcing_idx],
                offsets[next_forcing_idx],
            )
            forcing_deque.append(
                client.submit(
                    input_reader.load_forcings,
                    shifted,
                    config.ens_mems,
                    relative,
                    priority=2,
                )
            )
            next_forcing_idx += 1

        # Validate model output step configuration.
        if model.n_out_steps <= 0:
            raise ValueError(
                f"model.n_out_steps must be positive, got "
                f"{model.n_out_steps}"
            )

        # Use ceiling to cover partial final chunk and trim output
        # to exactly the requested number of lead-time steps.
        n_requested = len(chunk)
        n_calls = math.ceil(n_requested / model.n_out_steps)
        trajectory = model.advance(
            n=n_calls, forcings=forcings,
        )
        if n_requested > 0:
            for var, array in trajectory.items():
                if array.shape[1] > n_requested:
                    trajectory[var] = array[:, :n_requested, ...]

        # Fire-and-forget write
        _ensure_callable_name(
            output_writer.write, "write",
        )
        write_future = client.submit(
            output_writer.write,
            trajectory,
            config.init_times,
            config.ens_mems,
            chunk,
            key=f"forecast-write-{uuid.uuid4()}",
            pure=False,
            priority=-1,
        )
        write_futures.append(write_future)

    return write_futures
