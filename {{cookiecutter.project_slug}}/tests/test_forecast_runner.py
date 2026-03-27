# -*- coding: utf-8 -*-
r'''Tests for forecast/runner.py -- run_forecast,
run_batch, initialize_io, PrefetchIterator, and
_count_forecast_batches.'''

# System modules
import os
import sys
from typing import Any, Generator, List, Optional
from unittest.mock import MagicMock, call, patch

# Path setup for scripts/ directory
sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__), "..", "scripts",
    ),
)

# External modules
import dask
import dask.array
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.delayed import Delayed
from omegaconf import OmegaConf

# Internal modules
from {{cookiecutter.project_slug}}.forecast.runner import (
    PrefetchIterator,
    run_forecast,
    run_batch,
    initialize_io,
    _count_forecast_batches,
    _shift_forcing_times,
)
from tests.conftest import _create_test_zarr


# -----------------------------------------------------------
# Helper classes and functions
# -----------------------------------------------------------

class _ConfigDouble:
    r'''Minimal config-like double with leadtime
    iterator.'''

    def __init__(
            self,
            init_times: pd.DatetimeIndex,
            ens_mems: Any,
            chunks: List[pd.TimedeltaIndex],
    ) -> None:
        self.init_times = init_times
        self.ens_mems = ens_mems
        self._chunks = chunks

    def get_leadtime_iterator(
            self,
    ) -> Generator:
        r'''Yield configured lead-time chunks.'''
        for chunk in self._chunks:
            yield chunk


def _make_config_double(
        n_chunks: int = 2,
        steps_per_chunk: int = 2,
        step_hours: int = 6,
) -> _ConfigDouble:
    r'''Build a _ConfigDouble with evenly spaced chunks.

    Parameters
    ----------
    n_chunks : int
        Number of lead-time chunks.
    steps_per_chunk : int
        Number of lead-time steps per chunk.
    step_hours : int
        Hours between each step.

    Returns
    -------
    _ConfigDouble
        A lightweight forecast config double.
    '''
    init_times = pd.DatetimeIndex(["2020-01-01"])
    ens_mems = np.array([0])
    chunks = []
    for i in range(n_chunks):
        start = (
            (i * steps_per_chunk + 1) * step_hours
        )
        end = (i + 1) * steps_per_chunk * step_hours
        chunk = pd.timedelta_range(
            start=f"{start}h",
            end=f"{end}h",
            freq=f"{step_hours}h",
        )
        chunks.append(chunk)
    return _ConfigDouble(
        init_times=init_times,
        ens_mems=ens_mems,
        chunks=chunks,
    )


def _make_mock_model(
        n_out_steps: int = 1,
) -> MagicMock:
    r'''Create a mock ForecastModel.

    Parameters
    ----------
    n_out_steps : int
        Number of output steps per advance call.

    Returns
    -------
    MagicMock
        Mock model with set_state, set_auxiliary,
        advance.
    '''
    model = MagicMock()
    model.n_out_steps = n_out_steps
    model.advance.return_value = {
        "states_surface": np.zeros(
            (1, n_out_steps, 1, 1),
            dtype=np.float32,
        )
    }
    return model


def _make_lazy_ds() -> xr.Dataset:
    r'''Create a lazy dask-backed xr.Dataset.

    Returns
    -------
    xr.Dataset
        Dask-backed dataset for testing.
    '''
    return xr.Dataset({
        "states_surface": (
            ("batch", "time_step", "var"),
            dask.array.from_array(
                np.zeros((1, 1, 1)),
            ),
        ),
    })


def _make_mock_input_reader(
        use_auxiliary: bool = True,
        use_forcings: bool = True,
) -> MagicMock:
    r'''Create a mock InputReader.

    Parameters
    ----------
    use_auxiliary : bool
        Whether auxiliary data is available.
    use_forcings : bool
        Whether forcing data is available.

    Returns
    -------
    MagicMock
        Mock input reader returning lazy xr.Datasets.
    '''
    reader = MagicMock()
    reader.use_auxiliary = use_auxiliary
    reader.use_forcings = use_forcings
    reader.load_states.return_value = _make_lazy_ds()
    reader.load_auxiliary.return_value = (
        _make_lazy_ds()
    )
    reader.load_forcings.return_value = (
        _make_lazy_ds()
    )
    return reader


def _make_mock_output_writer() -> MagicMock:
    r'''Create a mock OutputWriter.

    Returns
    -------
    MagicMock
        Mock output writer returning Delayed list.
    '''
    writer = MagicMock()
    mock_delayed = MagicMock(spec=Delayed)
    writer.write.return_value = [mock_delayed]
    return writer


def _make_io_cfg(tmp_path: Any) -> OmegaConf:
    r'''Build a full config suitable for initialize_io.

    Parameters
    ----------
    tmp_path : Any
        Temporary path for test data.

    Returns
    -------
    OmegaConf
        Configuration for initialize_io.
    '''
    data_path = str(tmp_path / "data.zarr")
    _create_test_zarr(data_path, n_times=20)
    store_path = str(tmp_path / "output.zarr")
    return OmegaConf.create({
        "init_start": "2020-01-01",
        "init_end": "2020-01-01T06:00",
        "init_freq": "6h",
        "lead_time": "24h",
        "step_freq": "6h",
        "ensemble_size": 1,
        "n_in_steps": 1,
        "n_out_steps": 1,
        "io": {
            "data_path": data_path,
            "state_variables": [
                "states_surface",
                "states_levels",
            ],
            "auxiliary_path": None,
            "auxiliary_variables": None,
            "forcing_path": None,
            "forcing_variables": None,
            "store_path": store_path,
            "recreate_store": True,
        },
    })


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestRunnerFunctional:
    r'''End-to-end tests for runner orchestration.'''

    def test_full_orchestration_calls_model(
            self,
    ) -> None:
        r'''run_forecast calls model.set_state and
        model.advance.
        '''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=True,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        config = _make_config_double(
            n_chunks=1, steps_per_chunk=2,
        )

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.dask",
        ):
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
                n_prefetch_init=0,
                n_prefetch_forcing=0,
            )

        model.set_state.assert_called_once()
        model.set_auxiliary.assert_called_once()
        assert model.advance.call_count >= 1

    def test_run_batch_trims_excess(
            self,
    ) -> None:
        r'''Excess trajectory steps are trimmed.'''
        model = _make_mock_model(n_out_steps=3)
        model.advance.return_value = {
            "states_surface": np.zeros(
                (1, 3, 1, 1), dtype=np.float32,
            )
        }
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        chunk = pd.timedelta_range(
            start="6h", end="12h", freq="6h",
        )
        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(
                ["2020-01-01"],
            ),
            ens_mems=np.array([0]),
            chunks=[chunk],
        )

        states_ds = xr.Dataset({
            "s": (("batch",), np.zeros(1)),
        })

        result = run_batch(
            model=model,
            input_reader=reader,
            output_writer=writer,
            config=config,
            states_ds=states_ds,
            aux_ds=None,
            n_prefetch_forcing=0,
        )

        written_preds = (
            writer.write.call_args[0][0]
        )
        for var, arr in written_preds.items():
            assert arr.shape[1] == 2

    def test_cumulative_offset_applied(
            self,
    ) -> None:
        r'''Forcing args use cumulative offsets.'''
        init_times = pd.DatetimeIndex(
            ["2020-01-01"],
        )
        chunk_1 = pd.timedelta_range(
            start="6h", end="12h", freq="6h",
        )
        chunk_2 = pd.timedelta_range(
            start="18h", end="24h", freq="6h",
        )
        config = _ConfigDouble(
            init_times=init_times,
            ens_mems=np.array([0]),
            chunks=[chunk_1, chunk_2],
        )

        shifted, relative = _shift_forcing_times(
            config, chunk_2,
            offset=chunk_1[-1],
        )

        assert shifted[0] == (
            init_times[0] + chunk_1[-1]
        )
        expected_relative = chunk_2 - chunk_1[-1]
        pd.testing.assert_index_equal(
            relative, expected_relative,
        )

    def test_multiple_configs_prefetch(
            self,
    ) -> None:
        r'''Multiple configs exercise the prefetch window.'''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=True,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        configs = [
            _make_config_double(
                n_chunks=1, steps_per_chunk=1,
            ),
            _make_config_double(
                n_chunks=1, steps_per_chunk=1,
            ),
            _make_config_double(
                n_chunks=1, steps_per_chunk=1,
            ),
        ]

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.dask",
        ):
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=configs,
                n_prefetch_init=1,
                n_prefetch_forcing=0,
            )

        assert model.set_state.call_count == 3
        assert model.set_auxiliary.call_count == 3

    def test_with_forcings_multi_chunk(
            self,
    ) -> None:
        r'''Forcings are loaded and consumed across
        multiple chunks.
        '''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=True,
        )
        writer = _make_mock_output_writer()

        config = _make_config_double(
            n_chunks=3, steps_per_chunk=1,
        )

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.dask",
        ):
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
                n_prefetch_init=0,
                n_prefetch_forcing=1,
            )

        assert model.advance.call_count == 3
        assert writer.write.call_count == 3
        assert reader.load_forcings.call_count == 3

    def test_dask_compute_called_at_end(
            self,
    ) -> None:
        r'''dask.compute is called with all delayed
        writes.
        '''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        config = _make_config_double(
            n_chunks=1, steps_per_chunk=1,
        )

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.dask",
        ) as mock_dask:
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
                n_prefetch_init=0,
                n_prefetch_forcing=0,
            )

            mock_dask.compute.assert_called_once()


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestRunnerUnittest:
    r'''Isolated unit tests for runner helper functions.'''

    def test_initialize_io_returns_reader_writer(
            self,
            tmp_path: Any,
    ) -> None:
        r'''initialize_io returns (InputReader,
        OutputWriter).
        '''
        from {{cookiecutter.project_slug}}.forecast.input import (
            InputReader,
        )
        from {{cookiecutter.project_slug}}.forecast.output import (
            OutputWriter,
        )

        cfg = _make_io_cfg(tmp_path)
        reader, writer = initialize_io(cfg)
        assert isinstance(reader, InputReader)
        assert isinstance(writer, OutputWriter)

    def test_count_forecast_batches_basic(
            self,
    ) -> None:
        r'''_count_forecast_batches returns correct
        counts.
        '''
        cfg_1 = OmegaConf.create({
            "init_start": "2020-01-01",
            "init_end": "2020-01-01",
            "init_freq": "6h",
            "ensemble_size": 1,
            "batch_size": 1,
        })
        result_1 = _count_forecast_batches(cfg_1)
        assert result_1 == 1

        cfg_2 = OmegaConf.create({
            "init_start": "2020-01-01",
            "init_end": "2020-01-02T18:00",
            "init_freq": "6h",
            "ensemble_size": 2,
            "batch_size": 4,
        })
        result_2 = _count_forecast_batches(cfg_2)
        assert result_2 == 4

        cfg_3 = OmegaConf.create({
            "init_start": "2020-01-01",
            "init_end": "2020-01-03",
            "init_freq": "12h",
            "ensemble_size": 1,
            "batch_size": 2,
        })
        result_3 = _count_forecast_batches(cfg_3)
        assert result_3 == 3

    def test_init_times_match(
            self,
            tmp_path: Any,
    ) -> None:
        r'''OutputWriter.init_times match cfg dates.'''
        cfg = _make_io_cfg(tmp_path)
        _, writer = initialize_io(cfg)
        expected = pd.date_range(
            start=cfg.init_start,
            end=cfg.init_end,
            freq=cfg.init_freq,
        )
        assert writer.init_times.equals(expected)

    def test_lead_times_match(
            self,
            tmp_path: Any,
    ) -> None:
        r'''OutputWriter.lead_times match cfg
        timedeltas.
        '''
        cfg = _make_io_cfg(tmp_path)
        _, writer = initialize_io(cfg)
        expected = pd.timedelta_range(
            start=cfg.step_freq,
            end=cfg.lead_time,
            freq=cfg.step_freq,
        )
        assert writer.lead_times.equals(expected)

    def test_initialize_io_passes_n_in_steps(
            self,
            tmp_path: Any,
    ) -> None:
        r'''initialize_io passes n_in_steps and
        step_freq to InputReader.
        '''
        cfg = _make_io_cfg(tmp_path)
        cfg.n_in_steps = 2
        cfg.step_freq = "6h"

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.InputReader",
            autospec=True,
        ) as mock_reader:
            initialize_io(cfg)
            mock_reader.assert_called_once()
            call_kwargs = (
                mock_reader.call_args.kwargs
            )
            assert call_kwargs["n_in_steps"] == 2
            assert call_kwargs["step_freq"] == "6h"

    def test_count_none_init_returns_one(
            self,
    ) -> None:
        r'''_count_forecast_batches returns 1 when
        init is None.
        '''
        cfg = OmegaConf.create({
            "init_start": None,
            "init_end": None,
            "init_freq": None,
        })
        result = _count_forecast_batches(cfg)
        assert result == 1

    def test_count_ensemble_multiplier(
            self,
    ) -> None:
        r'''_count_forecast_batches accounts for
        ensemble_size.
        '''
        cfg = OmegaConf.create({
            "init_start": "2020-01-01",
            "init_end": "2020-01-01T18:00",
            "init_freq": "6h",
            "ensemble_size": 3,
            "batch_size": 5,
        })
        result = _count_forecast_batches(cfg)
        assert result == 3

    def test_shift_forcing_times_no_offset(
            self,
    ) -> None:
        r'''Zero offset returns original values.'''
        config = _make_config_double()
        chunk = pd.timedelta_range(
            start="6h", end="12h", freq="6h",
        )
        shifted, relative = _shift_forcing_times(
            config, chunk, pd.Timedelta(0),
        )
        pd.testing.assert_index_equal(
            shifted, config.init_times,
        )
        pd.testing.assert_index_equal(
            relative, chunk,
        )

    def test_shift_forcing_times_with_offset(
            self,
    ) -> None:
        r'''Non-zero offset shifts init times and
        adjusts lead times.
        '''
        config = _make_config_double()
        chunk = pd.timedelta_range(
            start="18h", end="24h", freq="6h",
        )
        offset = pd.Timedelta("12h")

        shifted, relative = _shift_forcing_times(
            config, chunk, offset,
        )

        expected_shifted = config.init_times + offset
        expected_relative = chunk - offset
        pd.testing.assert_index_equal(
            shifted, expected_shifted,
        )
        pd.testing.assert_index_equal(
            relative, expected_relative,
        )


# -----------------------------------------------------------
# Edge case tests
# -----------------------------------------------------------

class TestRunnerEdgeCases:
    r'''Boundary condition tests for runner functions.'''

    def test_empty_forecast_configs_returns(
            self,
    ) -> None:
        r'''Empty list returns immediately.'''
        client = MagicMock()
        model = _make_mock_model()
        reader = _make_mock_input_reader()
        writer = _make_mock_output_writer()

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.dask",
        ):
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[],
            )

        reader.load_states.assert_not_called()

    def test_prefetch_aux_next_config(
            self,
    ) -> None:
        r'''Prefetching next config also prefetches
        auxiliary.
        '''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=True,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        # Use 3 configs with prefetch=1 so next config
        # gets prefetched in the loop
        configs = [
            _make_config_double(
                n_chunks=1, steps_per_chunk=1,
            )
            for _ in range(3)
        ]

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.dask",
        ):
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=configs,
                n_prefetch_init=1,
                n_prefetch_forcing=0,
            )

        # load_auxiliary called for all 3 configs
        assert reader.load_auxiliary.call_count == 3

    def test_write_returns_empty_no_compute(
            self,
    ) -> None:
        r'''When writer returns no delayed, dask.compute
        is not called.
        '''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = MagicMock()
        writer.write.return_value = []

        config = _make_config_double(
            n_chunks=1, steps_per_chunk=1,
        )

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.dask",
        ) as mock_dask:
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
                n_prefetch_init=0,
                n_prefetch_forcing=0,
            )

            mock_dask.compute.assert_not_called()

    def test_trajectory_no_trim_when_exact(
            self,
    ) -> None:
        r'''Trajectory not trimmed when exact match.'''
        model = _make_mock_model(n_out_steps=2)
        model.advance.return_value = {
            "states_surface": np.zeros(
                (1, 2, 1, 1), dtype=np.float32,
            )
        }
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        chunk = pd.timedelta_range(
            start="6h", end="12h", freq="6h",
        )
        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(
                ["2020-01-01"],
            ),
            ens_mems=np.array([0]),
            chunks=[chunk],
        )

        states_ds = xr.Dataset({
            "s": (("batch",), np.zeros(1)),
        })

        run_batch(
            model=model,
            input_reader=reader,
            output_writer=writer,
            config=config,
            states_ds=states_ds,
            aux_ds=None,
            n_prefetch_forcing=0,
        )

        written_preds = (
            writer.write.call_args[0][0]
        )
        for var, arr in written_preds.items():
            assert arr.shape[1] == 2

    def test_single_config_single_chunk(
            self,
    ) -> None:
        r'''One config, one chunk calls write once.'''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        config = _make_config_double(
            n_chunks=1, steps_per_chunk=1,
        )

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.dask",
        ):
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
                n_prefetch_init=0,
                n_prefetch_forcing=0,
            )

        writer.write.assert_called_once()

    def test_no_forcings_no_auxiliary(
            self,
    ) -> None:
        r'''Without forcings or auxiliary,
        set_auxiliary not called.
        '''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()
        config = _make_config_double(
            n_chunks=1, steps_per_chunk=1,
        )

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.dask",
        ):
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
                n_prefetch_init=0,
                n_prefetch_forcing=0,
            )

        model.set_auxiliary.assert_not_called()

    def test_multi_configs_no_aux_prefetch(
            self,
    ) -> None:
        r'''Multiple configs with no auxiliary skips
        auxiliary prefetch in the loop.
        '''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        configs = [
            _make_config_double(
                n_chunks=1, steps_per_chunk=1,
            )
            for _ in range(3)
        ]

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.dask",
        ):
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=configs,
                n_prefetch_init=1,
                n_prefetch_forcing=0,
            )

        reader.load_auxiliary.assert_not_called()

    def test_zero_length_chunk_skips_trim(
            self,
    ) -> None:
        r'''Zero-length chunk does not trim trajectory.'''
        model = _make_mock_model(n_out_steps=1)
        model.advance.return_value = {}
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        empty_chunk = pd.TimedeltaIndex([])
        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(
                ["2020-01-01"],
            ),
            ens_mems=np.array([0]),
            chunks=[empty_chunk],
        )

        states_ds = xr.Dataset({
            "s": (("batch",), np.zeros(1)),
        })

        result = run_batch(
            model=model,
            input_reader=reader,
            output_writer=writer,
            config=config,
            states_ds=states_ds,
            aux_ds=None,
            n_prefetch_forcing=0,
        )

        assert isinstance(result, list)

    def test_empty_chunks_returns_empty(
            self,
    ) -> None:
        r'''Config with no chunks yields empty list.'''
        model = _make_mock_model()
        reader = _make_mock_input_reader(
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(
                ["2020-01-01"],
            ),
            ens_mems=np.array([0]),
            chunks=[],
        )

        states_ds = xr.Dataset({
            "s": (("batch",), np.zeros(1)),
        })

        result = run_batch(
            model=model,
            input_reader=reader,
            output_writer=writer,
            config=config,
            states_ds=states_ds,
            aux_ds=None,
            n_prefetch_forcing=0,
        )

        assert result == []


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestRunnerErrors:
    r'''Error condition tests for runner functions.'''

    def test_nonpositive_n_out_steps(
            self,
    ) -> None:
        r'''Nonpositive model.n_out_steps raises.'''
        model = _make_mock_model(n_out_steps=0)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        config = _make_config_double(
            n_chunks=1, steps_per_chunk=1,
        )

        states_ds = xr.Dataset({
            "s": (("batch",), np.zeros(1)),
        })

        with pytest.raises(
            ValueError,
            match="model.n_out_steps must be positive",
        ):
            run_batch(
                model=model,
                input_reader=reader,
                output_writer=writer,
                config=config,
                states_ds=states_ds,
                aux_ds=None,
                n_prefetch_forcing=0,
            )

        model.advance.assert_not_called()


# -----------------------------------------------------------
# Init exports tests
# -----------------------------------------------------------

class TestForecastInitExports:
    r'''Tests for forecast/__init__.py public API.'''

    def test_init_exports_all_public_symbols(
            self,
    ) -> None:
        r'''forecast/__init__ exports required
        symbols.
        '''
        from {{cookiecutter.project_slug}} import forecast

        expected_names = [
            "run_forecast",
            "run_batch",
            "PrefetchIterator",
            "ForecastConfig",
            "generate_forecast_configs",
            "ForecastModel",
            "InputReader",
            "OutputWriter",
            "load_forecast_model",
            "setup_environment",
            "initialize_client",
            "initialize_io",
        ]
        for name in expected_names:
            assert hasattr(forecast, name), (
                f"forecast.__init__ missing "
                f"'{name}'"
            )


# -----------------------------------------------------------
# PrefetchIterator tests
# -----------------------------------------------------------

class TestPrefetchIteratorUnittest:
    r'''Unit tests for PrefetchIterator.'''

    def test_empty_load_fns_yields_nothing(
            self,
    ) -> None:
        r'''Empty list produces no items.'''
        prefetch = PrefetchIterator([], n_prefetch=2)
        result = list(prefetch)
        assert result == []

    def test_single_item_no_prefetch(
            self,
    ) -> None:
        r'''Single item with zero prefetch works.'''
        prefetch = PrefetchIterator(
            [lambda: "a"], n_prefetch=0,
        )
        result = list(prefetch)
        assert result == ["a"]

    def test_iteration_order_preserved(
            self,
    ) -> None:
        r'''Items are yielded in order.'''
        fns = [lambda i=i: i for i in range(5)]
        prefetch = PrefetchIterator(
            fns, n_prefetch=2,
        )
        result = list(prefetch)
        assert result == [0, 1, 2, 3, 4]

    def test_len_returns_total_count(
            self,
    ) -> None:
        r'''__len__ returns total item count.'''
        fns = [lambda: None for _ in range(7)]
        prefetch = PrefetchIterator(
            fns, n_prefetch=3,
        )
        assert len(prefetch) == 7

    def test_prefetch_calls_persist(
            self,
    ) -> None:
        r'''Items with .persist() get it called.'''
        mock_ds = MagicMock()
        mock_ds.persist.return_value = "persisted"
        fns = [lambda: mock_ds]
        prefetch = PrefetchIterator(
            fns, n_prefetch=0,
        )
        result = list(prefetch)
        mock_ds.persist.assert_called_once()
        assert result == ["persisted"]

    def test_stopiteration_after_exhaustion(
            self,
    ) -> None:
        r'''StopIteration raised after exhaustion.'''
        prefetch = PrefetchIterator(
            [lambda: 1], n_prefetch=0,
        )
        next(prefetch)
        with pytest.raises(StopIteration):
            next(prefetch)
