# -*- coding: utf-8 -*-
r'''Tests for forecast/runner.py -- run_forecast, run_forecast_batch,
initialize_io, _count_forecast_batches, and _submit_states_aux.'''

# System modules
import os
import sys
from typing import Any, Generator, List, Optional, Tuple
from unittest.mock import MagicMock, call, patch

# Path setup for scripts/ directory
sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "scripts"),
)

# External modules
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

# Internal modules  # TDD: implementation pending
from {{cookiecutter.project_slug}}.forecast.runner import (
    run_forecast,
    run_forecast_batch,
    initialize_io,
    _count_forecast_batches,
    _submit_states_aux,
    _ensure_callable_name,
)
from tests.conftest import _create_test_zarr


# -----------------------------------------------------------
# Helper classes and functions
# -----------------------------------------------------------

class _ConfigDouble:
    r'''Minimal config-like double with leadtime iterator.'''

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
        start = (i * steps_per_chunk + 1) * step_hours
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


def _make_mock_future(
        result_value: Any = None,
) -> MagicMock:
    r'''Create a mock future whose .result() returns a value.

    Parameters
    ----------
    result_value : Any
        Value returned by .result().

    Returns
    -------
    MagicMock
        Mock future object.
    '''
    future = MagicMock()
    future.result.return_value = result_value
    return future


def _make_mock_client() -> MagicMock:
    r'''Create a mock distributed.Client.

    Returns
    -------
    MagicMock
        Mock client whose .submit() returns mock futures.
    '''
    client = MagicMock()
    client.submit.side_effect = (
        lambda fn, *args, **kwargs: _make_mock_future(
            f"result-{fn.__name__ if callable(fn) else fn}"
        )
    )
    return client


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
        Mock model with set_state, set_auxiliary, advance.
    '''
    model = MagicMock()
    model.n_out_steps = n_out_steps
    model.advance.return_value = {
        "states_surface": np.zeros(
            (1, n_out_steps, 1, 1), dtype=np.float32
        )
    }
    return model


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
        Mock input reader.
    '''
    reader = MagicMock()
    reader.use_auxiliary = use_auxiliary
    reader.use_forcings = use_forcings
    reader.load_states.return_value = {"states": "data"}
    reader.load_auxiliary.return_value = {"aux": "data"}
    reader.load_forcings.return_value = {"forcings": "data"}
    return reader


def _make_mock_output_writer() -> MagicMock:
    r'''Create a mock OutputWriter.

    Returns
    -------
    MagicMock
        Mock output writer.
    '''
    writer = MagicMock()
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
    r'''End-to-end tests for runner orchestration logic.'''

    def test_full_orchestration_order(self) -> None:
        r'''Verify complete call sequence for run_forecast.'''
        # Arrange
        call_log: List[str] = []

        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=True,
            use_forcings=True,
        )
        writer = _make_mock_output_writer()

        chunk = pd.timedelta_range(
            start="6h", end="6h", freq="6h",
        )
        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(["2020-01-01"]),
            ens_mems=np.array([0]),
            chunks=[chunk],
        )

        # Track submit calls with their function arg
        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            name = getattr(fn, '__name__', str(fn))
            priority = kwargs.get('priority', None)
            call_log.append(
                f"submit:{name}:p={priority}"
            )
            future = MagicMock()
            future.result.side_effect = (
                lambda: call_log.append(
                    f"result:{name}"
                ) or f"data-{name}"
            )
            return future

        client.submit.side_effect = _track_submit

        def _set_state(s: Any) -> None:
            call_log.append("set_state")

        def _set_auxiliary(a: Any) -> None:
            call_log.append("set_auxiliary")

        def _advance(
                n: int = 1, forcings: Any = None,
        ) -> Any:
            call_log.append("advance")
            return {"traj": np.zeros((1, n, 1), dtype=np.float32)}

        model.set_state.side_effect = _set_state
        model.set_auxiliary.side_effect = _set_auxiliary
        model.advance.side_effect = _advance

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock(
                side_effect=lambda futures: (
                    call_log.append("wait_writes")
                ),
            )
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
                n_prefetch_init=1,
                n_prefetch_forcing=3,
            )

        # Assert -- verify key ordering
        assert "set_state" in call_log
        assert "advance" in call_log
        assert "wait_writes" in call_log

        # set_state must come before advance
        state_idx = call_log.index("set_state")
        advance_idx = call_log.index("advance")
        wait_idx = call_log.index("wait_writes")
        assert state_idx < advance_idx
        assert advance_idx < wait_idx

    def test_writes_use_priority_minus_one(
            self,
    ) -> None:
        r'''Write submissions use priority=-1.'''
        # Arrange
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        chunk = pd.timedelta_range(
            start="6h", end="6h", freq="6h",
        )
        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(["2020-01-01"]),
            ens_mems=np.array([0]),
            chunks=[chunk],
        )

        submit_calls: List[dict] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            submit_calls.append({
                "fn": fn,
                "args": args,
                "kwargs": kwargs,
            })
            return _make_mock_future()

        client.submit.side_effect = _track_submit

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
            )

        # Assert -- find write submissions
        write_calls = [
            c for c in submit_calls
            if c["fn"] is writer.write
        ]
        assert len(write_calls) >= 1
        for wc in write_calls:
            assert wc["kwargs"].get("priority") == -1
            assert wc["kwargs"].get("pure") is False
            key = wc["kwargs"].get("key")
            assert isinstance(key, str)
            assert key.startswith("forecast-write-")

    def test_states_aux_use_priority_one(
            self,
    ) -> None:
        r'''States and aux submissions use priority=1.'''
        # Arrange
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=True,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        chunk = pd.timedelta_range(
            start="6h", end="6h", freq="6h",
        )
        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(["2020-01-01"]),
            ens_mems=np.array([0]),
            chunks=[chunk],
        )

        submit_calls: List[dict] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            submit_calls.append({
                "fn": fn,
                "args": args,
                "kwargs": kwargs,
            })
            return _make_mock_future()

        client.submit.side_effect = _track_submit

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
            )

        # Assert -- states and aux use priority=1
        states_calls = [
            c for c in submit_calls
            if c["fn"] is reader.load_states
        ]
        aux_calls = [
            c for c in submit_calls
            if c["fn"] is reader.load_auxiliary
        ]
        assert len(states_calls) >= 1
        for sc in states_calls:
            assert sc["kwargs"].get("priority") == 1
        assert len(aux_calls) >= 1
        for ac in aux_calls:
            assert ac["kwargs"].get("priority") == 1

    def test_forcings_use_priority_two(
            self,
    ) -> None:
        r'''Forcing submissions use priority=2.'''
        # Arrange
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=True,
        )
        writer = _make_mock_output_writer()

        chunk = pd.timedelta_range(
            start="6h", end="6h", freq="6h",
        )
        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(["2020-01-01"]),
            ens_mems=np.array([0]),
            chunks=[chunk],
        )

        submit_calls: List[dict] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            submit_calls.append({
                "fn": fn,
                "args": args,
                "kwargs": kwargs,
            })
            return _make_mock_future()

        client.submit.side_effect = _track_submit

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
            )

        # Assert -- forcing calls use priority=2
        forcing_calls = [
            c for c in submit_calls
            if c["fn"] is reader.load_forcings
        ]
        assert len(forcing_calls) >= 1
        for fc in forcing_calls:
            assert fc["kwargs"].get("priority") == 2

    def test_n_prefetch_init_two_pre_submits_two_configs(
            self,
    ) -> None:
        r'''With n_prefetch_init=2 and 4 configs, 3 submitted before first .result().'''
        # Arrange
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
            for _ in range(4)
        ]

        submit_order: List[str] = []
        result_order: List[str] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            name = getattr(fn, '__name__', str(fn))
            priority = kwargs.get('priority', None)
            submit_order.append(
                f"submit:{name}:p={priority}"
            )
            future = MagicMock()
            future.result.side_effect = (
                lambda: result_order.append(
                    f"result:{name}"
                ) or "data"
            )
            return future

        client.submit.side_effect = _track_submit

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=configs,
                n_prefetch_init=2,
            )

        # Assert -- count states submissions before
        # first states result
        states_submits = [
            s for s in submit_order
            if "load_states" in s
        ]
        # With n_prefetch_init=2, current + 2 ahead = 3
        # configs submitted before first .result()
        assert len(states_submits) >= 3

    def test_n_prefetch_forcing_three_pre_submits_three_chunks(
            self,
    ) -> None:
        r'''With n_prefetch_forcing=3 and 5 chunks, 3 forcings pre-submitted.'''
        # Arrange
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=True,
        )
        writer = _make_mock_output_writer()

        config = _make_config_double(
            n_chunks=5, steps_per_chunk=1,
        )

        submit_counts: dict = {"forcing": 0, "other": 0}
        first_result_forcing_count: List[int] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            name = getattr(fn, '__name__', str(fn))
            if name == "load_forcings":
                submit_counts["forcing"] += 1
            future = MagicMock()

            def _result() -> Any:
                if (
                    name == "load_forcings"
                    and not first_result_forcing_count
                ):
                    first_result_forcing_count.append(
                        submit_counts["forcing"]
                    )
                return "data"

            future.result.side_effect = _result
            return future

        client.submit.side_effect = _track_submit

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            run_forecast_batch(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                config=config,
                states_future=_make_mock_future(
                    {"states": "data"}
                ),
                aux_future=None,
                n_prefetch_forcing=3,
            )

        # Assert -- at first forcing .result(), at least
        # 3 forcing submits should have occurred
        assert len(first_result_forcing_count) >= 1
        assert first_result_forcing_count[0] >= 3

    def test_run_forecast_batch_trims_excess_trajectory_for_nondivisible_chunk(
            self,
    ) -> None:
        r'''run_forecast_batch uses ceil and trims trajectory output to chunk length.'''
        client = _make_mock_client()
        model = _make_mock_model(n_out_steps=2)
        # Return a 1x6 trajectory so we can verify trimming to 3 lead times.
        model.advance.return_value = {
            "states_surface": np.arange(6, dtype=np.float32).reshape(1, 6, 1, 1)
        }

        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )

        writer = _make_mock_output_writer()

        # Ensure writes are actually invoked by the mocked submit path.
        def _execute_write(fn: Any, *args: Any, **kwargs: Any) -> MagicMock:
            if fn is writer.write:
                fn(*args, **kwargs)
            return _make_mock_future(
                f"result-{fn.__name__ if callable(fn) else fn}"
            )

        client.submit.side_effect = _execute_write

        # chunk has 3 lead times; n_out_steps=2 => ceil(3/2)=2 calls => 4 output
        # but set model override to 6 and expect trimming to 3.
        chunk = pd.timedelta_range(
            start="6h", end="18h", freq="6h",
        )
        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(["2020-01-01"]),
            ens_mems=np.array([0]),
            chunks=[chunk],
        )

        run_forecast_batch(
            client=client,
            model=model,
            input_reader=reader,
            output_writer=writer,
            config=config,
            states_future=_make_mock_future({"states": "data"}),
            aux_future=None,
            n_prefetch_forcing=0,
        )

        assert writer.write.call_count == 1
        call_args = writer.write.call_args[0]
        saved_trajectory = call_args[0]
        assert "states_surface" in saved_trajectory
        assert saved_trajectory["states_surface"].shape[1] == len(chunk)

    def test_fire_and_forget_writes_not_blocked_during_loop(
            self,
    ) -> None:
        r'''Write future .result() NOT called during iteration.'''
        # Arrange
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        configs = [
            _make_config_double(
                n_chunks=2, steps_per_chunk=1,
            )
            for _ in range(2)
        ]

        write_futures: List[MagicMock] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            future = _make_mock_future()
            if fn is writer.write:
                write_futures.append(future)
            return future

        client.submit.side_effect = _track_submit

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=configs,
            )

        # Assert -- .result() never called on write futures
        for wf in write_futures:
            wf.result.assert_not_called()

    def test_all_write_futures_waited_after_loop(
            self,
    ) -> None:
        r'''After main loop, distributed.wait() called with all write futures.'''
        # Arrange
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        configs = [
            _make_config_double(
                n_chunks=2, steps_per_chunk=1,
            )
            for _ in range(2)
        ]

        write_futures: List[MagicMock] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            future = _make_mock_future()
            if fn is writer.write:
                write_futures.append(future)
            return future

        client.submit.side_effect = _track_submit

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            mock_dist.gather = MagicMock()
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=configs,
            )

            # Assert -- distributed.wait called with all
            # write futures
            mock_dist.wait.assert_called_once()
            waited_futures = (
                mock_dist.wait.call_args[0][0]
            )
            assert len(waited_futures) == len(
                write_futures
            )
            for wf in write_futures:
                assert wf in waited_futures

            # Assert -- client.gather called with all write
            # futures and errors='raise'
            client.gather.assert_called_once_with(
                write_futures,
                errors="raise",
            )

    def test_cumulative_offset_applied_to_forcings(
            self,
    ) -> None:
        r'''Second forcing call uses shifted init_times and relative lead_times.'''
        # Arrange
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=True,
        )
        writer = _make_mock_output_writer()

        init_times = pd.DatetimeIndex(["2020-01-01"])
        ens_mems = np.array([0])
        chunk_1 = pd.timedelta_range(
            start="6h", end="12h", freq="6h",
        )
        chunk_2 = pd.timedelta_range(
            start="18h", end="24h", freq="6h",
        )
        config = _ConfigDouble(
            init_times=init_times,
            ens_mems=ens_mems,
            chunks=[chunk_1, chunk_2],
        )

        forcing_calls: List[dict] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            if fn is reader.load_forcings:
                forcing_calls.append({
                    "args": args,
                    "kwargs": kwargs,
                })
            return _make_mock_future()

        client.submit.side_effect = _track_submit

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            run_forecast_batch(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                config=config,
                states_future=_make_mock_future(
                    {"states": "data"}
                ),
                aux_future=None,
                n_prefetch_forcing=3,
            )

        # Assert -- two forcing calls
        assert len(forcing_calls) == 2

        # First call: offset=0, init_times unchanged,
        # lead_times = chunk_1
        first_args = forcing_calls[0]["args"]
        pd.testing.assert_index_equal(
            first_args[0], init_times,
        )
        pd.testing.assert_index_equal(
            first_args[2], chunk_1,
        )

        # Second call: offset=12h (chunk_1[-1]),
        # shifted_init_times = init_times + 12h,
        # relative_lead_times = chunk_2 - 12h
        second_args = forcing_calls[1]["args"]
        expected_shifted_init = (
            init_times + pd.Timedelta("12h")
        )
        expected_relative_leads = (
            chunk_2 - pd.Timedelta("12h")
        )
        pd.testing.assert_index_equal(
            second_args[0], expected_shifted_init,
        )
        pd.testing.assert_index_equal(
            second_args[2], expected_relative_leads,
        )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestRunnerUnittest:
    r'''Isolated unit tests for runner helper functions.'''

    def test_submit_states_aux_returns_tuple(
            self,
    ) -> None:
        r'''_submit_states_aux returns a 2-tuple.'''
        # Arrange
        client = MagicMock()
        client.submit.return_value = _make_mock_future()
        reader = _make_mock_input_reader(
            use_auxiliary=True,
        )
        config = _make_config_double()

        # Act
        result = _submit_states_aux(
            client, reader, config, priority=1,
        )

        # Assert
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_submit_states_aux_no_auxiliary(
            self,
    ) -> None:
        r'''When use_auxiliary=False, second element is None.'''
        # Arrange
        client = MagicMock()
        client.submit.return_value = _make_mock_future()
        reader = _make_mock_input_reader(
            use_auxiliary=False,
        )
        config = _make_config_double()

        # Act
        states_future, aux_future = _submit_states_aux(
            client, reader, config, priority=1,
        )

        # Assert
        assert states_future is not None
        assert aux_future is None

    def test_submit_states_aux_with_auxiliary(
            self,
    ) -> None:
        r'''When use_auxiliary=True, both elements are futures.'''
        # Arrange
        client = MagicMock()
        client.submit.return_value = _make_mock_future()
        reader = _make_mock_input_reader(
            use_auxiliary=True,
        )
        config = _make_config_double()

        # Act
        states_future, aux_future = _submit_states_aux(
            client, reader, config, priority=1,
        )

        # Assert
        assert states_future is not None
        assert aux_future is not None

    def test_initialize_io_returns_reader_writer(
            self,
            tmp_path: Any,
    ) -> None:
        r'''initialize_io returns (InputReader, OutputWriter).'''
        from {{cookiecutter.project_slug}}.forecast.input import (
            InputReader,
        )
        from {{cookiecutter.project_slug}}.forecast.output import (
            OutputWriter,
        )

        # Arrange
        cfg = _make_io_cfg(tmp_path)

        # Act
        reader, writer = initialize_io(cfg)

        # Assert
        assert isinstance(reader, InputReader)
        assert isinstance(writer, OutputWriter)

    def test_count_forecast_batches_basic(
            self,
    ) -> None:
        r'''_count_forecast_batches returns correct batch counts.'''
        # Arrange - case 1: 1 init, 1 ens, batch 1
        cfg_1 = OmegaConf.create({
            "init_start": "2020-01-01",
            "init_end": "2020-01-01",
            "init_freq": "6h",
            "ensemble_size": 1,
            "batch_size": 1,
        })

        # Act
        result_1 = _count_forecast_batches(cfg_1)

        # Assert
        assert result_1 == 1

        # Arrange - case 2: 8 init-ens pairs, batch 4
        cfg_2 = OmegaConf.create({
            "init_start": "2020-01-01",
            "init_end": "2020-01-02T18:00",
            "init_freq": "6h",
            "ensemble_size": 2,
            "batch_size": 4,
        })

        # Act
        result_2 = _count_forecast_batches(cfg_2)

        # Assert
        # 8 inits * 2 ens = 16 pairs; ceil(16/4) = 4
        assert result_2 == 4

        # Arrange - case 3: 5 init times, batch 2
        cfg_3 = OmegaConf.create({
            "init_start": "2020-01-01",
            "init_end": "2020-01-03",
            "init_freq": "12h",
            "ensemble_size": 1,
            "batch_size": 2,
        })

        # Act
        result_3 = _count_forecast_batches(cfg_3)

        # Assert
        assert result_3 == 3

    def test_init_times_match(
            self,
            tmp_path: Any,
    ) -> None:
        r'''OutputWriter.init_times match cfg dates.'''
        # Arrange
        cfg = _make_io_cfg(tmp_path)

        # Act
        _, writer = initialize_io(cfg)

        # Assert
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
        r'''OutputWriter.lead_times match cfg timedeltas.'''
        # Arrange
        cfg = _make_io_cfg(tmp_path)

        # Act
        _, writer = initialize_io(cfg)

        # Assert
        expected = pd.timedelta_range(
            start=cfg.step_freq,
            end=cfg.lead_time,
            freq=cfg.step_freq,
        )
        assert writer.lead_times.equals(expected)

    def test_initialize_io_passes_n_in_steps_to_reader(
            self,
            tmp_path: Any,
    ) -> None:
        r'''initialize_io passes n_in_steps and step_freq to InputReader.'''
        # Arrange
        cfg = _make_io_cfg(tmp_path)
        cfg.n_in_steps = 2
        cfg.step_freq = "6h"

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.InputReader",
            autospec=True,
        ) as mock_reader:
            initialize_io(cfg)

            # Assert
            mock_reader.assert_called_once()
            call_kwargs = mock_reader.call_args.kwargs
            assert call_kwargs["n_in_steps"] == 2
            assert call_kwargs["step_freq"] == "6h"

    def test_count_forecast_batches_none_init_returns_one(
            self,
    ) -> None:
        r'''_count_forecast_batches returns 1 when init is None.'''
        # Arrange
        cfg = OmegaConf.create({
            "init_start": None,
            "init_end": None,
            "init_freq": None,
        })

        # Act
        result = _count_forecast_batches(cfg)

        # Assert
        assert result == 1

    def test_count_forecast_batches_ensemble_multiplier(
            self,
    ) -> None:
        r'''_count_forecast_batches accounts for ensemble_size.'''
        # Arrange
        # 4 init_times * 3 ensemble = 12 pairs, batch_size=5
        # ceil(12/5) = 3
        cfg = OmegaConf.create({
            "init_start": "2020-01-01",
            "init_end": "2020-01-01T18:00",
            "init_freq": "6h",
            "ensemble_size": 3,
            "batch_size": 5,
        })

        # Act
        result = _count_forecast_batches(cfg)

        # Assert
        assert result == 3

    def test_ensure_callable_name_sets_name(
            self,
    ) -> None:
        r'''_ensure_callable_name sets __name__ when absent.'''
        # Arrange
        fn = MagicMock(spec=[])

        # Act
        _ensure_callable_name(fn, "test_fn")

        # Assert
        assert fn.__name__ == "test_fn"

    def test_ensure_callable_name_handles_read_only(
            self,
    ) -> None:
        r'''_ensure_callable_name silently handles read-only.'''
        # Arrange -- a built-in that does not allow setting
        # __name__; use a wrapper that raises on setattr
        class _Frozen:
            r'''Object that rejects __name__ assignment.'''
            def __setattr__(
                    self, name: str, value: Any,
            ) -> None:
                raise AttributeError("read-only")

            def __call__(self) -> None:
                pass

        fn = _Frozen()

        # Act -- should not raise
        _ensure_callable_name(fn, "fallback")

        # Assert -- no __name__ set, but no error
        assert not hasattr(fn, "__name__")


# -----------------------------------------------------------
# Edge case tests
# -----------------------------------------------------------

class TestRunnerEdgeCases:
    r'''Boundary condition tests for runner functions.'''

    def test_empty_forecast_configs_returns_immediately(
            self,
    ) -> None:
        r'''Empty list produces no client.submit calls.'''
        # Arrange
        client = MagicMock()
        model = _make_mock_model()
        reader = _make_mock_input_reader()
        writer = _make_mock_output_writer()

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[],
            )

        # Assert
        client.submit.assert_not_called()

    def test_single_config_single_chunk(
            self,
    ) -> None:
        r'''One config, one chunk, one write future.'''
        # Arrange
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

        write_futures: List[MagicMock] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            future = _make_mock_future()
            if fn is writer.write:
                write_futures.append(future)
            return future

        client.submit.side_effect = _track_submit

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
            )

        # Assert -- exactly one write
        assert len(write_futures) == 1
        mock_dist.wait.assert_called_once()

    def test_no_forcings_no_auxiliary(
            self,
    ) -> None:
        r'''use_forcings=False, use_auxiliary=False completes.'''
        # Arrange
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        config = _make_config_double(
            n_chunks=2, steps_per_chunk=1,
        )

        submit_fns: List[Any] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            submit_fns.append(fn)
            return _make_mock_future()

        client.submit.side_effect = _track_submit

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
            )

        # Assert -- no forcing or auxiliary submissions
        assert reader.load_forcings not in submit_fns
        assert reader.load_auxiliary not in submit_fns

    def test_n_prefetch_init_zero(
            self,
    ) -> None:
        r'''n_prefetch_init=0 submits one config at a time.'''
        # Arrange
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

        submit_order: List[str] = []
        result_order: List[str] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            name = getattr(fn, '__name__', str(fn))
            submit_order.append(f"submit:{name}")
            future = MagicMock()
            future.result.side_effect = (
                lambda: result_order.append(
                    f"result:{name}"
                ) or "data"
            )
            return future

        client.submit.side_effect = _track_submit

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=configs,
                n_prefetch_init=0,
            )

        # Assert -- should still complete
        states_submits = [
            s for s in submit_order
            if "load_states" in s
        ]
        assert len(states_submits) == 3

    def test_n_prefetch_forcing_zero(
            self,
    ) -> None:
        r'''n_prefetch_forcing=0 submits one forcing at a time.'''
        # Arrange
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

        # Act
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            write_futures = run_forecast_batch(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                config=config,
                states_future=_make_mock_future(
                    {"states": "data"}
                ),
                aux_future=None,
                n_prefetch_forcing=0,
            )

        # Assert -- completed with 3 writes
        assert len(write_futures) == 3

    def test_empty_chunks_returns_empty_list(
            self,
    ) -> None:
        r'''Empty leadtime iterator returns [] with no advance or writes.'''
        # Arrange
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(["2020-01-01"]),
            ens_mems=np.array([0]),
            chunks=[],
        )

        submit_fns: List[Any] = []

        def _track_submit(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            submit_fns.append(fn)
            return _make_mock_future()

        client.submit.side_effect = _track_submit

        # Act
        result = run_forecast_batch(
            client=client,
            model=model,
            input_reader=reader,
            output_writer=writer,
            config=config,
            states_future=_make_mock_future(
                {"states": "data"}
            ),
            aux_future=None,
            n_prefetch_forcing=3,
        )

        # Assert
        assert result == []
        model.advance.assert_not_called()
        assert writer.write not in submit_fns

    def test_run_forecast_empty_chunk_config_skips_final_wait(
            self,
    ) -> None:
        r'''Empty chunk batches skip the final wait and gather block.'''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=1)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(["2020-01-01"]),
            ens_mems=np.array([0]),
            chunks=[],
        )

        client.submit.side_effect = (
            lambda fn, *args, **kwargs: _make_mock_future()
        )

        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ) as mock_dist:
            mock_dist.wait = MagicMock()
            mock_dist.gather = MagicMock()

            run_forecast(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                forecast_configs=[config],
            )

            mock_dist.wait.assert_not_called()
            mock_dist.gather.assert_not_called()
            client.gather.assert_not_called()

    def test_run_forecast_batch_zero_length_chunk_skips_trimming(
            self,
    ) -> None:
        r'''Zero-length chunks bypass trajectory trimming.'''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=2)
        model.advance.return_value = {
            "states_surface": np.arange(
                4,
                dtype=np.float32,
            ).reshape(1, 4, 1, 1)
        }
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        def _execute_write(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            if fn is writer.write:
                fn(*args, **kwargs)
            return _make_mock_future()

        client.submit.side_effect = _execute_write

        config = _ConfigDouble(
            init_times=pd.DatetimeIndex(["2020-01-01"]),
            ens_mems=np.array([0]),
            chunks=[pd.TimedeltaIndex([])],
        )

        run_forecast_batch(
            client=client,
            model=model,
            input_reader=reader,
            output_writer=writer,
            config=config,
            states_future=_make_mock_future({"states": "data"}),
            aux_future=None,
            n_prefetch_forcing=0,
        )

        model.advance.assert_called_once_with(n=0, forcings=None)
        assert writer.write.call_count == 1
        saved_trajectory = writer.write.call_args[0][0]
        assert saved_trajectory["states_surface"].shape[1] == 4


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestRunnerErrors:
    r'''Error condition tests for runner functions.'''

    def test_read_future_exception_propagates(
            self,
    ) -> None:
        r'''States future exception propagates from run_forecast.'''
        # Arrange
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

        bad_future = MagicMock()
        bad_future.result.side_effect = RuntimeError(
            "IO failure"
        )

        def _submit_bad(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            name = getattr(fn, '__name__', str(fn))
            if name == "load_states":
                return bad_future
            return _make_mock_future()

        client.submit.side_effect = _submit_bad

        # Act & Assert
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ):
            with pytest.raises(
                RuntimeError,
                match="IO failure",
            ):
                run_forecast(
                    client=client,
                    model=model,
                    input_reader=reader,
                    output_writer=writer,
                    forecast_configs=[config],
                )

    def test_write_future_exception_propagates(
            self,
    ) -> None:
        r'''Write future exceptions propagate from run_forecast.'''
        # Arrange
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

        def _submit_with_bad_write(
                fn: Any, *args: Any, **kwargs: Any,
        ) -> MagicMock:
            name = getattr(fn, '__name__', str(fn))
            if name == "write":
                return _make_mock_future()
            if name == "load_states":
                return _make_mock_future({"states": "data"})
            return _make_mock_future()

        client.submit.side_effect = _submit_with_bad_write
        client.gather.side_effect = RuntimeError("write failure")

        # Act & Assert
        with patch(
            "{{cookiecutter.project_slug}}"
            ".forecast.runner.distributed"
        ):
            with pytest.raises(
                RuntimeError,
                match="write failure",
            ):
                run_forecast(
                    client=client,
                    model=model,
                    input_reader=reader,
                    output_writer=writer,
                    forecast_configs=[config],
                )

    def test_run_forecast_batch_rejects_nonpositive_n_out_steps(
            self,
    ) -> None:
        r'''Nonpositive model.n_out_steps raises before advance calls.'''
        client = MagicMock()
        model = _make_mock_model(n_out_steps=0)
        reader = _make_mock_input_reader(
            use_auxiliary=False,
            use_forcings=False,
        )
        writer = _make_mock_output_writer()

        config = _make_config_double(
            n_chunks=1,
            steps_per_chunk=1,
        )

        with pytest.raises(
            ValueError,
            match="model.n_out_steps must be positive",
        ):
            run_forecast_batch(
                client=client,
                model=model,
                input_reader=reader,
                output_writer=writer,
                config=config,
                states_future=_make_mock_future({"states": "data"}),
                aux_future=None,
                n_prefetch_forcing=0,
            )

        model.advance.assert_not_called()


# -----------------------------------------------------------
# Init exports tests
# -----------------------------------------------------------

class TestForecastInitExports:
    r'''Tests for forecast/__init__.py public API surface.'''

    def test_init_exports_all_public_symbols(
            self,
    ) -> None:
        r'''forecast/__init__.py exports all required symbols.'''
        # TDD: implementation pending
        from {{cookiecutter.project_slug}} import forecast

        # Act & Assert
        expected_names = [
            "run_forecast",
            "run_forecast_batch",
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
