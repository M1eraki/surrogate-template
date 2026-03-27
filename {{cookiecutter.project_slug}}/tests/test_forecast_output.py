# -*- coding: utf-8 -*-
r"""Tests for src/forecast/output.py -- OutputWriter."""

# System modules
import logging
from pathlib import Path

# External modules
import dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from {{cookiecutter.project_slug}}.forecast.output import OutputWriter
from tests.conftest import _create_test_zarr


# ------------------------------------------------------------------
# Constants shared across test classes
# ------------------------------------------------------------------

_VARS = ["states_surface", "states_levels"]
_INIT_TIMES = pd.date_range(
    "2020-01-01", periods=3, freq="6h"
)
_LEAD_TIMES = pd.timedelta_range(
    start="0h", periods=4, freq="6h"
)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _make_writer(
    tmp_path,
    data_path,
    store_name="output.zarr",
    state_variables=None,
    init_times=None,
    lead_times=None,
    ens_mems=2,
    recreate=True,
):
    r'''Construct an OutputWriter with sensible defaults.'''
    return OutputWriter(
        data_path=data_path,
        state_variables=state_variables or _VARS,
        store_path=str(tmp_path / store_name),
        init_times=(
            init_times
            if init_times is not None
            else _INIT_TIMES
        ),
        lead_times=(
            lead_times
            if lead_times is not None
            else _LEAD_TIMES
        ),
        ens_mems=ens_mems,
        recreate=recreate,
    )


def _make_predictions(
    batch=2,
    n_lead=4,
    n_surf_var=2,
    n_lev_var=2,
    n_levels=3,
    n_lat=4,
    n_lon=8,
):
    r'''Create dummy prediction dict matching test zarr.'''
    np.random.seed(0)
    return {
        "states_surface": np.random.randn(
            batch, n_lead, n_surf_var, n_lat, n_lon
        ).astype(np.float32),
        "states_levels": np.random.randn(
            batch, n_lead, n_lev_var, n_levels,
            n_lat, n_lon
        ).astype(np.float32),
    }


# ------------------------------------------------------------------
# Functional tests: end-to-end write / read
# ------------------------------------------------------------------

class TestForecastOutputFunctional:
    r'''End-to-end tests that write to and read from zarr.'''

    def test_store_created_on_recreate_true(self, tmp_path):
        r'''store_path does not exist before init but after.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        store_path = str(tmp_path / "output.zarr")
        assert not Path(store_path).exists()
        OutputWriter(
            data_path=data_path,
            state_variables=_VARS,
            store_path=store_path,
            init_times=_INIT_TIMES,
            lead_times=_LEAD_TIMES,
            ens_mems=2,
            recreate=True,
        )
        assert Path(store_path).exists()

    def test_store_has_correct_dimensions(self, tmp_path):
        r'''Created store has init_time, lead_time, ensemble.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        writer = _make_writer(tmp_path, data_path)
        ds = xr.open_zarr(writer.store_path)
        for dim in (
            "init_time", "lead_time", "ensemble"
        ):
            assert dim in ds.dims

    def test_writes_non_nan_values(self, tmp_path):
        r'''Written region contains no NaN values.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        writer = _make_writer(
            tmp_path, data_path, ens_mems=2
        )
        preds = _make_predictions(batch=2, n_lead=4)
        init_times = _INIT_TIMES[:2]
        # Both batch elements use ens_mem=0
        ens_mems = np.array([0, 0])
        delayed = writer.write(
            preds, init_times, ens_mems, _LEAD_TIMES
        )
        dask.compute(*delayed)

        ds = xr.open_zarr(writer.store_path)
        region = ds["states_surface"].sel(
            init_time=init_times,
            lead_time=_LEAD_TIMES,
            ensemble=0,
        )
        assert not np.any(np.isnan(region.values))

    def test_write_values_numerically_correct(
        self, tmp_path
    ):
        r'''Values read back from zarr match written ones.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        writer = _make_writer(
            tmp_path, data_path, ens_mems=2
        )
        # Use np.arange so exact equality can be asserted
        n_vals = 2 * 4 * 2 * 4 * 8
        surf = np.arange(
            n_vals, dtype=np.float32
        ).reshape(2, 4, 2, 4, 8)
        preds = {
            "states_surface": surf,
            "states_levels": np.zeros(
                (2, 4, 2, 3, 4, 8), dtype=np.float32
            ),
        }
        init_times = _INIT_TIMES[:2]
        ens_mems = np.array([0, 1])
        delayed = writer.write(
            preds, init_times, ens_mems, _LEAD_TIMES
        )
        dask.compute(*delayed)

        ds = xr.open_zarr(writer.store_path)
        # Verify batch element 0 round-trips
        written = ds["states_surface"].sel(
            init_time=init_times[0],
            ensemble=0,
            lead_time=_LEAD_TIMES,
        ).values  # shape: (lead=4, var=2, lat=4, lon=8)
        np.testing.assert_array_equal(written, surf[0])


# ------------------------------------------------------------------
# Unit tests: individual behaviours
# ------------------------------------------------------------------

class TestForecastOutputUnittest:
    r'''Tests for individual OutputWriter behaviours.'''

    def test_ens_mems_as_int_creates_arange(
        self, tmp_path
    ):
        r'''Integer ens_mems=3 converts to np.arange(3).'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        writer = _make_writer(
            tmp_path, data_path, ens_mems=3
        )
        np.testing.assert_array_equal(
            writer.ens_mems, [0, 1, 2]
        )

    def test_ens_mems_as_array_uses_unique(
        self, tmp_path
    ):
        r'''Array ens_mems=[0,1,1,2] deduplicates to [0,1,2].'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        writer = _make_writer(
            tmp_path, data_path, ens_mems=[0, 1, 1, 2]
        )
        np.testing.assert_array_equal(
            writer.ens_mems, [0, 1, 2]
        )


# ------------------------------------------------------------------
# Error handling tests
# ------------------------------------------------------------------

class TestForecastOutputErrors:
    r'''Tests for error conditions in OutputWriter.'''

    def test_creates_store_if_missing_and_no_recreate(
        self, tmp_path, caplog
    ):
        r'''Store is created when missing even if recreate=False.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)

        store_path = tmp_path / "nonexistent.zarr"
        assert not store_path.exists()

        with caplog.at_level(logging.INFO):
            _make_writer(
                tmp_path, data_path,
                store_name="nonexistent.zarr",
                recreate=False,
            )

        assert store_path.exists()
        assert any(
            "creating new store" in r.message
            for r in caplog.records
        )

    def test_raises_value_error_on_shape_mismatch(
        self, tmp_path
    ):
        r'''ValueError when store has wrong ensemble dim.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        # Create store with ens_mems=2
        _make_writer(tmp_path, data_path, ens_mems=2)
        # Try to open it with ens_mems=5
        with pytest.raises(ValueError):
            _make_writer(
                tmp_path, data_path,
                store_name="output.zarr",
                ens_mems=5,
                recreate=False,
            )

    def test_invalid_store_raises_value_error(
        self, tmp_path
    ):
        r'''ValueError when existing store cannot be opened as a zarr.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        bad_store = tmp_path / "bad.zarr"
        bad_store.write_text("not a zarr")
        with pytest.raises(ValueError):
            _make_writer(
                tmp_path, data_path,
                store_name="bad.zarr",
                recreate=False,
            )

    def test_batch_size_mismatch_raises_valueerror(
        self, tmp_path
    ):
        r'''Batch size mismatch between preds and init_times.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        writer = _make_writer(
            tmp_path, data_path, ens_mems=2
        )
        # predictions batch=3 but init_times has 2 elements
        preds = _make_predictions(batch=3, n_lead=4)
        with pytest.raises(ValueError):
            writer.write(
                preds,
                _INIT_TIMES[:2],
                np.array([0, 0, 1]),
                _LEAD_TIMES,
            )

    def test_lead_time_mismatch_raises_valueerror(
        self, tmp_path
    ):
        r'''Lead-time mismatch between preds and lead_times.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        writer = _make_writer(
            tmp_path, data_path, ens_mems=2
        )
        # predictions n_lead=2 but lead_times has 4 elements
        preds = _make_predictions(batch=2, n_lead=2)
        with pytest.raises(ValueError):
            writer.write(
                preds,
                _INIT_TIMES[:2],
                np.array([0, 1]),
                _LEAD_TIMES,
            )


    def test_verify_store_shape_raises_missing_variable(
        self, tmp_path
    ):
        r'''_verify_store_shape raises when state variable absent.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        writer = _make_writer(tmp_path, data_path, ens_mems=2)
        empty_ds = xr.Dataset()
        with pytest.raises(
            ValueError, match="not found in output store"
        ):
            writer._verify_store_shape(empty_ds)

    def test_verify_store_shape_raises_missing_dimension(
        self, tmp_path
    ):
        r'''_verify_store_shape raises when required dim absent.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        writer = _make_writer(tmp_path, data_path, ens_mems=2)
        # Dataset with state variable but no forecast dimensions
        ds = xr.Dataset({
            "states_surface": (
                ("some_dim",),
                np.zeros(3, dtype=np.float32),
            )
        })
        with pytest.raises(
            ValueError, match="not found in variable"
        ):
            writer._verify_store_shape(ds)


# ------------------------------------------------------------------
# Edge case tests
# ------------------------------------------------------------------

class TestForecastOutputEdgeCases:
    r'''Tests for edge cases in OutputWriter.'''

    def test_recreate_false_matching_shape_logs_info(
        self, tmp_path, caplog
    ):
        r'''recreate=False with matching dims logs an info message.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        # Create the store once
        _make_writer(
            tmp_path, data_path,
            ens_mems=2, recreate=True,
        )
        # Reopen with identical dimensions
        with caplog.at_level(logging.INFO):
            _make_writer(
                tmp_path, data_path,
                ens_mems=2, recreate=False,
            )
        assert any(
            "Verified output zarr store shape" in r.message
            for r in caplog.records
        )

    def test_missing_variable_logs_warning(
        self, tmp_path, caplog
    ):
        r'''Missing variable emits warning, no exception.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        writer = _make_writer(
            tmp_path, data_path, ens_mems=2
        )
        # Only provide states_surface, omit states_levels
        np.random.seed(0)
        preds = {
            "states_surface": np.random.randn(
                2, 4, 2, 4, 8
            ).astype(np.float32),
        }
        with caplog.at_level(logging.WARNING):
            writer.write(
                preds,
                _INIT_TIMES[:2],
                np.array([0, 1]),
                _LEAD_TIMES,
            )
        assert any(
            "states_levels" in r.message
            for r in caplog.records
        )

    def test_all_variables_missing_returns_empty(
        self, tmp_path, caplog
    ):
        r'''All variables missing returns empty Delayed.'''
        data_path = str(tmp_path / "ref.zarr")
        _create_test_zarr(data_path)
        writer = _make_writer(
            tmp_path, data_path, ens_mems=2
        )
        preds = {
            "nonexistent_var": np.zeros(
                (2, 4, 2, 4, 8),
                dtype=np.float32,
            ),
        }
        with caplog.at_level(logging.WARNING):
            result = writer.write(
                preds,
                _INIT_TIMES[:2],
                np.array([0, 1]),
                _LEAD_TIMES,
            )
        assert len(result) == 0
