# -*- coding: utf-8 -*-
r'''Tests for evaluation/rmse_test_style.py, 1.5 degree path.

The streaming evaluation of the 1.5 degree sources on their own grid
must give the metrics of the per-variable path of the script.
'''

# System modules
import importlib.util
from pathlib import Path
from types import ModuleType

# External modules
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "evaluation" / "rmse_test_style.py"
)
SEED = 19921225
VAR_NAMES = ["geopotential", "2m_temperature"]
LEVELS = [500, 850]
HOURS = [0, 6, 12, 18]
LON = np.arange(8) * 45.0
LAT = np.linspace(-90.0, 90.0, 5)
FORECAST_DIMS = (
    "init_time", "lead_time", "ensemble", "var_name", "level",
    "longitude", "latitude",
)


@pytest.fixture(scope="module")
def rts() -> ModuleType:
    r'''
    Load the evaluation script from its path.

    Returns
    -------
    ModuleType
        The ``evaluation/rmse_test_style.py`` module.
    '''
    spec = importlib.util.spec_from_file_location(
        "rmse_test_style_under_test", SCRIPT_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_truth(
        rng: np.random.Generator,
        times: pd.DatetimeIndex,
) -> xr.Dataset:
    r'''Build a packed random truth dataset.'''
    shape = (len(times), len(VAR_NAMES), len(LEVELS), LON.size, LAT.size)
    dims = ("time", "var_name", "level", "longitude", "latitude")
    data = rng.normal(size=shape).astype(np.float32)
    return xr.Dataset(
        {"truth": (dims, data)},
        coords={"time": times, "var_name": VAR_NAMES, "level": LEVELS,
                "longitude": LON, "latitude": LAT},
    )


def _make_clim(rng: np.random.Generator) -> xr.Dataset:
    r'''Build a packed random hour/day-of-year climatology.'''
    shape = (len(VAR_NAMES), len(HOURS), 366, len(LEVELS), LON.size,
             LAT.size)
    dims = ("var_name", "hour", "dayofyear", "level", "longitude",
            "latitude")
    data = rng.normal(size=shape).astype(np.float32)
    return xr.Dataset(
        {"climatology": (dims, data)},
        coords={"var_name": VAR_NAMES, "hour": HOURS,
                "dayofyear": np.arange(1, 367), "level": LEVELS,
                "longitude": LON, "latitude": LAT},
    )


def _make_forecast(
        rng: np.random.Generator,
        inits: pd.DatetimeIndex,
        leads: pd.TimedeltaIndex,
) -> xr.Dataset:
    r'''Build a packed random forecast with a one-member ensemble.'''
    shape = (len(inits), len(leads), 1, len(VAR_NAMES), len(LEVELS),
             LON.size, LAT.size)
    data = rng.normal(size=shape).astype(np.float32)
    return xr.Dataset(
        {"truth": (FORECAST_DIMS, data)},
        coords={"init_time": inits, "lead_time": leads, "ensemble": [0],
                "var_name": VAR_NAMES, "level": LEVELS,
                "longitude": LON, "latitude": LAT},
    )


def _build_expected_metrics(
        rts: ModuleType,
        ds_truth: xr.Dataset,
        ds_clim: xr.Dataset,
        ds_forecast: xr.Dataset,
        weights: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    r'''Return RMSE and ACC by lead from the per-variable path.'''
    plan = rts.build_alignment_plan(ds_truth, ds_clim, ds_forecast)
    out = {}
    for var_name, level in rts.build_all_targets(ds_forecast):
        truth = rts._prepare_truth_numpy(
            rts.select_truth_var(ds_truth, var_name, level))
        clim = rts._prepare_clim_numpy(
            rts.select_clim_var(ds_clim, var_name, level))
        forecast = rts._prepare_forecast_numpy(
            rts.select_forecast_var(ds_forecast, var_name, level))
        rmse, acc = rts.compute_metrics_by_lead_fast(
            truth, clim, forecast, plan, weights,
            ds_forecast["lead_time"].values,
        )
        out[rts.var_level_name(var_name, level)] = (rmse.values, acc.values)
    return out


def _time_lat_lon(values: np.ndarray) -> np.ndarray:
    r'''Swap ``(time, lon, lat)`` to the ``(time, lat, lon)`` layout.'''
    return np.ascontiguousarray(np.swapaxes(values, 1, 2))


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestRmseTestStyleHiresFunctional:
    r'''End-to-end tests of the 1.5 degree streaming evaluation.'''

    @pytest.mark.parametrize("prefetch", [False, True])
    def test_streaming_matches_per_variable_path(
            self,
            rts: ModuleType,
            monkeypatch,
            prefetch,
    ) -> None:
        r'''Streaming metrics equal those of the per-variable path.'''
        pytest.importorskip("dask")
        monkeypatch.setattr(rts, "HIRES_PREFETCH_FORECAST", prefetch)
        rng = np.random.default_rng(seed=SEED)
        # Valid times cross the year end (three climatology windows,
        # two cached) and the last init leaves the truth period.
        times = pd.date_range("2020-12-24", periods=48, freq="6h")
        inits = pd.date_range("2020-12-24", periods=5, freq="12h")
        leads = pd.to_timedelta(np.arange(1, 41) * 6, unit="h")
        truth = _make_truth(rng, times).chunk({"time": 1})
        clim = _make_clim(rng).chunk({"dayofyear": 30})
        forecast = _make_forecast(rng, inits, leads).chunk(
            {"init_time": 1, "lead_time": 1})
        weights = (np.cos(np.deg2rad(LAT)) + 0.1).astype(np.float32)
        targets = rts.build_all_targets(forecast)
        native = rts.GridReference("fine", truth, clim, weights, targets)

        result = rts.evaluate_hires_source(
            "src", forecast, targets, native, block_size=2,
        )

        expected = _build_expected_metrics(
            rts, truth, clim, forecast, weights,
        )
        assert list(result["forecast_name"].values) == ["src"]
        assert list(result["var_level"].values) == list(expected)
        for var_level, (rmse, acc) in expected.items():
            got = result.sel(forecast_name="src", var_level=var_level)
            np.testing.assert_allclose(
                got["rmse"].values, rmse, rtol=1e-5, equal_nan=True,
            )
            np.testing.assert_allclose(
                got["acc"].values, acc, rtol=1e-5, atol=1e-6,
                equal_nan=True,
            )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestRmseTestStyleHiresUnittest:
    r'''Isolated tests of the 1.5 degree helpers.'''

    def test_per_time_metrics_average_to_existing_definition(
            self,
            rts: ModuleType,
    ) -> None:
        r'''Per-time RMSE and ACC average to compute_rmse_and_acc.'''
        rng = np.random.default_rng(seed=SEED)
        shape = (6, 7, 5)
        truth = rng.normal(size=shape).astype(np.float32)
        clim = rng.normal(size=shape).astype(np.float32)
        forecast = rng.normal(size=shape).astype(np.float32)
        truth[2, 3, 1] = np.nan
        weights = rng.uniform(0.5, 1.5, size=5).astype(np.float32)

        rmse, acc = rts.per_time_rmse_acc(forecast, truth, clim, weights)

        ref_rmse, ref_acc = rts.compute_rmse_and_acc_numpy(
            _time_lat_lon(truth), _time_lat_lon(clim),
            _time_lat_lon(forecast), weights,
        )
        assert rmse.shape == (6,)
        assert acc.shape == (6,)
        assert rmse.mean(dtype=np.float64) == pytest.approx(
            float(ref_rmse), rel=1e-6)
        assert acc.mean(dtype=np.float64) == pytest.approx(
            float(ref_acc), rel=1e-6)

    def test_lat_weights_follow_stored_latitudes(
            self,
            rts: ModuleType,
            tmp_path: Path,
    ) -> None:
        r'''load_grid_lat_weights matches weights by lat_values.'''
        path = tmp_path / "stats.pt"
        torch.save({"lat_weights": torch.tensor([0.1, 0.2, 0.3]),
                    "lat_values": torch.tensor([90.0, 0.0, -90.0])}, path)

        weights = rts.load_grid_lat_weights(
            path, np.array([-90.0, 0.0, 90.0]),
        )

        np.testing.assert_allclose(weights, [0.3, 0.2, 0.1], rtol=1e-6)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestRmseTestStyleHiresErrors:
    r'''Error condition tests of the 1.5 degree helpers.'''

    def test_lat_weights_raise_on_unmatched_latitude(
            self,
            rts: ModuleType,
            tmp_path: Path,
    ) -> None:
        r'''load_grid_lat_weights raises when a latitude has no match.'''
        path = tmp_path / "stats.pt"
        torch.save({"lat_weights": torch.tensor([0.1, 0.2, 0.3]),
                    "lat_values": torch.tensor([-90.0, 0.0, 90.0])}, path)

        with pytest.raises(ValueError, match="differ from the lat_values"):
            rts.load_grid_lat_weights(path, np.array([-90.0, 1.0, 90.0]))

    def test_grid_reference_raises_without_hour_dimension(
            self,
            rts: ModuleType,
    ) -> None:
        r'''GridReference needs an hour dimension in the climatology.'''
        rng = np.random.default_rng(seed=SEED)
        times = pd.date_range("2020-01-01", periods=4, freq="6h")
        truth = _make_truth(rng, times)
        clim = _make_clim(rng).isel(hour=0, drop=True)

        with pytest.raises(ValueError, match="needs an 'hour'"):
            rts.GridReference(
                "fine", truth, clim, np.ones(LAT.size, np.float32),
                [("geopotential", 500.0)],
            )


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestRmseTestStyleHiresEdgeCases:
    r'''Boundary condition tests of the 1.5 degree helpers.'''

    def test_grid_reference_reorders_reversed_climatology(
            self,
            rts: ModuleType,
    ) -> None:
        r'''A north-to-south climatology is put in truth order.'''
        rng = np.random.default_rng(seed=SEED)
        times = pd.date_range("2020-01-01", periods=4, freq="6h")
        truth = _make_truth(rng, times)
        clim = _make_clim(rng)
        reversed_clim = clim.isel(latitude=slice(None, None, -1))
        weights = np.ones(LAT.size, dtype=np.float32)
        targets = [("geopotential", 500.0), ("2m_temperature", None)]
        hour_idx = np.array([0, 3])
        doy_idx = np.array([5, 300])

        straight = rts.GridReference("fine", truth, clim, weights, targets)
        flipped = rts.GridReference(
            "fine", truth, reversed_clim, weights, targets,
        )

        np.testing.assert_allclose(
            flipped.clim_fields(hour_idx, doy_idx),
            straight.clim_fields(hour_idx, doy_idx),
            rtol=0, atol=0,
        )


def test_streaming_selects_targets_before_materializing(rts, monkeypatch):
    """Unused variable/level combinations must not reach eager block arrays."""
    pytest.importorskip("dask")
    rng = np.random.default_rng(SEED)
    times = pd.date_range("2020-01-01", periods=8, freq="6h")
    truth = _make_truth(rng, times).chunk({"time": 1})
    clim = _make_clim(rng).chunk({"dayofyear": 30})
    forecast = _make_forecast(
        rng, times[:2], pd.to_timedelta([6, 12], unit="h"),
    ).chunk({"init_time": 1, "lead_time": 1})
    targets = rts.build_all_targets(forecast)
    native = rts.GridReference("fine", truth, clim, np.ones(LAT.size), targets)
    original = xr.DataArray.values
    materialized = []

    def get_values(da):
        if da.ndim >= 4:
            materialized.append(da.dims)
        return original.fget(da)

    monkeypatch.setattr(xr.DataArray, "values", property(get_values, original.fset))
    rts.evaluate_hires_source("src", forecast, targets, native, block_size=1)
    assert materialized
    assert all("target" in dims and "level" not in dims and "var_name" not in dims
               for dims in materialized), materialized


@pytest.mark.parametrize("missing", [None, "forecast", "truth", "clim", "inf", "overflow", "zero"])
def test_cached_reference_metrics_match_existing_definition(rts, missing):
    rng = np.random.default_rng(SEED)
    forecast, truth, clim = [rng.normal(size=(5, 8, 7)).astype(np.float32) for _ in range(3)]
    weights = rng.uniform(0.1, 2.0, size=7).astype(np.float32)
    if missing in {"forecast", "truth", "clim"}:
        {"forecast": forecast, "truth": truth, "clim": clim}[missing][1, 3, 2] = np.nan
    elif missing == "inf":
        forecast[1, 3, 2] = np.inf
        truth[2] = np.nan
    elif missing == "overflow":
        forecast[1, 3, 2] = np.float32(1e30)
    elif missing == "zero":
        truth[:] = clim
    with np.errstate(over="ignore", invalid="ignore"):
        expected = rts.per_time_rmse_acc(forecast, truth, clim, weights)
        reference = rts._prepare_metric_reference(truth, clim, weights)
        for selected in (slice(None), slice(1, 4)):
            got = rts.cached_rmse_acc(forecast[selected], reference, weights, selected)
            for actual, baseline in zip(got, expected):
                np.testing.assert_array_equal(actual, baseline[selected])


def test_metric_reference_cache_reuses_valid_time_and_evicts(rts):
    rng = np.random.default_rng(SEED)
    times = pd.date_range("2020-01-01", periods=8, freq="6h")
    truth, clim = _make_truth(rng, times), _make_clim(rng)
    targets = [("geopotential", 500.0), ("2m_temperature", None)]
    native = rts.GridReference("fine", truth, clim, np.ones(LAT.size), targets)
    first = native.metric_fields(2, 2, 0)
    assert native.metric_fields(2, 2, 0) is first
    np.testing.assert_array_equal(first.truth, native.truth_fields(np.array([2]))[0])
    np.testing.assert_array_equal(first.clim, native.clim_fields(np.array([2]), np.array([0]))[0])
    native.evict_before(3)
    assert not native._metric_cache


@pytest.mark.parametrize("prefetch", [False, True])
def test_forecast_block_reader_preserves_order_and_last_partial_batch(rts, prefetch):
    values = np.arange(5 * 2 * 3 * 4 * 5, dtype=np.float32).reshape(5, 2, 3, 4, 5)
    da = xr.DataArray(values, dims=("init_time", "lead_time", "target", "longitude", "latitude"))
    blocks = list(rts._iter_hires_forecast_blocks(da, 2, prefetch=prefetch))
    assert [(start, stop) for start, stop, _ in blocks] == [(0, 2), (2, 4), (4, 5)]
    np.testing.assert_array_equal(np.concatenate([block for _, _, block in blocks]), values)


def test_forecast_prefetch_keeps_only_one_batch_ahead(rts, monkeypatch):
    from threading import Event
    second_started = Event()
    starts = []
    original = rts._read_hires_forecast_block

    def read(da, start, stop):
        starts.append(start)
        if start == 2:
            second_started.set()
        return original(da, start, stop)

    monkeypatch.setattr(rts, "_read_hires_forecast_block", read)
    da = xr.DataArray(np.zeros((8, 1, 1, 2, 2), dtype=np.float32),
                      dims=("init_time", "lead_time", "target", "longitude", "latitude"))
    blocks = rts._iter_hires_forecast_blocks(da, 2, prefetch=True)
    try:
        next(blocks)
        assert second_started.wait(timeout=5)
        assert starts == [0, 2]
    finally:
        blocks.close()
    assert starts == [0, 2]


def test_forecast_prefetch_propagates_read_errors(rts, monkeypatch):
    original = rts._read_hires_forecast_block

    def read(da, start, stop):
        if start:
            raise OSError("forecast read failed")
        return original(da, start, stop)

    monkeypatch.setattr(rts, "_read_hires_forecast_block", read)
    da = xr.DataArray(np.zeros((4, 1, 1, 2, 2), dtype=np.float32),
                      dims=("init_time", "lead_time", "target", "longitude", "latitude"))
    blocks = rts._iter_hires_forecast_blocks(da, 2, prefetch=True)
    try:
        assert next(blocks)[0] == 0
        with pytest.raises(OSError, match="forecast read failed"):
            next(blocks)
    finally:
        blocks.close()
