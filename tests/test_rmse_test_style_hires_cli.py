#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Tests for evaluation/rmse_test_style_hires.py.

The script scores 1.5 degree forecasts on chosen variables with the
metrics of rmse_test_style.py, without its 5.625 degree inputs, and
merges new metrics into the saved ones.
'''

# System modules
import argparse
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Dict, Iterator, List, Tuple

# External modules
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "evaluation" / "rmse_test_style_hires.py"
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
PATCHED_NAMES = (
    "HIRES_TRUTH_DATA_PATH", "HIRES_CLIM_DATA_PATH", "HIRES_STATS_PATH",
    "HIRES_FORECAST_SOURCES", "OUTPUT_DIR", "OUTPUT_METRICS_ZARR",
    "OUTPUT_SUMMARY_CSV",
)


@pytest.fixture(scope="module")
def cli() -> ModuleType:
    r'''
    Load the script from its path.

    Returns
    -------
    ModuleType
        The ``evaluation/rmse_test_style_hires.py`` module.
    '''
    spec = importlib.util.spec_from_file_location(
        "rmse_test_style_hires_under_test", SCRIPT_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def restore_paths(cli: ModuleType) -> Iterator[None]:
    r'''Restore the module paths that a run points elsewhere.'''
    saved = {name: getattr(cli.rts, name) for name in PATCHED_NAMES}
    yield
    for name, value in saved.items():
        setattr(cli.rts, name, value)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _create_inputs(
        root: Path,
        cli: ModuleType,
        names: Tuple[str, ...] = ("fc",),
) -> Dict[str, object]:
    r'''
    Write a small truth, climatology, statistics file and forecasts.

    Parameters
    ----------
    root : Path
        Test folder.
    cli : ModuleType
        Script module, for the input file names.
    names : tuple of str, optional, default = ("fc",)
        Forecast names; each gets its own random forecast.

    Returns
    -------
    dict
        ``data_root``, ``forecasts`` (name to path), ``truth``,
        ``clim``, ``weights`` and the forecast datasets ``ds``.
    '''
    rng = np.random.default_rng(seed=SEED)
    data_root = root / "data"
    data_root.mkdir()
    times = pd.date_range("2020-12-24", periods=24, freq="6h")
    inits = pd.date_range("2020-12-24", periods=3, freq="12h")
    leads = pd.to_timedelta(np.arange(1, 5) * 6, unit="h")
    truth = xr.Dataset(
        {"truth": (
            ("time", "var_name", "level", "longitude", "latitude"),
            rng.normal(size=(len(times), 2, 2, LON.size, LAT.size))
            .astype(np.float32),
        )},
        coords={"time": times, "var_name": VAR_NAMES, "level": LEVELS,
                "longitude": LON, "latitude": LAT},
    )
    clim = xr.Dataset(
        {"climatology": (
            ("var_name", "hour", "dayofyear", "level", "longitude",
             "latitude"),
            rng.normal(size=(2, len(HOURS), 366, 2, LON.size, LAT.size))
            .astype(np.float32),
        )},
        coords={"var_name": VAR_NAMES, "hour": HOURS,
                "dayofyear": np.arange(1, 367), "level": LEVELS,
                "longitude": LON, "latitude": LAT},
    )
    weights = (np.cos(np.deg2rad(LAT)) + 0.1).astype(np.float32)
    truth.to_zarr(data_root / cli.rts.HIRES_TRUTH_DATA_PATH.name)
    clim.to_zarr(data_root / cli.rts.HIRES_CLIM_DATA_PATH.name)
    torch.save(
        {"lat_weights": torch.as_tensor(weights),
         "lat_values": torch.as_tensor(LAT)},
        data_root / cli.rts.HIRES_STATS_PATH.name,
    )
    forecasts, datasets = {}, {}
    for name in names:
        ds = xr.Dataset(
            {"truth": (FORECAST_DIMS, rng.normal(
                size=(len(inits), len(leads), 1, 2, 2, LON.size,
                      LAT.size),
            ).astype(np.float32))},
            coords={"init_time": inits, "lead_time": leads,
                    "ensemble": [0], "var_name": VAR_NAMES,
                    "level": LEVELS, "longitude": LON, "latitude": LAT},
        )
        path = root / "forecasts" / name / "forecast.zarr"
        ds.to_zarr(path)
        forecasts[name] = path
        datasets[name] = ds
    return {"data_root": data_root, "forecasts": forecasts,
            "truth": truth, "clim": clim, "weights": weights,
            "ds": datasets}


def _expected(
        cli: ModuleType,
        inputs: Dict[str, object],
        name: str,
        targets: List[Tuple[str, object]],
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    r'''RMSE and ACC by lead from the per-variable path of the script.'''
    rts = cli.rts
    truth, clim = inputs["truth"], inputs["clim"]
    forecast = inputs["ds"][name]
    plan = rts.build_alignment_plan(truth, clim, forecast)
    out = {}
    for var_name, level in targets:
        rmse, acc = rts.compute_metrics_by_lead_fast(
            rts._prepare_truth_numpy(
                rts.select_truth_var(truth, var_name, level)),
            rts._prepare_clim_numpy(
                rts.select_clim_var(clim, var_name, level)),
            rts._prepare_forecast_numpy(
                rts.select_forecast_var(forecast, var_name, level)),
            plan, inputs["weights"], forecast["lead_time"].values,
        )
        out[rts.var_level_name(var_name, level)] = (
            rmse.values, acc.values,
        )
    return out


def _args(
        inputs: Dict[str, object],
        names: Tuple[str, ...],
        var_levels: List[str],
) -> List[str]:
    r'''Command line for the given forecasts and variables.'''
    argv = ["--data-root", str(inputs["data_root"])]
    for name in names:
        argv += ["--forecast", f"{name}={inputs['forecasts'][name]}"]
    return argv + ["--var-levels", *var_levels]


def _summary(root: Path) -> pd.DataFrame:
    r'''Read the default summary CSV of a test folder.'''
    return pd.read_csv(
        root / "forecasts" / "evaluation"
        / "metrics_test_style_multi_source_hires_summary.csv"
    )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestRmseTestStyleHiresCliFunctional:
    r'''End-to-end runs of the script on small stores.'''

    def test_scores_only_requested_variables(
            self,
            cli: ModuleType,
            tmp_path: Path,
    ) -> None:
        r'''Requested variables match the per-variable path.'''
        pytest.importorskip("dask")
        inputs = _create_inputs(tmp_path, cli)

        result = cli.main(_args(
            inputs, ("fc",), ["2m_temperature@surface", "geopotential@500"],
        ))

        expected = _expected(cli, inputs, "fc", [
            ("2m_temperature", None), ("geopotential", 500.0),
        ])
        assert list(result["var_level"].values) == list(expected)
        for var_level, (rmse, acc) in expected.items():
            got = result.sel(forecast_name="fc", var_level=var_level)
            np.testing.assert_allclose(
                got["rmse"].values, rmse, rtol=1e-5, equal_nan=True,
            )
            np.testing.assert_allclose(
                got["acc"].values, acc, rtol=1e-5, atol=1e-6,
                equal_nan=True,
            )
        summary = _summary(tmp_path)
        assert set(summary["var_level"]) == set(expected)
        assert set(summary["forecast_name"]) == {"fc"}
        assert {"lead_time_hours", "acc", "rmse"} <= set(summary.columns)

    def test_later_runs_keep_saved_metrics(
            self,
            cli: ModuleType,
            tmp_path: Path,
    ) -> None:
        r'''A second run adds metrics and replaces only its own.'''
        pytest.importorskip("dask")
        inputs = _create_inputs(tmp_path, cli, names=("a", "b"))
        cli.main(_args(inputs, ("a",), ["geopotential@500"]))
        first = _summary(tmp_path)

        cli.main(_args(inputs, ("a", "b"),
                       ["geopotential@500", "geopotential@850"]))

        summary = _summary(tmp_path)
        pairs = set(zip(summary["forecast_name"], summary["var_level"]))
        assert pairs == {
            ("a", "geopotential@500"), ("a", "geopotential@850"),
            ("b", "geopotential@500"), ("b", "geopotential@850"),
        }
        keys = ["forecast_name", "var_level", "lead_time"]
        assert not summary.duplicated(keys).any()
        kept = summary[(summary["forecast_name"] == "a")
                       & (summary["var_level"] == "geopotential@500")]
        np.testing.assert_allclose(
            kept["rmse"].to_numpy(), first["rmse"].to_numpy(), rtol=1e-6,
        )

    def test_all_scores_every_variable(
            self,
            cli: ModuleType,
            tmp_path: Path,
    ) -> None:
        r'''The label all scores every variable of the forecast.'''
        pytest.importorskip("dask")
        inputs = _create_inputs(tmp_path, cli)

        result = cli.main(_args(inputs, ("fc",), ["all"]))

        assert sorted(result["var_level"].values) == [
            "2m_temperature@surface", "geopotential@500",
            "geopotential@850",
        ]


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestRmseTestStyleHiresCliUnittest:
    r'''Isolated tests of the argument helpers.'''

    @pytest.mark.parametrize("label, target", [
        ("geopotential@500", ("geopotential", 500.0)),
        ("2m_temperature@surface", ("2m_temperature", None)),
        (" temperature@850 ", ("temperature", 850.0)),
    ])
    def test_parse_var_level(
            self,
            cli: ModuleType,
            label: str,
            target: Tuple[str, object],
    ) -> None:
        r'''Labels turn into (var_name, level) targets.'''
        assert cli.parse_var_level(label) == target

    def test_parse_forecast(self, cli: ModuleType) -> None:
        r'''name=path splits into the name and a Path.'''
        assert cli._parse_forecast("det = /x/forecast.zarr") == (
            "det", Path("/x/forecast.zarr"),
        )

    def test_select_targets_keeps_order_without_repeats(
            self,
            cli: ModuleType,
            tmp_path: Path,
    ) -> None:
        r'''Targets follow the request order, duplicates dropped.'''
        inputs = _create_inputs(tmp_path, cli)

        targets = cli.select_targets(inputs["ds"]["fc"], [
            "geopotential@850", "2m_temperature@surface",
            "geopotential@850",
        ])

        assert targets == [("geopotential", 850.0),
                           ("2m_temperature", None)]

    def test_default_variables_are_the_plot_panels(
            self,
            cli: ModuleType,
    ) -> None:
        r'''Without --var-levels the eight plot panels are scored.'''
        args = cli._build_parser().parse_args(
            ["--forecast", "a=/f.zarr"],
        )
        assert args.var_levels == list(cli.DEFAULT_VAR_LEVELS)
        assert len(args.var_levels) == 8


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestRmseTestStyleHiresCliErrors:
    r'''Error conditions of the script.'''

    @pytest.mark.parametrize("label", [
        "geopotential", "@500", "geopotential@", "geopotential@abc",
    ])
    def test_parse_var_level_rejects_bad_labels(
            self,
            cli: ModuleType,
            label: str,
    ) -> None:
        r'''Malformed labels raise ValueError.'''
        with pytest.raises(ValueError):
            cli.parse_var_level(label)

    @pytest.mark.parametrize("spec", ["det", "=/x.zarr", "det="])
    def test_parse_forecast_rejects_bad_specs(
            self,
            cli: ModuleType,
            spec: str,
    ) -> None:
        r'''A forecast without name or path is rejected.'''
        with pytest.raises(argparse.ArgumentTypeError):
            cli._parse_forecast(spec)

    def test_unknown_variable_lists_available(
            self,
            cli: ModuleType,
            tmp_path: Path,
    ) -> None:
        r'''A variable absent from the forecast names the choices.'''
        inputs = _create_inputs(tmp_path, cli)

        with pytest.raises(ValueError, match="Available"):
            cli.select_targets(inputs["ds"]["fc"], ["temperature@500"])

    def test_missing_climatology_raises(
            self,
            cli: ModuleType,
            tmp_path: Path,
    ) -> None:
        r'''A missing 1.5 degree input stops the run.'''
        inputs = _create_inputs(tmp_path, cli)
        clim_path = (
            inputs["data_root"] / cli.rts.HIRES_CLIM_DATA_PATH.name
        )
        clim_path.rename(clim_path.with_name("moved.zarr"))

        with pytest.raises(FileNotFoundError, match="climatology"):
            cli.main(_args(inputs, ("fc",), ["geopotential@500"]))

    def test_repeated_forecast_name_raises(
            self,
            cli: ModuleType,
            tmp_path: Path,
    ) -> None:
        r'''Two forecasts with one name are rejected.'''
        inputs = _create_inputs(tmp_path, cli)
        path = inputs["forecasts"]["fc"]

        with pytest.raises(ValueError, match="repeat"):
            cli.run(inputs["data_root"], [("fc", path), ("fc", path)],
                    ["geopotential@500"], tmp_path / "out")


# -----------------------------------------------------------
# Edge case tests
# -----------------------------------------------------------

class TestRmseTestStyleHiresCliEdgeCases:
    r'''Boundary inputs of the script.'''

    def test_empty_variable_list_raises(
            self,
            cli: ModuleType,
            tmp_path: Path,
    ) -> None:
        r'''An empty variable list is rejected.'''
        inputs = _create_inputs(tmp_path, cli)

        with pytest.raises(ValueError, match="at least one"):
            cli.select_targets(inputs["ds"]["fc"], [])

    def test_no_forecast_raises(
            self,
            cli: ModuleType,
            tmp_path: Path,
    ) -> None:
        r'''run without forecasts is rejected.'''
        with pytest.raises(ValueError, match="at least one"):
            cli.run(tmp_path, [], ["geopotential@500"], tmp_path)
