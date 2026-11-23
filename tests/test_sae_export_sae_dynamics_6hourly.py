# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/export_sae_dynamics_6hourly.py.

Covers the lead days an export window holds, the export times, the
fields read by variable name and level, the units of geopotential and
winds, the field, Day-0 and wind-unit checks, and end-to-end exports of
every case of synthetic swap runs chosen with ``--init-group``,
``--inits`` and ``--gammas``.  The runs are written by the swap code
itself from a packed analysis store, a forecast stub adding a fixed
increment and a hook stub scaling that increment, so the export must
reproduce their daily Z500.  A stored daily Z500 changed by 5 gpm in
one case stops the export before anything is written.
'''

# System modules
import argparse
import hashlib
import json
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

# Internal modules
from evaluation.sae import export_sae_dynamics_6hourly as export
from evaluation.sae import feature_modification_european_blocking as fmod
from evaluation.sae import feature_swap_maintenance_european_blocking as fswap
from evaluation.sae import (
    plot_european_blocking_heatwave_forecast_leads as blocking,
)
from evaluation.sae import plot_sae_single_feature as single


G = blocking.STANDARD_GRAVITY
INIT = pd.Timestamp("2021-05-29")
SECOND_INIT = pd.Timestamp("2021-06-16")
INDUCTION_INIT = pd.Timestamp("2020-08-18")
LONGITUDE = np.arange(8) * 45.0
LATITUDE = np.array([-60.0, -20.0, 20.0, 60.0])
# Channels and levels in no particular order: the export looks them up.
VAR_NAMES = ["u_component_of_wind", "geopotential", "temperature",
             "v_component_of_wind"]
LEVELS = np.array([500, 700, 250, 300, 600])
HEIGHTS = {500: 5500.0, 250: 10300.0, 300: 9100.0, 600: 4200.0,
           700: 3000.0}
# Change of every channel per analysis time and per forecast step.
ANALYSIS_STEP = np.array([0.05, G * 1.0, 0.0, -0.05])
FORECAST_STEP = np.array([0.1, G * 2.0, 0.0, 0.1])
# The hook stub scales the forecast step by 1 + HOOK_BOOST * gamma.
HOOK_BOOST = 10.0
# The default runs swap the top 10 features of each colour.
SUPPRESSION_RUN = ("lead1_from-blocking-day-minus1_amplify-blue10_zero-red10"
                   "_region_nosplit_lifecycle")
INDUCTION_RUN = ("lead1_from-non-blocking_amplify-red10_zero-blue10_region"
                 "_nosplit_lifecycle")
BLUE = [4643, 7498, 7132, 499, 3662, 864, 3525, 5477, 4360, 390]
RED = [3765, 599, 4853, 5877, 3107, 7306, 7541, 5252, 5881, 1418]
# Swap runs by starting group, as --init-group finds them.
RUNS = {
    "blocking": {"name": SUPPRESSION_RUN, "inits": [INIT, SECOND_INIT],
                 "gammas": (0.01, 0.05, 0.1),
                 "amplified": ("blue", BLUE),
                 "zeroed": ("red", RED)},
    "non_blocking": {"name": INDUCTION_RUN, "inits": [INDUCTION_INIT],
                     "gammas": (0.005, 0.01, 0.05),
                     "amplified": ("red", RED),
                     "zeroed": ("blue", BLUE)},
}
SUPPRESSION_SOURCES = ["analysis", "original", "swap,gamma=0.01",
                       "swap,gamma=0.05", "swap,gamma=0.1"]
TM_SETTINGS = {"ghgs_threshold": 0.0, "ghgn_threshold": -10.0,
               "sector_lon_min": 0.0, "sector_lon_max": 60.0,
               "min_blocked_cells": 2, "zonal_width": "cells"}
DAILY_MEAN = argparse.Namespace(step_hours=6, lead_sampling="daily-mean")


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _NetworkStub:
    r'''Forecast step: the state plus a fixed increment per channel.

    While a hook stub is open the increment is scaled by
    ``1 + boost``.
    '''

    state_key = "states"

    def __init__(self) -> None:
        increment = np.broadcast_to(
            FORECAST_STEP[:, None, None, None],
            (len(VAR_NAMES), LEVELS.size, LONGITUDE.size, LATITUDE.size),
        )
        self.increment = torch.as_tensor(increment.astype(np.float32))
        self.boost = 0.0
        self.network = self

    def __call__(self, **inputs: torch.Tensor) -> torch.Tensor:
        r'''Next state of the packed input.'''
        return inputs[self.state_key] + self.increment * (1.0 + self.boost)


class _ModelStub:
    r'''Forecast wrapper of the network stub, on the CPU.'''

    def __init__(self, network: _NetworkStub) -> None:
        self.module = network
        self.device = "cpu"


class _ScalingStub:
    r'''RegionalFeatureScaling stand-in boosting the network while open.'''

    def __init__(
            self,
            network: _NetworkStub,
            sae: object,
            mean: object,
            scale: float,
            feature_indices: list[int],
            token_mask: np.ndarray,
            gamma: float = 0.0,
            zero_indices: list[int] | None = None,
            layer_index: int = 7,
            steps_per_forecast: int | None = None,
            active_steps: int | None = None,
    ) -> None:
        self.network = network
        self.gamma = float(gamma)
        modified_steps = (int(steps_per_forecast) if active_steps is None
                          else min(int(active_steps),
                                   int(steps_per_forecast)))
        self.n_forced = (modified_steps
                         * int(np.asarray(token_mask).sum())
                         * len(feature_indices))

    def __enter__(self) -> "_ScalingStub":
        r'''Boost the forecast step by the gamma of the hook.'''
        self.network.boost = HOOK_BOOST * self.gamma
        return self

    def __exit__(self, *exc: object) -> None:
        r'''Remove the boost.'''
        self.network.boost = 0.0

    def forcing_summary(self) -> dict:
        r'''Token-steps forced, as the hook reports them.'''
        return {"n_forced_token_steps": self.n_forced,
                "share_originally_active": 0.5}


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_store_times() -> pd.DatetimeIndex:
    r'''6-hourly analysis times from Day -2 to Day +9 of every case.'''
    times = pd.DatetimeIndex([])
    for spec in RUNS.values():
        for init in spec["inits"]:
            times = times.append(pd.date_range(
                init - pd.Timedelta(days=2), init + pd.Timedelta(days=9),
                freq=pd.Timedelta(hours=6),
            ))
    return times.unique().sort_values()


def _make_base() -> np.ndarray:
    r'''Analysis state of the first store time, (var, level, lon, lat).'''
    pattern = (np.sin(np.radians(LONGITUDE))[:, None]
               * np.cos(np.radians(LATITUDE))[None, :])
    base = np.zeros((len(VAR_NAMES), LEVELS.size, LONGITUDE.size,
                     LATITUDE.size))
    for index, level in enumerate(LEVELS):
        base[0, index] = 10.0 + 5.0 * pattern
        base[1, index] = G * (HEIGHTS[int(level)] + 30.0 * pattern)
        base[2, index] = 250.0
        base[3, index] = 2.0 * pattern
    return base


def _analysis_state(index: int) -> np.ndarray:
    r'''Analysis state of the store time ``index``, float32.'''
    state = _make_base() + index * ANALYSIS_STEP[:, None, None, None]
    return state.astype(np.float32)


def _store_index(time: pd.Timestamp) -> int:
    r'''Index of ``time`` in the synthetic store.'''
    return int(np.flatnonzero(_make_store_times() == time)[0])


def _expected_field(state: np.ndarray, name: str) -> np.ndarray:
    r'''Field ``name`` of a packed state, (latitude, longitude).'''
    role, level = export.FIELDS[name]
    channel = {"z": 1, "u": 0, "v": 3}[role]
    values = state[channel, list(LEVELS).index(int(level))].astype(float)
    return (values / G if role == "z" else values).T


def _create_store(path: pathlib.Path) -> pathlib.Path:
    r'''Packed analysis store with the attributes of the real one.'''
    times = _make_store_times()
    truth = np.stack([_analysis_state(index) for index in range(times.size)])
    xr.Dataset(
        {"truth": (("time", "var_name", "level", "longitude", "latitude"),
                   truth, {"units": "m**2 s**-2",
                           "standard_name": "geopotential",
                           "long_name": "Geopotential",
                           "short_name": "z"})},
        coords={"time": times, "var_name": VAR_NAMES, "level": LEVELS,
                "longitude": LONGITUDE, "latitude": LATITUDE},
    ).to_netcdf(path)
    return path


def _open_netcdf_store(path: pathlib.Path) -> tuple[xr.Dataset, str]:
    r'''Stand-in for _open_analysis on the NetCDF store.'''
    return xr.open_dataset(path), "truth"


def _make_run_args(
        store: pathlib.Path,
        swap_dir: pathlib.Path,
        group: str,
) -> argparse.Namespace:
    r'''Arguments of a swap run on the synthetic store.'''
    return argparse.Namespace(
        **TM_SETTINGS, init_group=group, lead=1, n_top=len(BLUE),
        blocking_inits="pre-onset", input=str(store),
        variable="geopotential", level=500.0, z500_units="auto",
        incomplete_days="error", max_lead_days=7, step_hours=6,
        lead_sampling="daily-mean", layer_index=7, scope="region",
        token_region=[0.0, 60.0, 35.0, 85.0],
        cache_dir=str(swap_dir.parent / "cache"),
        dict_name="dict_m8192_k128", sae_checkpoint="sae_best.pt",
        meta_path=None, gammas=list(RUNS[group]["gammas"]),
        variants=["swap"],
    )


def _create_run(
        swap_dir: pathlib.Path,
        store: pathlib.Path,
        group: str,
) -> pathlib.Path:
    r'''A swap run written by the swap code from the synthetic store.'''
    spec = RUNS[group]
    directory = swap_dir / spec["name"]
    directory.mkdir(parents=True)
    inits = spec["inits"]
    run_args = _make_run_args(store, swap_dir, group)
    model = single._load_forecast()
    dataset, state_key = single._open_analysis(store)
    truth = blocking.load_z500(store, "geopotential", 500.0, "auto",
                               min(inits) - pd.Timedelta(days=1),
                               max(inits) + pd.Timedelta(days=8))
    units = truth.attrs["source_units"]
    mask = fswap._token_mask(run_args)
    labels = [f"swap,gamma={gamma:g}" for gamma in spec["gammas"]]
    fields, tokens, rows = {}, [], []
    for init in inits:
        daily = {
            "analysis": blocking.sample_lead_days(truth, init, 7,
                                                  "daily-mean"),
            "original": fmod.modified_forecast(
                model, dataset, state_key, init, run_args, units,
            )[0],
        }
        for label, gamma in zip(labels, spec["gammas"]):
            daily[label], info = fswap.scaled_forecast(
                model, dataset, state_key, init, run_args, units,
                ("sae", "mean", 1.0), spec["amplified"][1],
                spec["zeroed"][1], gamma, mask,
            )
            tokens.append({"init_date": init, "source": label,
                           "gamma": gamma, "zeroed": True, **info})
        for source, field in daily.items():
            fields.setdefault(source, []).append(np.asarray(field.values))
            rows += [{"init_date": init, "source": source,
                      "lead_days": lead,
                      "valid_date": init + pd.Timedelta(days=lead),
                      "finite": True, "european_blocking_day": False}
                     for lead in range(8)]
    dataset.close()
    fmod._stack_fields(fields, inits, daily["original"]).to_netcdf(
        directory / "daily_z500.nc",
    )
    pd.DataFrame(tokens).to_csv(directory / "modified_tokens.csv",
                                index=False)
    pd.DataFrame(rows).to_csv(directory / "lead_diagnostics.csv",
                              index=False)
    (directory / "run_parameters.json").write_text(json.dumps({
        "feature_set": "lead1",
        "amplified": {"colour": spec["amplified"][0],
                      "features": spec["amplified"][1]},
        "zeroed": {"colour": spec["zeroed"][0],
                   "features": spec["zeroed"][1]},
        "settings": [{"source": label, "gamma": gamma, "zeroed": True}
                     for label, gamma in zip(labels, spec["gammas"])],
        "start_lead": 1,
        "n_modified_tokens": int(mask.sum()),
        "inits": [f"{init:%Y-%m-%d}" for init in inits],
        "arguments": vars(run_args),
    }))
    return directory


def _setup(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
) -> pathlib.Path:
    r'''Both synthetic swap runs, the model, store and hook stubbed.'''
    store = _create_store(tmp_path / "analysis.nc")
    model = _ModelStub(_NetworkStub())
    checkpoint = tmp_path / "best.ckpt"
    checkpoint.write_bytes(b"weights")
    dictionary = tmp_path / "cache" / "dict_m8192_k128"
    dictionary.mkdir(parents=True)
    (dictionary / "sae_best.pt").write_bytes(b"sae")
    (tmp_path / "cache" / "train_meta.npz").write_bytes(b"meta")
    monkeypatch.setattr(single, "_load_forecast", lambda: model)
    monkeypatch.setattr(single, "_open_analysis", _open_netcdf_store)
    monkeypatch.setattr(single, "CKPT_PATH", checkpoint)
    monkeypatch.setattr(fswap, "RegionalFeatureScaling", _ScalingStub)
    monkeypatch.setattr(fmod, "load_dictionary",
                        lambda args, device: ("sae", "mean", 1.0))
    monkeypatch.setattr(export, "_meta_info",
                        lambda path: {"cache_checkpoint": str(checkpoint)})
    swap_dir = tmp_path / "swap"
    for group in RUNS:
        _create_run(swap_dir, store, group)
    return swap_dir


def _main(swap_dir: pathlib.Path, *extra: str) -> pathlib.Path:
    r'''Run main on the synthetic swap runs.'''
    return export.main(["--swap-dir", str(swap_dir), *extra])


def _make_export(steered_offset: float = 0.5) -> xr.Dataset:
    r'''Three sources sharing step 0; the steered one drifts after it.'''
    n_steps = export.N_EXPORT_STATES
    steps = np.arange(n_steps, dtype=float)[None, None, :, None, None]
    slopes = np.array([0.3, 0.2, 0.2])[None, :, None, None, None]
    fields = {}
    for name, (role, level) in export.FIELDS.items():
        base = (HEIGHTS[int(level)] if role == "z" else 10.0)
        values = base + steps * slopes + np.zeros((1, 3, n_steps, 2, 3))
        values[:, 2] += steered_offset * steps[:, 0]
        units = export.HEIGHT_UNITS if role == "z" else export.WIND_UNITS
        fields[name] = (export.EXPORT_DIMS, values,
                        {"units": units, "role": role,
                         "pressure_level_hpa": level})
    return xr.Dataset(fields, coords={
        "init": [INIT], "source": ["analysis", "original", "swap,gamma=0.1"],
        "time": np.arange(n_steps), "latitude": [0.0, 30.0],
        "longitude": [0.0, 45.0, 90.0],
    })


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestExportDynamicsFunctional:
    r'''End-to-end exports of the synthetic swap runs.'''

    def test_main_exports_every_case_of_the_run(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''The default run gives every case and gamma in one file.'''
        swap_dir = _setup(tmp_path, monkeypatch)

        path = _main(swap_dir)

        assert path == (swap_dir / SUPPRESSION_RUN / "sae_dynamics"
                        / export.OUTPUT_FILE)
        assert (path.parent / export.CHECK_FILE).is_file()
        assert not (path.parent / export.PARTIAL_FILE).exists()
        with xr.open_dataset(path, decode_timedelta=True) as data:
            assert list(pd.DatetimeIndex(data["init"].values)) == [
                INIT, SECOND_INIT]
            assert [str(name) for name in data["source"].values] == (
                SUPPRESSION_SOURCES)
            for name in export.FIELDS:
                assert data[name].dims == export.EXPORT_DIMS
                assert data[name].shape == (2, 5, 32, 4, 8)
            valid = pd.DatetimeIndex(data["valid_time"].values[1])
            assert valid[0] == SECOND_INIT
            assert valid[-1] == (SECOND_INIT
                                 + pd.Timedelta(days=7, hours=18))
            assert data.attrs["experiment"] == "blocking suppression"

    def test_init_group_non_blocking_exports_the_induction_run(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--init-group non_blocking finds and exports the other run.'''
        swap_dir = _setup(tmp_path, monkeypatch)

        path = _main(swap_dir, "--init-group", "non_blocking")

        assert path.parent.parent.name == INDUCTION_RUN
        with xr.open_dataset(path, decode_timedelta=True) as data:
            assert list(pd.DatetimeIndex(data["init"].values)) == [
                INDUCTION_INIT]
            np.testing.assert_allclose(data["gamma"].values[2:],
                                       [0.005, 0.01, 0.05])
            labels = [str(name) for name in data["source_label"].values]
            assert labels[:3] == ["ERA5", "Original",
                                  "Steered (gamma=0.005)"]
            assert data.attrs["experiment"] == "blocking induction"

    def test_export_holds_32_utc_states_and_field_units(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Every case holds 32 UTC states; fields carry their units.'''
        swap_dir = _setup(tmp_path, monkeypatch)

        path = _main(swap_dir)

        with xr.open_dataset(path, decode_timedelta=True) as data:
            np.testing.assert_array_equal(data["lead_hours"].values,
                                          np.arange(32) * 6)
            for row, init in enumerate((INIT, SECOND_INIT)):
                valid = pd.DatetimeIndex(data["valid_time"].values[row])
                assert valid.equals(export.export_times(init))
            assert data["z300"].attrs["units"] == "m"
            assert data["v500"].attrs["units"] == "m s-1"
            assert data["u300"].attrs["pressure_level_hpa"] == 300.0
            for name in ("u250", "v250"):
                assert data[name].dims == export.EXPORT_DIMS
                assert data[name].attrs["units"] == "m s-1"
                assert data[name].attrs["pressure_level_hpa"] == 250.0

    def test_export_values_follow_analysis_and_rollouts(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''ERA5 is the analysis at each time, the forecasts the rollouts.'''
        swap_dir = _setup(tmp_path, monkeypatch)
        first = _store_index(SECOND_INIT)
        start = _analysis_state(first).astype(float)
        step = FORECAST_STEP[:, None, None, None]

        path = _main(swap_dir)

        with xr.open_dataset(path, decode_timedelta=True) as data:
            case = data.sel(init=SECOND_INIT)
            for n in (0, 1, 31):
                expected = {
                    "analysis": _analysis_state(first + n),
                    "original": start + n * step,
                    "swap,gamma=0.05": start + n * step * (
                        1.0 + HOOK_BOOST * 0.05),
                }
                for source, state in expected.items():
                    for name in export.FIELDS:
                        np.testing.assert_allclose(
                            case[name].sel(source=source).values[n],
                            _expected_field(state, name), atol=0.05,
                        )
            for name in export.FIELDS:
                values = case[name].isel(time=0).values
                np.testing.assert_array_equal(
                    values[1:], np.broadcast_to(values[0],
                                                values[1:].shape),
                )

    def test_checks_record_reproduction_and_provenance(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''The record holds, per case, Z500 gaps, Day 0 and the hook.'''
        swap_dir = _setup(tmp_path, monkeypatch)
        parameters = swap_dir / SUPPRESSION_RUN / "run_parameters.json"

        path = _main(swap_dir)

        record = json.loads((path.parent / export.CHECK_FILE).read_text())
        cases, provenance = record["checks"]["cases"], record["provenance"]
        assert sorted(cases) == ["2021-05-29", "2021-06-16"]
        for report in cases.values():
            reproduction = report["z500_reproduction"]
            assert reproduction["exported_states"]["lead_days"] == list(
                range(8))
            assert reproduction["full_rollout"]["lead_days"] == list(
                range(8))
            for part in ("exported_states", "full_rollout"):
                gaps = reproduction[part]["max_abs_difference_gpm"]
                assert sorted(gaps) == sorted(SUPPRESSION_SOURCES)
                assert max(gaps.values()) < 1.0e-2
            assert set(report["day0"]["first_modified_step"].values()) == {
                1}
            hook = report["hook"]
            assert (hook["stored"]["swap,gamma=0.1"]["n_forced_token_steps"]
                    == hook["rerun"]["swap,gamma=0.1"][
                        "n_forced_token_steps"])
        assert "mean of steps 0-3" in record["day0_meaning"]
        assert provenance["inits"] == ["2021-05-29", "2021-06-16"]
        assert (provenance["files"]["run_parameters"]["sha256"]
                == hashlib.sha256(parameters.read_bytes()).hexdigest())
        assert provenance["intervention"]["amplified"]["features"] == BLUE
        assert provenance["intervention"]["forward_calls_per_rollout"] == 31
        assert provenance["forecast_model"]["checkpoint"] == str(
            tmp_path / "best.ckpt")
        with xr.open_dataset(path, decode_timedelta=True) as data:
            summary = json.loads(data.attrs["checks"])
            assert sorted(summary["cases"]) == sorted(cases)
            assert data.attrs["day0_meaning"] == record["day0_meaning"]
            assert json.loads(data.attrs["provenance"])["run_dir"] == str(
                (swap_dir / SUPPRESSION_RUN).resolve())

    def test_inits_and_gammas_keep_a_subset(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--inits and --gammas export only the chosen case and gamma.'''
        swap_dir = _setup(tmp_path, monkeypatch)

        path = _main(swap_dir, "--inits", "2021-06-16", "--gammas", "0.05")

        with xr.open_dataset(path, decode_timedelta=True) as data:
            assert list(pd.DatetimeIndex(data["init"].values)) == [
                SECOND_INIT]
            assert [str(name) for name in data["source"].values] == [
                "analysis", "original", "swap,gamma=0.05"]


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestExportDynamicsUnittest:
    r'''Isolated tests of the times, fields, units and Day-0 check.'''

    def test_default_run_swaps_the_top_ten_features(self) -> None:
        r'''Without --n-top the export reads the top-10 swap run.'''
        args = export.build_parser().parse_args([])

        assert args.n_top == export.DEFAULT_N_TOP == 10

    def test_covered_lead_days_follow_the_sampling(self) -> None:
        r'''32 states hold complete daily means for lead days 0-7.'''
        assert export.covered_lead_days(29, 6, "daily-mean") == 6
        assert export.covered_lead_days(29, 6, "instant") == 7
        assert export.covered_lead_days(32, 6, "daily-mean") == 7

    def test_export_times_are_six_hourly_to_day_seven(self) -> None:
        r'''export_times gives 32 times through Day +7 18 UTC.'''
        times = export.export_times(INDUCTION_INIT)

        assert len(times) == 32
        assert times[1] - times[0] == pd.Timedelta(hours=6)
        assert times[-1] == pd.Timestamp("2020-08-25 18:00")

    def test_export_contract_includes_250_hpa_and_complete_day7(self) -> None:
        r'''The common time axis and 250 hPa winds meet the WAF contract.'''
        assert export.N_EXPORT_STATES == 32
        assert export.FIELDS["u250"] == ("u", 250.0)
        assert export.FIELDS["v250"] == ("v", 250.0)
        old = {"z300", "u300", "v300", "z500", "u500", "v500",
               "z600", "u600", "v600", "z700", "u700", "v700"}
        assert old <= set(export.FIELDS)

    def test_state_fields_read_channels_by_name_and_level(self) -> None:
        r'''Each field comes from its variable and level, not position.'''
        state = np.zeros((len(VAR_NAMES), LEVELS.size, LONGITUDE.size,
                          LATITUDE.size), dtype=np.float32)
        for channel in range(len(VAR_NAMES)):
            for index, level in enumerate(LEVELS):
                state[channel, index] = 1000.0 * channel + level
        units = export.resolve_units({"units": "m"}, "gpm")
        specs = export.field_specs(argparse.Namespace(
            variable="geopotential"))

        fields = export.state_fields([state], VAR_NAMES, LEVELS, specs,
                                     units, export.export_times(INIT, 1),
                                     LONGITUDE, LATITUDE)

        assert fields["z500"].dims == ("time", "latitude", "longitude")
        np.testing.assert_allclose(fields["z500"].values, 1500.0)
        np.testing.assert_allclose(fields["u300"].values, 300.0)
        np.testing.assert_allclose(fields["v500"].values, 3500.0)
        np.testing.assert_allclose(fields["z700"].values, 1700.0)
        np.testing.assert_allclose(fields["u600"].values, 600.0)

    def test_fields_hold_the_500_700_hpa_layer(self) -> None:
        r'''Z, U and V are exported at 500, 600 and 700 hPa, with ranges.'''
        held = {(role, level) for role, level in export.FIELDS.values()}

        for level in (500.0, 600.0, 700.0):
            assert {("z", level), ("u", level), ("v", level)} <= held
            low, high = export.HEIGHT_RANGES[level]
            assert low < HEIGHTS[int(level)] < high

    def test_state_fields_divide_geopotential_by_gravity(self) -> None:
        r'''Geopotential in m2 s-2 becomes geopotential height in m.'''
        state = _analysis_state(0)
        units = export.resolve_units({"units": "m**2 s**-2",
                                      "standard_name": "geopotential"},
                                     "geopotential")
        specs = export.field_specs(argparse.Namespace(
            variable="geopotential"))

        fields = export.state_fields([state], VAR_NAMES, LEVELS, specs,
                                     units, export.export_times(INIT, 1),
                                     LONGITUDE, LATITUDE)

        np.testing.assert_allclose(fields["z300"].values[0],
                                   _expected_field(state, "z300"),
                                   rtol=1.0e-6)
        assert fields["z300"].attrs["conversion"] == (
            "divided by g = 9.80665 m s-2")

    def test_resolve_units_records_where_wind_units_come_from(self) -> None:
        r'''Winds follow the convention unless metadata names them.'''
        units = export.resolve_units({"units": "m**2 s**-2",
                                      "standard_name": "geopotential"},
                                     "geopotential")
        own = export._wind_units({"standard_name": "eastward_wind",
                                  "units": "m s**-1"}, "u")

        assert units["u"]["units_source"].startswith("convention")
        assert units["v"]["units"] == "m s-1"
        assert own["units_source"] == "metadata"

    def test_check_day_zero_finds_the_first_modified_step(self) -> None:
        r'''The steered source first differs at step 1, lead 6 h.'''
        report = export._check_day_zero(_make_export(),
                                        ["swap,gamma=0.1"], DAILY_MEAN)

        assert report["first_modified_step"] == {"swap,gamma=0.1": 1}
        assert report["first_modified_lead_hours"] == {"swap,gamma=0.1": 6}
        assert "mean of steps 0-3" in report["meaning"]


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestExportDynamicsErrors:
    r'''Refused runs, options and fields.'''

    def test_changed_daily_z500_stops_before_writing(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A case whose stored Z500 moved 5 gpm stops the whole export.'''
        swap_dir = _setup(tmp_path, monkeypatch)
        stored_path = swap_dir / SUPPRESSION_RUN / "daily_z500.nc"
        with xr.open_dataset(stored_path) as stored:
            changed = stored.load()
        values = changed["swap,gamma=0.05"].values.copy()
        values[1, 3] += 5.0
        changed["swap,gamma=0.05"] = (changed["swap,gamma=0.05"].dims,
                                      values)
        changed.to_netcdf(stored_path)

        with pytest.raises(export.jet.ReproductionMismatch,
                           match="2021-06-16 swap,gamma=0.05: up to 5 gpm"):
            _main(swap_dir)

        output = swap_dir / SUPPRESSION_RUN / export.OUTPUT_SUBDIR
        assert not (output / export.OUTPUT_FILE).exists()
        assert not (output / export.PARTIAL_FILE).exists()

    def test_existing_export_is_kept_without_overwrite(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''An export stays, and no model loads, without --overwrite.'''
        swap_dir = _setup(tmp_path, monkeypatch)
        _main(swap_dir, "--inits", "2021-05-29")

        def _refuse() -> None:
            raise AssertionError("the model was loaded")

        monkeypatch.setattr(single, "_load_forecast", _refuse)

        with pytest.raises(FileExistsError, match="--overwrite"):
            _main(swap_dir)

    def test_gamma_absent_from_the_run_is_refused(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A --gammas value the run does not hold is refused.'''
        swap_dir = _setup(tmp_path, monkeypatch)

        with pytest.raises(ValueError, match="are not in"):
            _main(swap_dir, "--gammas", "0.3")

    def test_negative_tolerance_is_refused(self) -> None:
        r'''A negative --z500-tolerance is refused before any run.'''
        with pytest.raises(ValueError, match=">= 0"):
            export.main(["--z500-tolerance", "-1"])

    def test_validate_run_needs_six_hourly_steps(self) -> None:
        r'''A run of 3-hourly steps cannot give the 6-hourly export.'''
        run_args = argparse.Namespace(step_hours=3, max_lead_days=7,
                                      level=500.0,
                                      lead_sampling="daily-mean")

        with pytest.raises(ValueError, match="6-hourly"):
            export._validate_run(run_args, pathlib.Path("run"))

    def test_check_fields_rejects_nonfinite_values(self) -> None:
        r'''A NaN in a steered field names that source.'''
        data = _make_export()
        data["u300"].values[0, 2, 5, 0, 0] = np.nan

        with pytest.raises(export.ExportCheckError,
                           match=r"non-finite in \['swap,gamma=0.1'\]"):
            export._check_fields(data)

    def test_check_fields_rejects_unconverted_geopotential(self) -> None:
        r'''Z500 left in m2 s-2 lies outside the plausible heights.'''
        data = _make_export()
        data["z500"].values[...] *= G

        with pytest.raises(export.ExportCheckError, match="plausible"):
            export._check_fields(data)

    def test_check_day_zero_rejects_a_hook_without_effect(self) -> None:
        r'''A steered forecast equal to the original is refused.'''
        data = _make_export(steered_offset=0.0)

        with pytest.raises(export.ExportCheckError, match="no effect"):
            export._check_day_zero(data, ["swap,gamma=0.1"], DAILY_MEAN)

    def test_wind_units_reject_other_units(self) -> None:
        r'''A wind whose metadata gives km h-1 is refused.'''
        with pytest.raises(ValueError, match="not m s-1"):
            export._wind_units({"standard_name": "eastward_wind",
                                "units": "km h-1"}, "u")


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestExportDynamicsEdgeCases:
    r'''Output placement, overwriting and attribute encoding.'''

    def test_output_dir_places_the_export_by_run_name(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--output-dir writes <dir>/<run>/ and leaves the run alone.'''
        swap_dir = _setup(tmp_path, monkeypatch)

        path = _main(swap_dir, "--init-group", "non_blocking",
                     "--output-dir", str(tmp_path / "out"))

        assert path == tmp_path / "out" / INDUCTION_RUN / export.OUTPUT_FILE
        assert not (swap_dir / INDUCTION_RUN
                    / export.OUTPUT_SUBDIR).exists()

    def test_overwrite_replaces_an_export(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--overwrite replaces a one-case export by every case.'''
        swap_dir = _setup(tmp_path, monkeypatch)
        first = _main(swap_dir, "--inits", "2021-05-29")

        second = _main(swap_dir, "--overwrite")

        assert second == first
        with xr.open_dataset(second, decode_timedelta=True) as data:
            assert data.sizes["init"] == 2

    def test_netcdf_attrs_encode_nested_values(self) -> None:
        r'''Flags become 0/1, number lists arrays, the rest JSON.'''
        attrs = export._netcdf_attrs({"flag": True,
                                      "levels": [300.0, 500.0],
                                      "nested": {"gap": np.nan}})

        assert attrs["flag"] == 1
        np.testing.assert_allclose(attrs["levels"], [300.0, 500.0])
        assert json.loads(attrs["nested"]) == {"gap": None}
