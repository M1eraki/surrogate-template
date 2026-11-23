# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/analyze_sae_jet_structure.py.

Covers the 300 hPa wind loading, the linking of cores into branches
(parallel jets, gaps, jumps), the axis geometry, branch matching, split
jets against tilted jets, the pointwise split comparison, region
indices and their changes, and an end-to-end run on a synthetic swap
run whose steered jet moves north and splits over Europe.
'''

# System modules
import argparse
import json
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import analyze_blocking_meridional_gradient as gradient
from evaluation.sae import analyze_sae_jet_response as jet
from evaluation.sae import analyze_sae_jet_structure as structure


LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625
INIT = pd.Timestamp("2021-06-30")
STEERED = "swap,gamma=0.1"
SOURCES = ("analysis", "original", STEERED)
N_LEADS = 3
TM_SETTINGS = {"ghgs_threshold": 0.0, "ghgn_threshold": -10.0,
               "sector_lon_min": 0.0, "sector_lon_max": 60.0,
               "min_blocked_cells": 2, "zonal_width": "cells"}
DIMS = ("init", "source", "lead", "latitude", "longitude")


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _config(**changes: object) -> argparse.Namespace:
    r'''Parser defaults with ``changes`` applied.'''
    config = structure.build_parser().parse_args([])
    for key, value in changes.items():
        setattr(config, key, value)
    return config


def _jet(centre: float, speed: float = 35.0) -> np.ndarray:
    r'''Gaussian U profile of one jet.'''
    return speed * np.exp(-((LATITUDE - centre) / 7.0) ** 2)


def _make_u(identical: bool = False) -> np.ndarray:
    r'''U300: a 47 N jet; the steered one 5 deg north, split over Europe.'''
    lon = (LONGITUDE + 180.0) % 360.0 - 180.0
    u = np.zeros((1, len(SOURCES), N_LEADS, LATITUDE.size, LONGITUDE.size))
    u[:] = _jet(47.0)[:, None]
    if not identical:
        u[0, 2] = _jet(52.0)[:, None]
        europe = (lon >= 0.0) & (lon <= 45.0)
        u[0, 2, 1:, :, europe] += _jet(68.0, 30.0)[None, None, :]
    return u


def _make_fields(identical: bool = False) -> xr.Dataset:
    r'''Saved jet fields: 250 hPa winds and 300 hPa u_series, v_series.'''
    u = _make_u(identical)
    lat = LATITUDE[None, None, None, :, None]
    ridge = 400.0 * np.exp(-((lat - 60.0) / 10.0) ** 2)
    z500 = 5900.0 - 6.0 * lat + ridge + 0.0 * u
    coords = {"init": [INIT], "source": list(SOURCES),
              "lead": np.arange(N_LEADS), "latitude": LATITUDE,
              "longitude": LONGITUDE}
    fields = xr.Dataset({
        "z500": (DIMS, z500), "u": (DIMS, 0.9 * u), "v": (DIMS, 0.0 * u),
        "u_series": (DIMS, u), "v_series": (DIMS, 0.0 * u),
    }, coords=coords)
    fields.attrs.update({"level_hpa": 250.0, "series_level_hpa": 300.0})
    return fields


def _winds(identical: bool = False) -> xr.Dataset:
    r'''300 hPa winds as load_winds returns them.'''
    fields = _make_fields(identical)
    winds = xr.Dataset({
        name: jet.blocking._to_display_longitude(fields[f"{name}_series"])
        for name in ("u", "v")})
    winds["ws"] = np.hypot(winds["u"], winds["v"])
    winds.attrs["level_hpa"] = 300.0
    return winds


def _stored_rows(fields: xr.Dataset) -> pd.DataFrame:
    r'''Lead diagnostics with the TM classification of the Z500.'''
    tm = argparse.Namespace(**TM_SETTINGS)
    rows = []
    for source in SOURCES:
        case = gradient.tm_diagnostics(
            fields["z500"].sel(init=INIT, source=source), INIT, tm)
        for lead in range(N_LEADS):
            rows.append({
                "init_date": INIT, "source": source, "lead_days": lead,
                "valid_date": INIT + pd.Timedelta(days=lead),
                "finite": True,
                "european_blocking_day": bool(
                    case["european_blocking_day"].sel(lead=lead)),
                "max_contiguous_blocked_cells": int(
                    case["max_contiguous_blocked_cells"].sel(lead=lead)),
                "blocking_intensity_gpm": 150.0 - 20.0 * lead * (
                    source == STEERED),
            })
    return pd.DataFrame(rows)


def _create_run(tmp_path: pathlib.Path) -> pathlib.Path:
    r'''A swap run directory and its saved jet fields.'''
    fields = _make_fields()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fields["z500"].to_dataset("source").astype(np.float32).to_netcdf(
        run_dir / "daily_z500.nc")
    _stored_rows(fields).to_csv(run_dir / "lead_diagnostics.csv",
                                index=False)
    (run_dir / "run_parameters.json").write_text(json.dumps({
        "settings": [{"source": STEERED, "gamma": 0.1, "zeroed": True}],
        "amplified": {"colour": "blue", "features": [1]},
        "zeroed": {"colour": "red", "features": [2]},
        "arguments": {**TM_SETTINGS, "init_group": "blocking", "lead": 1,
                      "n_top": 1},
    }))
    saved = tmp_path / "jet" / "run"
    saved.mkdir(parents=True)
    fields.to_netcdf(saved / jet.FIELD_FILE)
    return run_dir


def _blocking(identical: bool = False) -> pd.DataFrame:
    r'''Blocking rows of the synthetic case.'''
    fields = _make_fields(identical)
    run = {"tm": argparse.Namespace(**TM_SETTINGS),
           "z500": fields["z500"].to_dataset("source"),
           "diagnostics": _stored_rows(fields)}
    return structure.blocking_table(run, [INIT], list(SOURCES))


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestJetStructureFunctional:
    r'''End-to-end run on a synthetic swap run.'''

    def test_main_writes_tables_figures_and_report(
            self,
            tmp_path: pathlib.Path,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''main saves every table and figure and reports the changes.'''
        run_dir = _create_run(tmp_path)

        tables = structure.main([
            "--run-dir", str(run_dir), "--jet-dir", str(tmp_path / "jet"),
            "--output-dir", str(tmp_path / "out"), "--dpi", "30",
            "--map-days", "1", "2"])

        output = tmp_path / "out" / "run"
        for key in tables:
            assert (output / structure.OUTPUT_NAMES[key]).is_file()
        assert (output / structure.OUTPUT_NAMES["dataset"]).is_file()
        for name in ("indices", "splits", "blocking"):
            assert (output / structure.FIGURE_NAMES[name]).is_file()
        for name in ("axes", "matched"):
            assert (output / "2021-06-30"
                    / structure.FIGURE_NAMES[name]).is_file()
        europe = tables["regions"][
            (tables["regions"]["region"] == "europe")
            & (tables["regions"]["source"] == STEERED)]
        np.testing.assert_allclose(europe["d_lat_mean"].iloc[0], 5.0,
                                   atol=0.5)
        assert (europe["split_width_deg"].iloc[1:] > 0).all()
        assert set(tables["sensitivity"]["variant"]) > {"default"}
        printed = capsys.readouterr().out
        assert "Match rate of original branches" in printed


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestJetStructureUnittest:
    r'''Linking, geometry, matching, splits and indices.'''

    def test_link_cores_keeps_parallel_jets_apart(self) -> None:
        r'''Two parallel jets give two branches, never joined.'''
        lon = np.arange(6) * 5.625
        cores = [[(45.0, 30.0, 30.0), (70.0, 25.0, 25.0)] for _ in lon]

        branches = structure.link_cores(lon, cores, _config())

        assert sorted(len(branch["lat"]) for branch in branches) == [6, 6]
        assert {branch["lat"][0] for branch in branches} == {45.0, 70.0}

    def test_link_cores_bridges_one_gap_but_not_a_jump(self) -> None:
        r'''A missing longitude is bridged; a 20 deg jump opens a branch.'''
        lon = np.arange(6) * 5.625
        gap = [[(45.0, 30.0, 30.0)], [(46.0, 30.0, 30.0)], [],
               [(47.0, 30.0, 30.0)], [(48.0, 30.0, 30.0)],
               [(68.0, 30.0, 30.0)]]

        branches = structure.link_cores(lon, gap, _config())

        assert sorted(len(branch["lat"]) for branch in branches) == [1, 4]

    def test_link_cores_refuses_a_speed_jump(self) -> None:
        r'''A core of very different speed starts its own branch.'''
        lon = np.arange(3) * 5.625
        cores = [[(45.0, 40.0, 40.0)], [(46.0, 40.0, 40.0)],
                 [(46.0, 12.0, 12.0)]]

        branches = structure.link_cores(lon, cores, _config())

        assert len(branches) == 2

    def test_axis_geometry_tilt_and_waviness(self) -> None:
        r'''A poleward-rising axis tilts positive; a wavy one is wavy.'''
        lon = np.arange(0.0, 41.0, 5.0)
        rising = structure.axis_geometry(lon, 45.0 + 0.5 * lon)
        wavy = structure.axis_geometry(
            lon, 50.0 + 3.0 * np.sin(np.radians(9.0 * lon)))

        assert rising["tilt_deg"] > 20.0
        assert rising["waviness_km"] == pytest.approx(0.0, abs=1e-6)
        assert wavy["waviness_km"] > 100.0
        assert wavy["sinuosity"] > 1.0
        assert rising["length_km"] > rising["chord_km"] - 1e-6

    def test_trace_axes_flags_short_branches(self) -> None:
        r'''The original jet is one reliable branch; fragments are short.'''
        config = _config(min_points=4)
        points, branches = structure.trace_axes(_winds(), config)

        original = branches[(branches["source"] == "original")]
        assert (original["reliable"]).all()
        assert original.groupby("lead_days").size().max() == 1
        np.testing.assert_allclose(original["lat_mean"], 47.0, atol=0.5)
        assert set(points.columns) >= {"lon", "lat", "u", "ws", "branch"}

    def test_matching_follows_the_northward_shift(self) -> None:
        r'''The steered jet matches the original 5 deg north of it.'''
        points, _ = structure.trace_axes(_winds(), _config())

        matches, along = structure.match_branches(points, [STEERED],
                                                  _config())

        matched = matches[matches["status"] == "matched"]
        np.testing.assert_allclose(matched["dlat_mean"], 5.0, atol=0.5)
        assert (matches["status"] == "unmatched_steered").sum() == 2
        assert (along["dlat"] > 4.0).all()

    def test_split_needs_two_coexisting_branches(self) -> None:
        r'''The steered European branch splits; a tilted jet does not.'''
        points, branches = structure.trace_axes(_winds(), _config())
        lon = np.arange(0.0, 50.0, 5.625)
        tilted = pd.DataFrame({
            "init_date": INIT, "source": "original", "lead_days": 0,
            "branch": 1, "lon": lon, "lat": 40.0 + 0.8 * lon, "u": 30.0,
            "ws": 30.0, "reliable": True})

        splits = structure.find_splits(points, _config(), 5.625)
        none = structure.find_splits(tilted, _config(), 5.625)

        steered = splits[splits["source"] == STEERED]
        assert set(steered["lead_days"]) == {1, 2}
        assert (steered["width_europe_deg"] > 30.0).all()
        assert (steered["separation_deg"] > 15.0).all()
        assert none.empty
        flags = structure._tilted_single(
            pd.DataFrame({"init_date": [INIT], "source": ["original"],
                          "lead_days": [0], "branch": [1],
                          "reliable": [True], "tilt_deg": [30.0]}),
            none, _config())
        assert flags.tolist() == [True]

    def test_pointwise_and_2d_split_agree_on_a_clean_split(self) -> None:
        r'''A long, well separated split is counted by both rules.'''
        winds = _winds()
        points, _ = structure.trace_axes(winds, _config())
        splits = structure.find_splits(points, _config(), 5.625)

        table = structure.compare_split_rules(winds, points, splits,
                                              _config())

        steered = table[(table["source"] == STEERED)
                        & (table["lead_days"] == 1)].iloc[0]
        assert steered["split_2d_fraction"] > 0.2
        assert steered["pointwise_fraction"] >= steered["split_2d_fraction"]
        original = table[table["source"] == "original"]
        assert (original["pointwise_fraction"] == 0.0).all()

    def test_identical_forecasts_change_nothing(self) -> None:
        r'''A steered forecast equal to the original: no change, all match.'''
        winds = _winds(identical=True)

        tables = structure.analyse(winds, _blocking(identical=True),
                                   {STEERED: 0.1}, _config())

        changes = tables["regions"][tables["regions"]["source"] == STEERED]
        for name in ("d_lat_mean", "d_u_mean", "d_split_width_deg"):
            np.testing.assert_allclose(changes[name].fillna(0.0), 0.0)
        assert (tables["matches"]["status"] == "matched").all()

    def test_blocking_table_uses_the_original_shift(self) -> None:
        r'''GHGS of every source is read at the original's TM shift.'''
        table = _blocking()

        assert set(table["source"]) == set(SOURCES)
        assert table["ghgs_common"].notna().all()
        assert {"blocking_intensity_gpm",
                "european_blocking_day"} <= set(table.columns)

    def test_load_winds_reads_the_300_hpa_series(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The 300 hPa u_series is taken, not the 250 hPa u.'''
        path = tmp_path / "fields.nc"
        _make_fields().to_netcdf(path)

        winds = structure.load_winds(path, [INIT], list(SOURCES))

        assert winds.attrs["level_hpa"] == 300.0
        assert float(winds["u"].max()) == pytest.approx(
            float(_make_u().max()), rel=1e-6)
        assert float(winds["longitude"].min()) < 0.0


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestJetStructureErrors:
    r'''Missing levels, files and invalid settings.'''

    def test_other_levels_do_not_stand_in(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Without 300 hPa winds a ValueError names the levels.'''
        path = tmp_path / "fields.nc"
        _make_fields().drop_vars(["u_series", "v_series"]).to_netcdf(path)

        with pytest.raises(ValueError, match="not 300 hPa"):
            structure.load_winds(path, [INIT], list(SOURCES))

    def test_missing_fields_or_sources_raise(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''No file, or a missing source, raises FileNotFoundError.'''
        path = tmp_path / "fields.nc"
        with pytest.raises(FileNotFoundError, match="difference-level"):
            structure.load_winds(path, [INIT], list(SOURCES))
        _make_fields().to_netcdf(path)
        with pytest.raises(FileNotFoundError, match="lacks"):
            structure.load_winds(path, [INIT], [*SOURCES, "swap,gamma=9"])

    @pytest.mark.parametrize(
        "extra, match",
        [(["--jet-lats", "75", "25"], "jet-lats"),
         (["--core-dip", "1.5"], "core-dip"),
         (["--min-points", "1"], "min-points"),
         (["--match-overlap", "0"], "match-overlap"),
         (["--dpi", "0"], "dpi")],
    )
    def test_validate_args_rejects_settings(
            self,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid ranges, thresholds and resolutions raise.'''
        with pytest.raises(ValueError, match=match):
            structure._validate_args(
                structure.build_parser().parse_args(extra))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestJetStructureEdgeCases:
    r'''Calm maps, short axes and empty matches.'''

    def test_calm_winds_give_no_branch(self) -> None:
        r'''Below the core speed no core, no branch, no split.'''
        winds = _winds()
        winds["u"] = winds["u"] * 0.1
        winds["ws"] = np.abs(winds["u"])

        points, branches = structure.trace_axes(winds, _config())

        assert points.empty and branches.empty

    def test_geometry_of_two_points(self) -> None:
        r'''Two points have a length but no tilt or waviness.'''
        geometry = structure.axis_geometry(np.array([0.0, 10.0]),
                                           np.array([50.0, 50.0]))

        assert geometry["length_km"] > 0.0
        assert np.isnan(geometry["tilt_deg"])
        assert np.isnan(geometry["waviness_km"])

    def test_no_branches_no_pairs(self) -> None:
        r'''Empty maps pair nothing.'''
        assert structure._pair_lines({}, {}, _config()) == []
