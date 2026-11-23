# -*- coding: utf-8 -*-
r'''Tests for the PV blocking-mechanism diagnostics of evaluation/sae.

Covers pv_mechanism_common, analyze_pv_intrusion,
analyze_rossby_wave_breaking, analyze_dynamical_tropopause, the metric
assembly of plot_pv_blocking_mechanisms and the synthetic checks of
validate_pv_diagnostics.  Figures are not drawn (no cartopy data).
'''

# System modules
import json
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import analyze_dynamical_tropopause as tropo
from evaluation.sae import analyze_pv_intrusion as intrusion
from evaluation.sae import analyze_rossby_wave_breaking as rwb
from evaluation.sae import plot_pv_blocking_mechanisms as mechanisms
from evaluation.sae import plot_pv_comparison as pvc
from evaluation.sae import pv_mechanism_common as common
from evaluation.sae import validate_pv_diagnostics as validate

# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

GRID_LAT = validate.GRID_LAT
GRID_LON = validate.GRID_LON
LEVELS_PA = np.array([5000.0, 10000.0, 15000.0, 20000.0, 25000.0,
                      30000.0, 40000.0, 50000.0, 60000.0, 70000.0,
                      85000.0, 92500.0, 100000.0])


def _make_theta(
        tropopause_pa: float,
) -> np.ndarray:
    r'''Return theta (pressure, lat, lon) with a sharp stable tropopause.'''
    pressure = LEVELS_PA[:, None, None]
    surface = 300.0 - 20.0 * np.sin(np.deg2rad(GRID_LAT))[None, :, None] ** 2
    troposphere = surface + 40.0 * (1.0e5 - pressure) / (
        1.0e5 - tropopause_pa)
    stratosphere = surface + 40.0 + 6.0e-3 * (tropopause_pa - pressure)
    theta = np.where(pressure >= tropopause_pa, troposphere, stratosphere)
    return np.broadcast_to(theta, (LEVELS_PA.size, GRID_LAT.size,
                                   GRID_LON.size)).copy()


def _create_pv_fields(
        root: Path,
        gamma: float = 0.1,
) -> Path:
    r'''Write a small exporter-style pv_fields.nc and return its path.'''
    init = pd.Timestamp("2020-01-17")
    leads = np.array([0, 6, 12, 18], dtype=np.int32)
    times = init + pd.to_timedelta(leads, unit="h")
    kappa = pvc.KAPPA
    temps = []
    for source_index in range(3):
        per_time = []
        for t_index in range(leads.size):
            shift = 2000.0 * t_index if source_index == 2 else 0.0
            theta = _make_theta(25000.0 + shift)
            per_time.append(theta * (LEVELS_PA[:, None, None]
                                     / pvc.P0) ** kappa)
        temps.append(per_time)
    temperature = np.asarray(temps, dtype=np.float32)
    rng = np.random.default_rng(seed=19921225)
    wind = rng.normal(scale=0.5, size=temperature.shape)
    u = (10.0 + wind).astype(np.float32)
    v = np.zeros_like(u)
    dims = ("source", "time", "pressure", "latitude", "longitude")
    data = xr.Dataset(
        {
            "temperature": (dims, temperature, {"units": "K"}),
            "u": (dims, u, {"units": "m s-1"}),
            "v": (dims, v, {"units": "m s-1"}),
            "z500": (("source", "time", "latitude", "longitude"),
                     np.full((3, leads.size, GRID_LAT.size,
                              GRID_LON.size), 5500.0, np.float32),
                     {"units": "m"}),
        },
        coords={
            "source": ["ERA5", "Original", "Steered"],
            "time": times.values,
            "pressure": ("pressure", LEVELS_PA, {"units": "Pa"}),
            "latitude": GRID_LAT,
            "longitude": GRID_LON,
            "lead_hours": ("time", leads),
        },
        attrs={
            "initialization_time_utc": init.isoformat(),
            "steering_gamma": gamma,
            "init_group": "blocking",
            "steered_source_in_run": f"swap,gamma={gamma:g}",
        },
    )
    path = (root / "pv_fields" / "2020-01-17"
            / f"gamma_{pvc.gamma_tag(gamma)}" / "pv_fields.nc")
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_netcdf(path)
    return path


def _make_low_pv_map() -> tuple[np.ndarray, np.ndarray]:
    r'''Return PV and validity with one tongue, one cutoff and a gap.'''
    pv = validate.make_overturning_field("none")
    row = int(np.flatnonzero(GRID_LAT >= 50.0)[0])
    pv[row:row + 4, 20:23] = 1.0
    pv[row + 4:row + 6, 40:43] = 1.0
    valid = np.ones(pv.shape, dtype=bool)
    valid[row + 1, 50] = False
    pv[row + 1, 50] = np.nan
    return pv, valid


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------


class TestPvMechanismsFunctional:
    r'''End-to-end runs of the three diagnostics on a synthetic file.'''

    def test_pipeline_writes_aligned_outputs(
            self,
            tmp_path: Path,
    ) -> None:
        r'''The diagnostics write aligned NetCDF and CSV outputs.'''
        source = _create_pv_fields(tmp_path)
        output = tmp_path / "out"
        base = ["--input", str(source), "--output-dir", str(output)]

        intrusion.main(base)
        rwb.main(base)
        tropo.main(base)

        with xr.open_dataset(output / "pv_intrusion_diagnostics.nc") as a:
            assert a.pv.dims == ("source", "time", "latitude",
                                 "longitude")
            assert a.source.values.tolist() == ["ERA5", "Original",
                                                "gamma_0p1"]
            assert a.delta_pv.dims[0] == "steered"
            assert a.pv.attrs["units"] == "PVU"
        with xr.open_dataset(output / "rwb_diagnostics.nc") as b:
            assert b.crossing_count.dims == ("source", "time", "longitude")
        with xr.open_dataset(output / "dynamical_tropopause.nc") as c:
            assert c.btheta.dims == ("phi0", "source", "time", "longitude")
            assert "height_2pvu" in c.attrs
            nae = common.box_mask(c.latitude, c.longitude, common.NAE_BOX)
            valid = c.valid_2pvu.values[:, :, nae]
            assert valid.mean() > 0.95
            pressure = c.pressure_2pvu.values[:, :, nae]
            assert np.nanmin(pressure) > 100.0
            assert np.nanmax(pressure) < 400.0

    def test_intrusion_matches_existing_interpolation(
            self,
            tmp_path: Path,
    ) -> None:
        r'''The 330 K PV equals plot_pv_comparison's own computation.'''
        source = _create_pv_fields(tmp_path)
        output = tmp_path / "out"
        intrusion.main(["--input", str(source), "--output-dir",
                        str(output)])

        with xr.open_dataset(source) as opened:
            raw = pvc.validate_input(opened).load()
        expected, _ = pvc.compute_isentropic_dataset(raw, 330.0, source)
        with xr.open_dataset(output / "pv_intrusion_diagnostics.nc") as a:
            np.testing.assert_allclose(
                a.pv.sel(source="Original").values,
                expected.pv.sel(source="Original").values,
                rtol=1.0e-5, atol=1.0e-6,
            )

    def test_metrics_join_existing_blocking_table(
            self,
            tmp_path: Path,
    ) -> None:
        r'''build_metrics attaches daily BI/TM rows by calendar lead day.'''
        source = _create_pv_fields(tmp_path)
        output = tmp_path / "out"
        base = ["--input", str(source), "--output-dir", str(output)]
        intrusion.main(base)
        rwb.main(base)
        tropo.main(base)
        pd.DataFrame({
            "init_date": ["2020-01-17"] * 2,
            "source": ["original", "swap,gamma=0.1"],
            "lead_days": [0, 0],
            "european_blocking_day": [False, True],
            "max_contiguous_blocked_cells": [0, 3],
            "blocking_intensity_gpm": [100.0, 150.0],
        }).to_csv(tmp_path / "lead_diagnostics.csv", index=False)
        job = {"init": "2020-01-17", "init_group": "blocking",
               "run_dir": tmp_path, "output_dir": output}
        saved = mechanisms._load_event(
            job, mechanisms.build_parser().parse_args(
                ["--input", str(source)]))

        blocking, notes = mechanisms.load_blocking_metrics(
            job, tmp_path / "missing")
        table = mechanisms.build_metrics(
            saved["intrusion"], saved["rwb"], saved["events"],
            saved["tropopause"], blocking, job, 55.0,
        )

        steered = table[table["source"] == "gamma_0p1"]
        np.testing.assert_allclose(steered["bi_gpm"].to_numpy(),
                                   [150.0] * 4)
        np.testing.assert_allclose(steered["delta_bi_gpm"].to_numpy(),
                                   [50.0] * 4)
        assert any("meridional_gradients.nc" in note for note in notes)
        assert table.shape[0] == 3 * 4


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------


class TestPvMechanismCommonUnittest:
    r'''Isolated tests of the shared grid helpers.'''

    def test_cell_area_sums_to_sphere(self) -> None:
        r'''cell_area_m2 sums to the sphere area on the model grid.'''
        area = common.cell_area_m2(GRID_LAT, GRID_LON)

        assert area.sum() == pytest.approx(
            4.0 * np.pi * common.EARTH_RADIUS ** 2, rel=1.0e-10)

    def test_lon_in_range_crosses_seam(self) -> None:
        r'''lon_in_range keeps longitudes on both sides of 0/360.'''
        inside = common.lon_in_range(np.array([0.0, 90.0, 91.0, 300.0,
                                               299.0]), -60.0, 90.0)

        assert inside.tolist() == [True, True, False, True, False]

    def test_label_periodic_merges_across_seam(self) -> None:
        r'''label_periodic joins components touching across the seam.'''
        mask = np.zeros((3, 6), dtype=bool)
        mask[1, 0] = True
        mask[2, 5] = True
        mask[0, 3] = True

        labels, count = common.label_periodic(mask)

        assert count == 2
        assert labels[1, 0] == labels[2, 5]

    def test_smooth_periodic_keeps_constants_and_gaps(self) -> None:
        r'''smooth_periodic preserves constants and leaves NaN missing.'''
        field = np.full((5, 8), 2.0)
        field[2, 3] = np.nan

        smoothed = common.smooth_periodic(field, 1.0)

        assert np.isnan(smoothed[2, 3])
        np.testing.assert_allclose(smoothed[np.isfinite(smoothed)], 2.0)

    def test_contiguous_runs_periodic(self) -> None:
        r'''contiguous_runs joins the last and first run when periodic.'''
        runs = common.contiguous_runs([True, False, True, True], True)

        assert [run.tolist() for run in runs] == [[2, 3, 0]]

    def test_assign_tracks_links_overlap_and_splits(self) -> None:
        r'''assign_tracks continues one successor and starts new tracks.'''
        tracks = common.assign_tracks([
            [frozenset({1, 2, 3})],
            [frozenset({1, 2}), frozenset({3})],
            [frozenset({9})],
        ])

        assert tracks == [[0], [0, 1], [2]]

    def test_steered_delta_subtracts_original(self) -> None:
        r'''steered_delta returns Steered minus Original per row.'''
        field = xr.DataArray(
            np.array([[1.0, 2.0], [3.0, 5.0], [4.0, np.nan]]),
            dims=("source", "x"),
            coords={"source": ["Original", "a", "b"]},
        )

        delta = common.steered_delta(field, ["a", "b"])

        np.testing.assert_allclose(delta.values, [[2.0, 3.0],
                                                  [3.0, np.nan]])
        assert delta.dims == ("steered", "x")

    def test_sphere_centroid_across_date_line(self) -> None:
        r'''sphere_centroid averages 179E and 179W to the date line.'''
        lon, lat = common.sphere_centroid([179.0, -179.0], [0.0, 0.0],
                                          [1.0, 1.0])

        assert abs(abs(lon) - 180.0) < 1.0e-9
        assert lat == pytest.approx(0.0, abs=1.0e-12)

    def test_zonal_span_wraps(self) -> None:
        r'''zonal_span measures a span crossing 0/360.'''
        west, east, extent = common.zonal_span([63, 0, 1], GRID_LON)

        assert (west, east, extent) == (354.375, 5.625, 3 * 5.625)


class TestPvIntrusionUnittest:
    r'''Isolated tests of the low-PV classification.'''

    def test_equivalent_latitude_of_polar_cap(self) -> None:
        r'''equivalent_latitude returns the edge of a high-PV cap.'''
        area = common.cell_area_m2(GRID_LAT, GRID_LON)
        north = np.broadcast_to((GRID_LAT > 0)[:, None], area.shape)
        high = np.broadcast_to((GRID_LAT > 50.625)[:, None], area.shape)

        result = intrusion.equivalent_latitude(high, north, area, north)

        assert result == pytest.approx(50.625, abs=1.0e-9)

    def test_classify_separates_tongue_cutoff_background(self) -> None:
        r'''classify_low_pv finds one tongue and one isolated cutoff.'''
        pv, valid = _make_low_pv_map()
        area = common.cell_area_m2(GRID_LAT, GRID_LON)

        result = intrusion.classify_low_pv(
            pv, valid, GRID_LAT, GRID_LON, area,
            intrusion.IntrusionSettings(),
        )

        kinds = sorted(f["kind"] for f in result["features"])
        assert kinds == ["cutoff", "tongue"]
        tongue = [f for f in result["features"] if f["kind"] == "tongue"]
        assert tongue[0]["reservoir_connected"]
        assert tongue[0]["northernmost_lat"] > 70.0
        assert result["class_map"][~valid].tolist() == [0]

    def test_tongue_area_uses_spherical_cells(self) -> None:
        r'''The tongue area equals the sum of its spherical cell areas.'''
        pv, valid = _make_low_pv_map()
        area = common.cell_area_m2(GRID_LAT, GRID_LON)
        result = intrusion.classify_low_pv(
            pv, valid, GRID_LAT, GRID_LON, area,
            intrusion.IntrusionSettings(),
        )

        cells = result["class_map"] == intrusion.CLASS_CODES["tongue"]

        tongue = [f for f in result["features"] if f["kind"] == "tongue"]
        assert tongue[0]["area_km2"] == pytest.approx(
            area[cells].sum() / 1.0e6)


class TestRossbyWaveBreakingUnittest:
    r'''Isolated tests of the contour overturning detection.'''

    def test_zonal_contour_is_circumpolar(self) -> None:
        r'''A zonal 2 PVU contour is traced as one circumpolar loop.'''
        pv = validate.make_overturning_field("none")

        contours = rwb.trace_periodic_contours(
            pv[GRID_LAT > 0], GRID_LAT[GRID_LAT > 0], GRID_LON, 2.0)

        assert len(contours) == 1
        assert contours[0]["circumpolar"]
        assert abs(contours[0]["winding_deg"]) == pytest.approx(360.0)

    @pytest.mark.parametrize("kind", ["AWB", "CWB"])
    def test_synthetic_overturning_is_classified(self, kind: str) -> None:
        r'''Synthetic S-shaped folds are classified by the S&M rule.'''
        result = rwb.detect_overturning(
            validate.make_overturning_field(kind), GRID_LAT, GRID_LON,
            rwb.RwbSettings(),
        )

        assert len(result["detections"]) == 1
        detection = result["detections"][0]
        assert detection["status"] == "rwb"
        assert detection["type"] == kind
        assert detection["n_meridians"] == 4
        assert result["n"].max() == 3

    def test_validation_synthetic_checks_pass(self) -> None:
        r'''Every synthetic validation check passes.'''
        checks = validate.synthetic_checks()

        failed = [name for group in ("tropopause", "rwb")
                  for name, item in checks[group].items()
                  if not item["passed"]]
        assert failed == []
        assert checks["pv"]["passed"]

    def test_merge_close_crossings_keeps_parity(self) -> None:
        r'''merge_close_crossings removes a near-duplicate pair.'''
        merged, removed = rwb.merge_close_crossings(
            [(60.0, 1), (40.0, 2), (50.0, 3), (50.01, 4), (55.0, 5)], 0.1)

        assert removed == 1
        assert [item[0] for item in merged] == [40.0, 55.0, 60.0]


class TestDynamicalTropopauseUnittest:
    r'''Isolated tests of the 2 PVU surface and B_theta.'''

    def test_find_pv_surface_log_pressure(self) -> None:
        r'''find_pv_surface interpolates ln p and theta with alpha.'''
        pv = np.array([4.0, 3.0, 1.0])[:, None, None]
        theta = np.array([360.0, 330.0, 310.0])[:, None, None]

        result = tropo.find_pv_surface(
            pv, theta, np.array([10000.0, 20000.0, 30000.0]))

        assert result["alpha"][0, 0] == pytest.approx(0.5)
        assert result["pressure"][0, 0] == pytest.approx(
            np.sqrt(20000.0 * 30000.0))
        assert result["theta"][0, 0] == pytest.approx(320.0)

    def test_hat_weights_integrate_linear_exactly(self) -> None:
        r'''hat_integral_weights integrate a linear function exactly.'''
        lat = GRID_LAT
        weights = tropo.hat_integral_weights(lat, 40.0, 55.0)

        assert weights.sum() == pytest.approx(15.0)
        assert weights @ (2.0 * lat) == pytest.approx(
            (55.0 ** 2 - 40.0 ** 2))

    def test_btheta_sign_of_reversed_gradient(self) -> None:
        r'''btheta_index is positive when theta increases poleward.'''
        theta = np.repeat((300.0 + 0.5 * GRID_LAT)[:, None], 4, axis=1)

        values = tropo.btheta_index(theta, GRID_LAT, 55.0)

        np.testing.assert_allclose(values, 7.5)

    def test_sector_metrics_duration(self) -> None:
        r'''btheta_sector_metrics times consecutive reversal states.'''
        b = np.full((5, GRID_LON.size), -1.0)
        b[1:4, 1:4] = 2.0

        out = tropo.btheta_sector_metrics(b, GRID_LON, (0.0, 60.0), 55.0,
                                          6, min_cells=2, min_hours=18)

        assert out["reversal_duration_h"].tolist() == [0, 18, 18, 18, 0]
        assert out["persistent_reversal"].tolist() == [False, True, True,
                                                        True, False]
        assert out["longest_run_deg"][2] == pytest.approx(3 * 5.625)


class TestPlotMetricsUnittest:
    r'''Isolated tests of the metric assembly helpers.'''

    def test_add_deltas_against_original(self) -> None:
        r'''_add_deltas subtracts Original at the same lead hour.'''
        table = pd.DataFrame({
            "source": ["ERA5", "Original", "g", "Original", "g"],
            "lead_hours": [0, 0, 0, 6, 6],
            "bi_gpm": [9.0, 1.0, 4.0, 2.0, 1.0],
        })

        out = mechanisms._add_deltas(table)

        np.testing.assert_allclose(out["delta_bi_gpm"].to_numpy(),
                                   [np.nan, np.nan, 3.0, np.nan, -1.0])

    def test_series_daily_points_at_day_centres(self) -> None:
        r'''_series places daily values at 09 UTC of each lead day.'''
        part = pd.DataFrame({"lead_hours": [0, 6, 24, 30],
                             "lead_day": [0, 0, 1, 1],
                             "bi_gpm": [1.0, 1.0, 2.0, 2.0]})

        x, y = mechanisms._series(part, "bi_gpm", True)

        np.testing.assert_allclose(x, [9.0, 33.0])
        np.testing.assert_allclose(y, [1.0, 2.0])


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------


class TestPvMechanismsErrors:
    r'''Error conditions of the diagnostics.'''

    def test_rwb_requires_intrusion_output(self, tmp_path: Path) -> None:
        r'''The RWB script fails clearly without the intrusion file.'''
        source = _create_pv_fields(tmp_path)

        with pytest.raises(FileNotFoundError, match="analyze_pv_intrusion"):
            rwb.main(["--input", str(source), "--output-dir",
                      str(tmp_path / "out")])

    def test_unknown_tropopause_strategy(self) -> None:
        r'''find_pv_surface rejects an unknown strategy.'''
        with pytest.raises(ValueError, match="strategy"):
            tropo.find_pv_surface(np.ones((3, 1, 1)), np.ones((3, 1, 1)),
                                  np.array([1.0, 2.0, 3.0]), strategy="x")

    def test_btheta_bounds_outside_grid(self) -> None:
        r'''hat_integral_weights refuses bounds beyond the grid.'''
        with pytest.raises(ValueError, match="outside"):
            tropo.hat_integral_weights([0.0, 10.0], 5.0, 15.0)

    def test_existing_outputs_are_not_overwritten(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Partial existing outputs need --overwrite.'''
        source = _create_pv_fields(tmp_path)
        output = tmp_path / "out"
        output.mkdir()
        (output / "pv_intrusion_features.csv").write_text("x\n")

        with pytest.raises(FileExistsError, match="overwrite"):
            intrusion.main(["--input", str(source), "--output-dir",
                            str(output)])


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------


class TestPvMechanismsEdgeCases:
    r'''Boundary conditions of the diagnostics.'''

    def test_nan_is_never_low_pv(self) -> None:
        r'''A fully missing map has no low-PV class and NaN eq-lat.'''
        pv = np.full((GRID_LAT.size, GRID_LON.size), np.nan)
        area = common.cell_area_m2(GRID_LAT, GRID_LON)

        result = intrusion.classify_low_pv(
            pv, np.zeros(pv.shape, bool), GRID_LAT, GRID_LON, area,
            intrusion.IntrusionSettings(),
        )

        assert not result["class_map"].any()
        assert np.isnan(result["eq_lat"])

    def test_no_contour_gives_no_detection(self) -> None:
        r'''A field without the contour level returns no main contour.'''
        pv = np.full((GRID_LAT.size, GRID_LON.size), 5.0)

        result = rwb.detect_overturning(pv, GRID_LAT, GRID_LON,
                                        rwb.RwbSettings())

        assert result["main"] is None
        assert result["detections"] == []

    def test_column_without_crossing_is_invalid(self) -> None:
        r'''A column below 2 PVU everywhere is invalid, not extrapolated.'''
        pv = np.full((4, 1, 1), 1.0)
        theta = np.linspace(400.0, 300.0, 4)[:, None, None]

        result = tropo.find_pv_surface(
            pv, theta, np.array([5000.0, 10000.0, 20000.0, 50000.0]))

        assert not result["valid"][0, 0]
        assert np.isnan(result["pressure"][0, 0])

    def test_json_ready_converts_nan(self) -> None:
        r'''json_ready turns NumPy NaN into null.'''
        text = json.dumps(common.json_ready({"a": np.float64(np.nan)}))

        assert text == '{"a": null}'
