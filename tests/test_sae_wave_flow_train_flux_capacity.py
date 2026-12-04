# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/wave_flow/train_blocking_flux_capacity.py.

Covers the winter days of the event catalog, the runs of consecutive
days and their 6-hourly states, the falwa loop on a synthetic store in
the training layout with a stand-in for ``compute_lwa.falwa_terms``,
the daily cache, the box means, binned means and parabola fit, the
figure and the whole script.
'''

# System modules
import json
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.colors import to_rgb

# Internal modules
from evaluation.sae.wave_flow import train_blocking_flux_capacity as flux


LATITUDE = np.array([30.0, 45.0, 60.0, 75.0])
LONGITUDE = np.arange(8) * 45.0
LEVELS = np.array([50.0, 500.0, 1000.0])
NAMES = ["temperature", "u_component_of_wind", "v_component_of_wind"]
BASE = pd.Timestamp("2000-02-20")
CAPACITY = 30.0
ALPHA = 0.5
# The stand-in's F2 = EDDY_SPEED * A, so F1 + F3 has C = CAPACITY -
# EDDY_SPEED and the same alpha.
EDDY_SPEED = 10.0
# E1 is cut at 1 March, E2 is a summer event, E3 crosses the year.
EVENTS = (("E20000226", "2000-02-26", "2000-03-03"),
          ("E20000610", "2000-06-10", "2000-06-15"),
          ("E20001230", "2000-12-30", "2001-01-02"))
WINTER_DATES = pd.DatetimeIndex(pd.to_datetime(
    ["2000-02-26", "2000-02-27", "2000-02-28", "2000-02-29",
     "2000-12-30", "2000-12-31", "2001-01-01", "2001-01-02"],
)).as_unit("ns")
# A of the stand-in on those days: days since BASE, modulo 40.
WINTER_LWA = np.array([6.0, 7.0, 8.0, 9.0, 34.0, 35.0, 36.0, 37.0])
SETTINGS = {"store": "store.zarr", "kmax": 21, "dz": 1000.0,
            "refine": flux.compute_lwa.DEFAULT_REFINE, "npart": "default"}
# Labels of the default locations on the test grid (columns every 45
# deg): each point named by its nearest grid point, then the box.
LOCATION_LABELS = ["0°E, 45°N (nearest to 15°E, 45°N)",
                   "45°E, 45°N (nearest to 30°E, 45°N)", "45°E, 45°N",
                   "45°E, 45°N (nearest to 60°E, 45°N)",
                   "0–60°E, 50–75°N mean"]
# Panel titles of tables without a location column: the points asked.
PLOT_TITLES = ["15°E, 45°N", "30°E, 45°N", "45°E, 45°N", "60°E, 45°N",
               "0–60°E, 50–75°N mean"]


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_catalog(
        root: Path,
        events: tuple[tuple[str, str, str], ...] = EVENTS,
) -> Path:
    r'''A catalog directory holding event_catalog.csv.'''
    directory = root / "catalog"
    directory.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(list(events),
                         columns=["event_id", "start_date", "end_date"])
    table.to_csv(directory / flux.CATALOG_FILE, index=False)
    return directory


def _make_store(end: str = "2001-01-10 18:00") -> xr.Dataset:
    r'''Packed 6-hourly store; u is the whole days since BASE.'''
    times = pd.date_range(BASE, end, freq="6h")
    shape = (times.size, len(NAMES), LEVELS.size, LONGITUDE.size,
             LATITUDE.size)
    truth = np.zeros(shape, dtype=np.float32)
    days = np.floor(np.asarray((times - BASE) / pd.Timedelta(days=1),
                               dtype=float))
    truth[:, 0] = 250.0
    truth[:, 1] = days[:, None, None, None]
    truth[:, 2] = 1.0
    return xr.Dataset(
        {"truth": (("time", "var_name", "level", "longitude", "latitude"),
                   truth)},
        coords={"time": times, "var_name": NAMES, "level": LEVELS,
                "longitude": LONGITUDE, "latitude": LATITUDE},
    )


def _fake_terms(
        lon: np.ndarray,
        lat: np.ndarray,
        plev: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        t: np.ndarray,
        kmax: int,
        dz: float,
        refine: int = 4,
        npart: int | None = None,
) -> dict:
    r'''Stand-in for falwa_terms: A = top u modulo 40, F on a parabola.

    F2 = EDDY_SPEED A and F1 = F3 share the rest, so F1 + F2 + F3 =
    CAPACITY A - ALPHA A^2.  Divided by cos(latitude) as falwa_terms
    returns them, so the falwa weighted fields are uniform in space.
    '''
    a = np.mod(np.asarray(u[0], dtype=float), 40.0)
    cos = np.cos(np.deg2rad(np.asarray(lat, dtype=float)))[:, None]
    total = CAPACITY * a - ALPHA * a * a
    eddy = EDDY_SPEED * a
    return {"lwa": a / cos, "zonal_flux": total / cos,
            "zonal_flux_f1": 0.5 * (total - eddy) / cos,
            "zonal_flux_f2": eddy / cos,
            "zonal_flux_f3": 0.5 * (total - eddy) / cos,
            "zonal_flux_convergence": -a / cos}


def _failing_terms(*args: object) -> dict:
    r'''Stand-in that fails on every state of 2000-02-27 (u = 7).'''
    if float(np.asarray(args[3])[0, 0, 0]) == 7.0:
        raise ValueError("no convergence")
    return _fake_terms(*args)


def _patch_inputs(
        monkeypatch: pytest.MonkeyPatch,
        store: xr.Dataset,
        terms: object = _fake_terms,
) -> dict:
    r'''Serve the store and the stand-in terms; count their use.

    ``grids`` collects the ``(refine, npart)`` the terms were given.
    '''
    counts = {"terms": 0, "grids": set()}

    def _open(path: Path) -> tuple[xr.Dataset, str]:
        return store, "truth"

    def _terms(*args: object) -> dict:
        counts["terms"] += 1
        counts["grids"].add(tuple(args[8:]))
        return terms(*args)

    monkeypatch.setattr(flux.single, "_open_analysis", _open)
    monkeypatch.setattr(flux.era5.compute_lwa, "falwa_terms", _terms)
    return counts


def _run_args(tmp_path: Path, *extra: str) -> list[str]:
    r'''Command line of main on the synthetic catalog and store.'''
    return ["--catalog-dir", str(tmp_path / "catalog"),
            "--store", str(tmp_path / "store.zarr"),
            "--output-dir", str(tmp_path / "out"), "--dpi", "40",
            *extra]


def _make_cache(dates: pd.DatetimeIndex) -> xr.Dataset:
    r'''Daily fields of ones on the test grid.'''
    dates = pd.DatetimeIndex(dates).as_unit("ns")
    shape = (dates.size, LATITUDE.size, LONGITUDE.size)
    return xr.Dataset(
        {name: (("date", "latitude", "longitude"), np.ones(shape))
         for name in flux.FIELDS},
        coords={"date": dates, "latitude": LATITUDE,
                "longitude": LONGITUDE,
                "event_id": ("date", ["E"] * dates.size),
                "n_states": ("date", [4] * dates.size)},
    )


def _parabola_table() -> pd.DataFrame:
    r'''The winter days of the stand-in, exactly on the parabolas.'''
    total = CAPACITY * WINTER_LWA - ALPHA * WINTER_LWA ** 2
    return pd.DataFrame({
        "lwa": WINTER_LWA, "zonal_flux": total,
        "zonal_flux_f13": total - EDDY_SPEED * WINTER_LWA,
        "event_id": ["E1"] * 4 + ["E3"] * 4,
    })


def _series_fits(table: pd.DataFrame) -> tuple[dict, dict]:
    r'''Fits and binned means of every flux of FLUX_SERIES.'''
    fits = {column: flux.fit_summary(table, column)
            for column, *_ in flux.FLUX_SERIES}
    bins = {column: flux.binned_means(table["lwa"], table[column], 2)
            for column, *_ in flux.FLUX_SERIES}
    return fits, bins


def _plot(
        table: pd.DataFrame,
        path: Path,
        points: tuple[tuple[float, float], ...] = ((30.0, 45.0),),
) -> object:
    r'''The figure of the same table at every location of ``points``.'''
    fits, bins = _series_fits(table)
    return flux._plot_points({point: table for point in points},
                             {point: fits for point in points},
                             {point: bins for point in points}, "T", path,
                             40)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestTrainFluxCapacityFunctional:
    r'''End-to-end tests of main on the synthetic catalog and store.'''

    def test_main_writes_every_output(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path,
    ) -> None:
        r'''Cache, box means, fit, figure and record of the winter days.'''
        _make_catalog(tmp_path)
        counts = _patch_inputs(monkeypatch, _make_store())

        table = flux.main(_run_args(tmp_path, "--average-days", "1"))

        out = tmp_path / "out"
        for name in (flux.CACHE_FILE, flux.POINT_FILE, flux.BLOCK_FILE,
                     flux.FIT_FILE, flux.FIGURE_FILE, flux.RECORD_FILE):
            assert (out / name).is_file()
        assert counts["terms"] == 4 * len(WINTER_DATES)
        assert counts["grids"] == {(flux.compute_lwa.DEFAULT_REFINE, None)}
        n_points = len(flux.DEFAULT_LONGITUDES) + 1
        assert len(table) == n_points * len(WINTER_DATES)
        assert table["location"].unique().tolist() == LOCATION_LABELS
        assert table["lon"].isna().sum() == len(WINTER_DATES)
        lwa = np.tile(WINTER_LWA, n_points)
        np.testing.assert_allclose(table["lwa"], lwa)
        np.testing.assert_allclose(table["zonal_flux_f13"],
                                   table["zonal_flux"] - EDDY_SPEED * lwa)
        fits = pd.read_csv(out / flux.FIT_FILE)
        assert len(fits) == 2 * n_points
        assert fits["location"].unique().tolist() == LOCATION_LABELS
        one = fits[fits["lon"] == 30.0].set_index("flux")
        assert one["grid_lon"].tolist() == [45.0, 45.0]
        assert one["grid_lat"].tolist() == [45.0, 45.0]
        assert one.loc["F1+F2+F3", "C"] == pytest.approx(CAPACITY)
        assert one.loc["F1+F2+F3", "A_c"] == pytest.approx(30.0)
        assert one.loc["F1+F3", "C"] == pytest.approx(CAPACITY - EDDY_SPEED)
        assert one.loc["F1+F3", "A_c"] == pytest.approx(20.0)
        assert fits["frac_above_A_c"].tolist() == pytest.approx(
            [0.5] * 2 * n_points)
        assert fits["A_c_within_range"].all()
        record = json.loads((out / flux.RECORD_FILE).read_text())
        assert (record["n_days"], record["n_events"]) == (8, 2)
        assert record["points"] == [[lon, 45.0]
                                    for lon in flux.DEFAULT_LONGITUDES]
        assert record["box"] == [0.0, 60.0, 50.0, 75.0]

    def test_main_fits_four_day_means_by_default(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path,
    ) -> None:
        r'''Each event's four winter days give one point per location.'''
        _make_catalog(tmp_path)
        _patch_inputs(monkeypatch, _make_store())

        flux.main(_run_args(tmp_path))

        out = tmp_path / "out"
        blocks = pd.read_csv(out / flux.BLOCK_FILE)
        n_points = len(flux.DEFAULT_LONGITUDES) + 1
        assert len(blocks) == 2 * n_points
        assert blocks["location"].unique().tolist() == LOCATION_LABELS
        one = blocks[blocks["lon"] == 30.0]
        np.testing.assert_allclose(one["lwa"], [7.5, 35.5])
        assert one["start_date"].tolist() == ["2000-02-26", "2000-12-30"]
        fits = pd.read_csv(out / flux.FIT_FILE)
        assert (fits["average_days"] == 4).all()
        assert (fits["n_points"] == 2).all() and fits["C"].isna().all()
        record = json.loads((out / flux.RECORD_FILE).read_text())
        assert record["n_points_per_location"] == 2

    def test_main_reuses_the_cache_until_overwrite(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path,
    ) -> None:
        r'''A second run computes nothing; --overwrite recomputes all.'''
        _make_catalog(tmp_path)
        counts = _patch_inputs(monkeypatch, _make_store())

        flux.main(_run_args(tmp_path))
        flux.main(_run_args(tmp_path))
        reused = counts["terms"]
        flux.main(_run_args(tmp_path, "--overwrite"))

        assert reused == 32
        assert counts["terms"] == 64

    def test_main_passes_and_records_the_falwa_grid(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path,
    ) -> None:
        r'''--refine and --npart reach falwa and the cache attributes.'''
        _make_catalog(tmp_path)
        counts = _patch_inputs(monkeypatch, _make_store())

        flux.main(_run_args(tmp_path, "--refine", "1", "--npart", "65"))

        assert counts["grids"] == {(1, 65)}
        with xr.open_dataset(tmp_path / "out" / flux.CACHE_FILE) as stored:
            attrs = dict(stored.attrs)
        assert (attrs["refine"], attrs["npart"]) == (1, "65")
        record = json.loads((tmp_path / "out" / flux.RECORD_FILE)
                            .read_text())
        assert record["arguments"]["refine"] == 1


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestTrainFluxCapacityUnittest:
    r'''Isolated tests of the days, reading, cache, fit and figure.'''

    def test_parser_defaults(self) -> None:
        r'''Default catalog, store, locations, falwa and bins.'''
        args = flux.build_parser().parse_args([])

        assert args.catalog_dir == flux.DEFAULT_CATALOG_DIR
        assert args.store == flux.DEFAULT_STORE
        assert args.longitudes == [15.0, 30.0, 45.0, 60.0]
        assert args.latitude == 45.0
        assert args.box == [0.0, 60.0, 50.0, 75.0]
        assert args.average_days == 4
        assert (args.kmax, args.dz, args.n_bins) == (21, 1000.0, 8)
        assert (args.refine, args.npart) == (
            flux.compute_lwa.DEFAULT_REFINE, None)

    def test_winter_days_keep_djf_days_with_their_event(
            self,
            tmp_path: Path,
    ) -> None:
        r'''DJF days only, cut at 1 March, each with its event.'''
        catalog = flux.load_catalog(
            _make_catalog(tmp_path) / flux.CATALOG_FILE)

        days = flux.winter_days(catalog)

        assert (days["date"].dt.strftime("%Y-%m-%d").tolist()
                == WINTER_DATES.strftime("%Y-%m-%d").tolist())
        assert days["event_id"].tolist() == (["E20000226"] * 4
                                             + ["E20001230"] * 4)

    def test_consecutive_runs_split_at_gaps(self) -> None:
        r'''Days split where a day is missing, in date order.'''
        dates = pd.to_datetime(["2000-01-05", "2000-01-01", "2000-01-02",
                                "2000-01-03", "2000-01-06", "2000-01-09"])

        runs = flux.consecutive_runs(dates)

        assert [len(run) for run in runs] == [3, 2, 1]
        assert runs[1][0] == pd.Timestamp("2000-01-05")

    def test_state_times_four_per_day(self) -> None:
        r'''00, 06, 12 and 18 UTC of every day.'''
        times = flux.state_times(pd.to_datetime(["2000-01-01",
                                                 "2000-01-02"]))

        assert len(times) == 8
        assert times[5] == pd.Timestamp("2000-01-02 06:00")

    def test_compute_days_gives_daily_falwa_weighted_fields(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Daily lwa and F times cos(lat) are the stand-in's, 4 states.'''
        store = _make_store()
        counts = _patch_inputs(monkeypatch, store)

        data, failed = flux.compute_days(store, "truth",
                                         WINTER_DATES[:2])

        assert failed == [] and counts["terms"] == 8
        assert data["lwa"].dims == ("date", "latitude", "longitude")
        np.testing.assert_allclose(data["lwa"].values[:, 2, 0],
                                   [6.0, 7.0])
        np.testing.assert_allclose(data["zonal_flux"].values[1],
                                   CAPACITY * 7.0 - ALPHA * 49.0)
        np.testing.assert_allclose(data["zonal_flux_f2"].values[1],
                                   EDDY_SPEED * 7.0)
        assert set(flux.FIELDS) <= set(data.data_vars)
        assert data["n_states"].values.tolist() == [4, 4]

    def test_cache_round_trip_and_merge(self, tmp_path: Path) -> None:
        r'''Written, read back and merged in date order, atomically.'''
        path = tmp_path / flux.CACHE_FILE
        flux.write_cache(_make_cache(WINTER_DATES[4:]), path, SETTINGS)

        loaded = flux.load_cache(path, SETTINGS)
        merged = flux.merge_cache(loaded, _make_cache(WINTER_DATES[:4]))

        dates = pd.DatetimeIndex(merged["date"].values)
        assert (dates.strftime("%Y-%m-%d").tolist()
                == WINTER_DATES.strftime("%Y-%m-%d").tolist())
        assert merged["event_id"].values.tolist() == ["E"] * 8
        assert merged["n_states"].values.tolist() == [4] * 8
        assert loaded.attrs["kmax"] == 21
        assert list(tmp_path.iterdir()) == [path]

    def test_point_values_take_the_nearest_grid_point(self) -> None:
        r'''The nearest grid value as it is; ties go north and east.'''
        fields = _make_cache(WINTER_DATES[:2])
        fields["lwa"] = fields["lwa"] * (
            xr.DataArray(LATITUDE, dims="latitude")
            + 0.1 * xr.DataArray(LONGITUDE, dims="longitude"))

        near = flux.point_values(fields, (30.0, 45.0))
        midway = flux.point_values(fields, (22.5, 52.5))

        np.testing.assert_allclose(near["lwa"], [49.5, 49.5])
        np.testing.assert_allclose(midway["lwa"], [64.5, 64.5])
        np.testing.assert_allclose(near["zonal_flux"], 1.0)

    def test_nearest_grid_point_on_the_model_grid(self) -> None:
        r'''15/30/45/60 E, 45 N on 5.625 deg: midway latitude goes north.'''
        lat = -87.1875 + 5.625 * np.arange(32)
        lon = 5.625 * np.arange(64)

        picked = [flux.nearest_grid_point(lat, lon, (east, 45.0))[2:]
                  for east in (15.0, 30.0, 45.0, 60.0)]

        assert picked == [(16.875, 47.8125), (28.125, 47.8125),
                          (45.0, 47.8125), (61.875, 47.8125)]

    def test_plot_points_put_the_legend_in_the_free_panel(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Five panels in 3 x 2: the sixth holds the legend, no axes.'''
        points = tuple((lon, 45.0) for lon in flux.DEFAULT_LONGITUDES)

        figure = _plot(_parabola_table(), tmp_path / "x.png",
                       (*points, (0.0, 60.0, 50.0, 75.0)))

        axes = figure.axes
        assert len(axes) == 6
        assert [axis.get_title() for axis in axes[:5]] == PLOT_TITLES
        assert axes[5].get_legend() is not None
        assert not axes[5].axison
        assert not figure.legends
        assert axes[3].get_xlabel() and axes[4].get_xlabel()

    def test_box_values_weight_by_cosine(self) -> None:
        r'''cos(latitude) weighted mean over the cells of the box.'''
        fields = _make_cache(WINTER_DATES[:2])
        fields["lwa"] = fields["lwa"] * xr.DataArray(LATITUDE,
                                                     dims="latitude")

        means = flux.box_values(fields, (0.0, 60.0, 50.0, 75.0))

        weights = np.cos(np.deg2rad([60.0, 75.0]))
        np.testing.assert_allclose(
            means["lwa"], np.sum(weights * [60.0, 75.0]) / weights.sum())
        np.testing.assert_allclose(means["zonal_flux"], 1.0)

    def test_location_labels_of_points_and_boxes(self) -> None:
        r'''Points as lon, lat; boxes as ranges with "mean".'''
        assert flux._location_label((30.0, 45.0)) == "30°E, 45°N"
        assert flux._location_label((0.0, 60.0, 50.0, 75.0)) == (
            "0–60°E, 50–75°N mean")
        assert flux._location_label((-20.0, 40.0, 50.0, 75.0)) == (
            "20°W–40°E, 50–75°N mean")
        assert flux._location_label((15.0, 45.0), (16.875, 47.8125)) == (
            "16.875°E, 47.8125°N (nearest to 15°E, 45°N)")

    def test_point_values_wrap_across_zero_east(self) -> None:
        r'''Past the last column, 0 E is the nearest across 360 E.'''
        fields = _make_cache(WINTER_DATES[:1])
        fields["lwa"] = fields["lwa"] * (1.0 + 0.1 * xr.DataArray(
            LONGITUDE, dims="longitude"))

        values = flux.point_values(fields, (350.0, 45.0))

        np.testing.assert_allclose(values["lwa"], [1.0])

    def test_fit_summary_recovers_parabola_and_share_above(self) -> None:
        r'''C, alpha, A_c, F_max and the share of days above A_c.'''
        fit = flux.fit_summary(_parabola_table())

        assert fit["intercept"] == pytest.approx(0.0, abs=1e-6)
        assert fit["C"] == pytest.approx(CAPACITY)
        assert fit["alpha"] == pytest.approx(ALPHA)
        assert fit["A_c"] == pytest.approx(30.0)
        assert fit["F_max"] == pytest.approx(450.0)
        assert fit["frac_above_A_c"] == pytest.approx(0.5)
        assert fit["A_c_within_range"] is True
        assert (fit["n_points"], fit["n_events"]) == (8, 2)
        assert flux.fit_summary(_parabola_table(),
                                "zonal_flux_f13")["A_c"] == pytest.approx(
            (CAPACITY - EDDY_SPEED) / (2.0 * ALPHA))

    def test_block_means_cut_runs_of_each_event(self) -> None:
        r'''Non-overlapping 4-day blocks per run of days; tails dropped.'''
        dates = pd.to_datetime(
            ["2000-01-01", "2000-01-02", "2000-01-03", "2000-01-04",
             "2000-01-05", "2000-01-06", "2000-01-07", "2000-01-08",
             "2000-01-09", "2000-02-01", "2000-02-02", "2000-02-03",
             "2000-02-05", "2000-02-06", "2000-02-07", "2000-02-08"])
        table = pd.DataFrame({"date": dates,
                              "event_id": ["E1"] * 9 + ["E2"] * 7,
                              "lon": 30.0, "lat": 45.0,
                              "lwa": np.arange(16.0)})

        blocks = flux.block_means(table, 4)

        assert blocks["event_id"].tolist() == ["E1", "E1", "E2"]
        np.testing.assert_allclose(blocks["lwa"], [1.5, 5.5, 13.5])
        assert (blocks["start_date"].dt.strftime("%m-%d").tolist()
                == ["01-01", "01-05", "02-05"])
        assert blocks["end_date"].dt.strftime("%m-%d").tolist()[-1] == (
            "02-08")

    def test_fit_parabola_recovers_a_free_intercept(self) -> None:
        r'''F_0, C, alpha, the vertex A_c and F_max = F_0 + C^2/4alpha.'''
        flux_values = 100.0 + CAPACITY * WINTER_LWA - ALPHA * WINTER_LWA ** 2

        fit = flux.fit_parabola(WINTER_LWA, flux_values)

        assert fit["intercept"] == pytest.approx(100.0)
        assert fit["C"] == pytest.approx(CAPACITY)
        assert fit["alpha"] == pytest.approx(ALPHA)
        assert fit["A_c"] == pytest.approx(30.0)
        assert fit["F_max"] == pytest.approx(550.0)
        assert fit["r2"] == pytest.approx(1.0) and fit["n"] == 8

    def test_binned_means_follow_a_linear_flux(self) -> None:
        r'''Equal-width bins between the 1st and 99th percentiles.'''
        a = np.linspace(0.0, 100.0, 1001)

        bins = flux.binned_means(a, 2.0 * a, 4)

        assert len(bins) == 4 and (bins["n"] >= flux.MIN_BIN_POINTS).all()
        np.testing.assert_allclose(bins["flux_mean"],
                                   2.0 * bins["lwa_mean"])
        assert bins["lwa_low"][0] == pytest.approx(1.0)
        inside = (a >= bins["lwa_low"][0]) & (a < bins["lwa_high"][0])
        assert bins["flux_ci"][0] == pytest.approx(
            1.96 * np.std(2.0 * a[inside], ddof=1) / np.sqrt(inside.sum()))

    def test_plot_points_draws_one_panel_per_location(
            self,
            tmp_path: Path,
    ) -> None:
        r'''2 x 2 panels, both fluxes in their colours, one legend.'''
        points = tuple((lon, 45.0) for lon in flux.DEFAULT_LONGITUDES)
        path = tmp_path / flux.FIGURE_FILE

        figure = _plot(_parabola_table(), path, points)

        axes = figure.axes
        assert [axis.get_title() for axis in axes] == PLOT_TITLES[:4]
        for axis in axes:
            labels = [line.get_label() for line in axis.lines]
            for _, name, *_ in flux.FLUX_SERIES:
                assert flux.FIT_LABEL.format(name) in labels
            for dots, (*_, color, _) in zip(axis.collections,
                                            flux.FLUX_SERIES):
                assert len(dots.get_offsets()) == 8
                np.testing.assert_allclose(dots.get_facecolor()[0][:3],
                                           to_rgb(color))
            dashed = [line for line in axis.lines
                      if line.get_linestyle() == "--"]
            assert len(dashed) == 2 * len(flux.FLUX_SERIES)
        assert axes[0].get_ylabel() and not axes[1].get_ylabel()
        assert axes[2].get_xlabel() and not axes[0].get_xlabel()
        assert len(figure.legends) == 1
        assert figure._suptitle.get_text() == "T"
        assert path.is_file()


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestTrainFluxCapacityErrors:
    r'''Missing inputs and settings that cannot work are named.'''

    def test_load_catalog_names_the_builder(self, tmp_path: Path) -> None:
        r'''A missing catalog points to build_blocking_lifecycle_dataset.'''
        with pytest.raises(FileNotFoundError,
                           match="build_blocking_lifecycle_dataset"):
            flux.load_catalog(tmp_path / flux.CATALOG_FILE)

    def test_winter_days_need_a_winter_day(self, tmp_path: Path) -> None:
        r'''A catalog of summer events raises ValueError.'''
        catalog = flux.load_catalog(
            _make_catalog(tmp_path, EVENTS[1:2]) / flux.CATALOG_FILE)

        with pytest.raises(ValueError, match="winter"):
            flux.winter_days(catalog)

    def test_validate_args_rejects_a_latitude_beyond_the_pole(self) -> None:
        r'''A latitude of 95 N raises ValueError.'''
        args = flux.build_parser().parse_args(["--latitude", "95"])

        with pytest.raises(ValueError, match="--latitude"):
            flux._validate_args(args)

    def test_validate_args_rejects_a_reversed_box(self) -> None:
        r'''A box decreasing in longitude raises ValueError.'''
        args = flux.build_parser().parse_args(
            ["--box", "60", "0", "50", "75"])

        with pytest.raises(ValueError, match="--box"):
            flux._validate_args(args)

    def test_validate_args_rejects_zero_average_days(self) -> None:
        r'''--average-days 0 raises ValueError.'''
        args = flux.build_parser().parse_args(["--average-days", "0"])

        with pytest.raises(ValueError, match="--average-days"):
            flux._validate_args(args)

    def test_point_values_reject_a_latitude_off_the_grid(self) -> None:
        r'''A latitude north of the last grid row raises ValueError.'''
        with pytest.raises(ValueError, match="outside"):
            flux.point_values(_make_cache(WINTER_DATES[:1]), (30.0, 80.0))

    def test_read_days_reports_missing_times(self) -> None:
        r'''Days beyond the store raise the ValueError of read_window.'''
        store = _make_store(end="2000-12-31 18:00")

        with pytest.raises(ValueError, match="lacks"):
            flux.read_days(store, "truth", WINTER_DATES[4:])

    def test_compute_days_raises_on_failed_state(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A failing state stops the run and names --skip-failed.'''
        store = _make_store()
        _patch_inputs(monkeypatch, store, _failing_terms)

        with pytest.raises(RuntimeError, match="skip-failed"):
            flux.compute_days(store, "truth", WINTER_DATES[:2])

    def test_load_cache_refuses_other_settings(self, tmp_path: Path) -> None:
        r'''A cache of another kmax asks for --overwrite.'''
        path = tmp_path / flux.CACHE_FILE
        flux.write_cache(_make_cache(WINTER_DATES[:2]), path, SETTINGS)

        with pytest.raises(ValueError, match="--overwrite"):
            flux.load_cache(path, {**SETTINGS, "kmax": 10})

    def test_load_cache_refuses_one_without_the_parts(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A cache written before F1 ... F3 were kept asks to recompute.'''
        path = tmp_path / flux.CACHE_FILE
        flux.write_cache(_make_cache(WINTER_DATES[:2])[["lwa",
                                                        "zonal_flux"]],
                         path, SETTINGS)

        with pytest.raises(ValueError, match="lacks"):
            flux.load_cache(path, SETTINGS)

    def test_main_refuses_a_cache_of_another_kmax(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path,
    ) -> None:
        r'''Another --kmax without --overwrite raises ValueError.'''
        _make_catalog(tmp_path)
        _patch_inputs(monkeypatch, _make_store())
        flux.main(_run_args(tmp_path))

        with pytest.raises(ValueError, match="--overwrite"):
            flux.main(_run_args(tmp_path, "--kmax", "10"))

    def test_load_cache_counts_an_old_cache_as_refine_one(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A cache without refine is refine 1: kept at 1, refused at 4.'''
        new = tmp_path / flux.CACHE_FILE
        path = tmp_path / "old_cache.nc"
        flux.write_cache(_make_cache(WINTER_DATES[:2]), new, SETTINGS)
        with xr.open_dataset(new) as stored:
            old = stored.load()
        del old.attrs["refine"], old.attrs["npart"]
        old.to_netcdf(path)

        kept = flux.load_cache(path, {**SETTINGS, "refine": 1})

        assert kept is not None
        with pytest.raises(ValueError, match="refine"):
            flux.load_cache(path, SETTINGS)

    def test_validate_args_rejects_an_odd_refine(self) -> None:
        r'''--refine 3 raises ValueError before falwa runs.'''
        args = flux.build_parser().parse_args(["--refine", "3"])

        with pytest.raises(ValueError, match="--refine"):
            flux._validate_args(args)

    def test_validate_args_rejects_zero_npart(self) -> None:
        r'''--npart 0 raises ValueError before falwa runs.'''
        args = flux.build_parser().parse_args(["--npart", "0"])

        with pytest.raises(ValueError, match="--npart"):
            flux._validate_args(args)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestTrainFluxCapacityEdgeCases:
    r'''Empty inputs, failed states and fits without enough days.'''

    def test_consecutive_runs_of_no_day(self) -> None:
        r'''No day gives no run.'''
        assert flux.consecutive_runs(pd.DatetimeIndex([])) == []

    def test_compute_days_skip_failed_leaves_the_day_nan(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''With skip_failed the day is NaN with no finite state.'''
        store = _make_store()
        _patch_inputs(monkeypatch, store, _failing_terms)

        data, failed = flux.compute_days(store, "truth",
                                         WINTER_DATES[:2],
                                         skip_failed=True)

        assert len(failed) == 4
        assert np.isnan(data["lwa"].values[1]).all()
        assert data["n_states"].values.tolist() == [4, 0]

    def test_compute_days_needs_a_day(self) -> None:
        r'''No day to compute raises ValueError.'''
        with pytest.raises(ValueError, match="No day"):
            flux.compute_days(_make_store(), "truth",
                              pd.DatetimeIndex([]))

    def test_load_cache_absent_is_none(self, tmp_path: Path) -> None:
        r'''No cache file gives None.'''
        assert flux.load_cache(tmp_path / flux.CACHE_FILE, SETTINGS) is None

    def test_block_means_carry_a_missing_day(self) -> None:
        r'''A block holding a NaN day is NaN; one-day blocks keep days.'''
        table = pd.DataFrame({
            "date": pd.date_range("2000-01-01", periods=8),
            "event_id": "E1", "lon": 30.0, "lat": 45.0,
            "lwa": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]})

        four = flux.block_means(table, 4)
        one = flux.block_means(table, 1)

        assert np.isnan(four["lwa"][0]) and four["lwa"][1] == 6.5
        assert len(one) == 8 and np.isnan(one["lwa"][1])

    def test_binned_means_empty_with_few_days(self) -> None:
        r'''Fewer points than MIN_BIN_POINTS give no bin.'''
        bins = flux.binned_means(np.arange(5.0), np.arange(5.0), 4)

        assert bins.empty
        assert list(bins.columns) == list(flux.BIN_COLUMNS)

    def test_fit_parabola_needs_three_values_of_a(self) -> None:
        r'''Two distinct values of A give a NaN fit; an upward curve none.'''
        flat = flux.fit_parabola(np.array([1.0, 1.0, 2.0, 2.0]),
                                 np.array([1.0, 2.0, 3.0, 4.0]))
        upward = flux.fit_parabola(WINTER_LWA, WINTER_LWA ** 2)

        assert np.isnan(flat["C"]) and flat["n"] == 4
        assert upward["alpha"] == pytest.approx(-1.0)
        assert np.isnan(upward["A_c"]) and np.isnan(upward["F_max"])

    def test_fit_summary_nan_with_too_few_days(self) -> None:
        r'''Fewer than three finite days: NaN fit and share.'''
        table = pd.DataFrame({"lwa": [1.0, np.nan],
                              "zonal_flux": [1.0, 2.0],
                              "event_id": ["E1", "E1"]})

        fit = flux.fit_summary(table)

        assert np.isnan(fit["C"]) and np.isnan(fit["frac_above_A_c"])
        assert fit["n_points"] == 1

    def test_plot_points_without_fit(self, tmp_path: Path) -> None:
        r'''NaN fits draw the days without the parabolas.'''
        table = pd.DataFrame({"lwa": [1.0, 2.0], "zonal_flux": [1.0, 2.0],
                              "zonal_flux_f13": [0.5, 1.0],
                              "event_id": ["E1", "E1"]})

        figure = _plot(table, tmp_path / "x.png")

        labels = [line.get_label() for line in figure.axes[0].lines]
        assert not any(label.endswith(" fit") for label in labels)

    def test_plot_points_keep_far_vertices_off_the_axes(
            self,
            tmp_path: Path,
    ) -> None:
        r'''An A_c beyond the days is not drawn and the axes keep to them.'''
        nearly_linear = 100.0 * WINTER_LWA - 0.01 * WINTER_LWA ** 2
        table = pd.DataFrame({"lwa": WINTER_LWA,
                              "zonal_flux": nearly_linear,
                              "zonal_flux_f13": 0.5 * nearly_linear,
                              "event_id": ["E1"] * 8})
        fits, _ = _series_fits(table)

        figure = _plot(table, tmp_path / "x.png")

        axis = figure.axes[0]
        assert fits["zonal_flux"]["A_c"] == pytest.approx(5000.0)
        assert fits["zonal_flux"]["A_c_within_range"] is False
        assert not [line for line in axis.lines
                    if line.get_linestyle() == "--"]
        assert axis.get_xlim()[1] < 50.0

    def test_main_skip_failed_leaves_the_day_out(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path,
    ) -> None:
        r'''A failed day is NaN, recorded and left out of the fit.'''
        _make_catalog(tmp_path)
        _patch_inputs(monkeypatch, _make_store(), _failing_terms)

        table = flux.main(_run_args(tmp_path, "--skip-failed",
                                    "--average-days", "1"))

        out = tmp_path / "out"
        assert np.isnan(table["lwa"][1]) and table["n_states"][1] == 0
        record = json.loads((out / flux.RECORD_FILE).read_text())
        assert len(record["failed_states"]) == 4
        assert pd.read_csv(out / flux.FIT_FILE)["n_points"][0] == 7
