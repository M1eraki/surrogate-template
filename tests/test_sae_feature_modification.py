# -*- coding: utf-8 -*-
r'''Tests for the SAE feature-modification experiment.

Covers the ``sae.mode=modify`` wiring of evaluation/sae/forecast_sae.py
and the sweep analysis in
evaluation/sae/feature_modification_heatwave.py.
'''

# System modules
import pathlib
from types import SimpleNamespace

# External modules
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from omegaconf import OmegaConf

# Internal modules
from evaluation.sae import feature_modification_heatwave as fmh
from MyModel.interpret.sae import TopKSAE, initialise_sae
from MyModel.interpret.substitution import SAESubstitution


ONLINE_MODE = "sample_centered_unit_norm_online"
INIT_TIMES = pd.date_range("2020-07-05", periods=2, freq="6h")
LEAD_HOURS = np.array([6.0, 12.0, 18.0, 24.0])
LONGITUDE = np.arange(0.0, 360.0, 45.0)
LATITUDE = np.array([-45.0, 0.0, 45.0, 60.0])
SUMMARY_FEATURES = [7652, 3270, 3495, 6242, 4208]


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _build_online_sae() -> TopKSAE:
    r'''Return a small strict GraphCast-mode autoencoder of width 4.'''
    sae = TopKSAE(
        n_input=4, n_dict=8, k=2, k_aux=2, encoder_bias=False,
        unit_norm_decoder=True, normalisation_mode=ONLINE_MODE,
    )
    initialise_sae(
        sae, generator=torch.Generator().manual_seed(19921225)
    )
    sae.eval()
    sae.requires_grad_(False)
    return sae


def _build_network() -> torch.nn.Module:
    r'''Return a module exposing a list of linear blocks.'''
    torch.manual_seed(19921225)
    network = torch.nn.Module()
    network.blocks = torch.nn.ModuleList(
        [torch.nn.Linear(4, 4) for _ in range(2)]
    )
    network.requires_grad_(False)
    return network


def _make_state(offset: float = 0.0) -> np.ndarray:
    r'''Return a deterministic packed forecast array.'''
    rng = np.random.default_rng(seed=19921225)
    shape = (
        INIT_TIMES.size, LEAD_HOURS.size, 1, 2, 2,
        LONGITUDE.size, LATITUDE.size,
    )
    data = 290.0 + rng.normal(size=shape)
    # Z500 slot: geopotential around 5500 m.
    data[:, :, :, 1, 1] = 5500.0 * fmh.GRAVITY
    return (data + offset).astype(np.float32)


def _create_store(path: pathlib.Path, data: np.ndarray) -> pathlib.Path:
    r'''Write a packed forecast store in the det_forecast layout.'''
    dataset = xr.Dataset(
        {
            "truth": (
                (
                    "init_time", "lead_time", "ensemble", "var_name",
                    "level", "longitude", "latitude",
                ),
                data,
            ),
        },
        coords={
            "init_time": INIT_TIMES,
            "lead_time": pd.to_timedelta(LEAD_HOURS, unit="h"),
            "ensemble": [0],
            "var_name": [fmh.T2M_NAME, fmh.Z_NAME],
            "level": [850, 500],
            "longitude": LONGITUDE,
            "latitude": LATITUDE,
        },
    )
    dataset.to_zarr(path, mode="w", consolidated=True)
    return path


def _create_analysis(path: pathlib.Path) -> pathlib.Path:
    r'''Write a packed analysis covering the forecast valid times.'''
    times = pd.date_range("2020-07-05", periods=12, freq="6h")
    rng = np.random.default_rng(seed=19921225)
    data = 290.0 + rng.normal(
        size=(times.size, 2, 2, LONGITUDE.size, LATITUDE.size)
    )
    data[:, 1, 1] = 5500.0 * fmh.GRAVITY
    dataset = xr.Dataset(
        {
            "truth": (
                ("time", "var_name", "level", "longitude", "latitude"),
                data.astype(np.float32),
            ),
        },
        coords={
            "time": times,
            "var_name": [fmh.T2M_NAME, fmh.Z_NAME],
            "level": [850, 500],
            "longitude": LONGITUDE,
            "latitude": LATITUDE,
        },
    )
    dataset.to_zarr(path, mode="w", consolidated=True)
    return path


def _write_blocking_summary_inputs(
        root: pathlib.Path,
        event_id: int = 1,
) -> None:
    r'''Write five comparable per-feature BINX CSV pairs.'''
    dates = pd.date_range("2020-05-24", periods=4, freq="D")
    sources = ["-0.5", "0", "0.5", "ERA5"]
    for rank, feature in enumerate(SUMMARY_FEATURES):
        directory = root / f"event_{event_id:02d}_feature_{feature}"
        directory.mkdir(parents=True)
        rows = []
        for source_index, source in enumerate(sources):
            for lead_days, date in enumerate(dates):
                rows.append({
                    "source": source,
                    "date": date,
                    "lead_days": lead_days,
                    "binx": (
                        0.1 * lead_days + 0.01 * rank
                        + 0.02 * source_index
                    ),
                })
        pd.DataFrame(rows).to_csv(directory / "binx.csv", index=False)
        pd.DataFrame({
            "gamma": [-0.5, 0.0, 0.5],
            "lead_3d": [
                -0.02 - 0.01 * rank, 0.0, 0.03 + 0.01 * rank,
            ],
            "lead_5d": [
                -0.04 - 0.01 * rank, 0.0, 0.05 + 0.01 * rank,
            ],
            "lead_8d": [
                -0.06 - 0.01 * rank, 0.0, 0.07 + 0.01 * rank,
            ],
            "window_mean": [-0.03, 0.0, 0.04],
        }).to_csv(directory / "binx_response.csv", index=False)


def _make_cfg(store_path: pathlib.Path) -> object:
    r'''Return a minimal forecast config in modify mode.'''
    return OmegaConf.create({
        "step_freq": "6h",
        "lead_time": "12h",
        "n_out_steps": 1,
        "ckpt_path": "data/models/x/best.ckpt",
        "io": {"store_path": str(store_path)},
        "sae": {
            "layer_index": 0,
            "meta_path": "meta.npz",
            "sae_path": "sae.pt",
            "mode": "modify",
            "feature_index": 3,
            "gamma": -0.5,
        },
    })


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestFeatureModificationFunctional:
    r'''End-to-end tests for the sweep analysis.'''

    def test_main_writes_check_table_and_figures(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''main checks gamma 0 bitwise and writes every output.'''
        monkeypatch.setattr(fmh, "HAS_CARTOPY", False)
        base = _make_state()
        _create_store(tmp_path / "ref.zarr", base)
        for gamma, offset in (("0", 0.0), ("-0.5", -1.0), ("0.5", 1.0)):
            _create_store(
                tmp_path / f"g{fmh.gamma_tag(gamma)}.zarr", base + offset,
            )
        _create_analysis(tmp_path / "analysis.zarr")

        table = fmh.main([
            "--feature", "7",
            "--gammas", "-0.5", "0", "0.5",
            "--init-time", "2020-07-05T00",
            "--store-template", str(tmp_path / "g{tag}.zarr"),
            "--reference-store", str(tmp_path / "ref.zarr"),
            "--analysis-path", str(tmp_path / "analysis.zarr"),
            "--output-dir", str(tmp_path / "out"),
            "--extent", "-180", "180", "-90", "90",
            "--map-lead-days", "0.5", "1",
            "--response-lead-days", "1",
        ])

        out = tmp_path / "out" / "feature_7"
        check = pd.read_csv(out / "gamma0_check.csv")
        assert bool(check["identical"].all())
        assert len(check) == INIT_TIMES.size
        for name in (
            "regional_diagnostics.csv", "regional_t2m.png",
            "response_vs_gamma.png", "t2m_difference_maps.png",
            "regional_daily_tmax.csv", "response_vs_gamma_tmax.png",
            "tmax_timeseries.png",
        ):
            assert (out / name).exists()
        tmax = pd.read_csv(
            out / "regional_daily_tmax.csv", dtype={"gamma": str},
        )
        tmax_delta = tmax.set_index("gamma")["delta_tmax_mean_vs_gamma0"]
        np.testing.assert_allclose(tmax_delta.loc["0.5"], 1.0, atol=1e-4)
        np.testing.assert_allclose(tmax_delta.loc["0"], 0.0, atol=1e-6)
        assert set(tmax["gamma"]) == {"-0.5", "0", "0.5", "truth"}
        assert tmax["date"].min() == "2020-07-05"
        delta = table.set_index("gamma")["delta_t2m_mean_vs_gamma0"]
        np.testing.assert_allclose(delta.loc["0"], 0.0, atol=1e-6)
        np.testing.assert_allclose(delta.loc["0.5"], 1.0, atol=1e-4)
        np.testing.assert_allclose(delta.loc["-0.5"], -1.0, atol=1e-4)
        z500 = table.set_index("gamma")["z500_mean_m"]
        np.testing.assert_allclose(z500.loc["truth"], 5500.0, rtol=1e-5)

    def test_main_check_only_needs_gamma_zero_store_only(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--check-only compares gamma 0 and reads nothing else.'''
        data = _make_state()
        _create_store(tmp_path / "ref.zarr", data)
        data[0, 1, 0, 0, 0, 2, 2] += 0.5
        _create_store(tmp_path / "g0.zarr", data)

        check = fmh.main([
            "--gammas", "0", "--check-only",
            "--store-template", str(tmp_path / "g{tag}.zarr"),
            "--reference-store", str(tmp_path / "ref.zarr"),
            "--analysis-path", str(tmp_path / "missing.zarr"),
            "--output-dir", str(tmp_path / "out"),
        ])

        assert check["identical"].tolist() == [False, True]
        assert not (tmp_path / "out/feature_1838/regional_t2m.png").exists()

    def test_blocking_summary_writes_two_300dpi_pngs(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Five ranked features form two shared-axis 2-by-3 PNGs.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        pil_image = pytest.importorskip("PIL.Image")
        _write_blocking_summary_inputs(tmp_path)
        captured = []
        original_close = fmb.plt.close

        def capture_close(figure):
            data_axes = list(figure.axes[:5])
            captured.append({
                "titles": [
                    axis.get_title(loc="left") for axis in figure.axes
                ],
                "off": sum(not axis.axison for axis in figure.axes),
                "legends": sum(
                    axis.get_legend() is not None for axis in figure.axes
                ),
                "xlims": [axis.get_xlim() for axis in data_axes],
                "ylims": [axis.get_ylim() for axis in data_axes],
            })
            original_close(figure)

        monkeypatch.setattr(fmb.plt, "close", capture_close)
        outputs = fmb.plot_summary_figures(
            tmp_path, 1, SUMMARY_FEATURES, threshold=0.5,
        )

        expected_titles = [
            "(a) Feature #7652", "(b) Feature #3270",
            "(c) Feature #3495", "(d) Feature #6242",
            "(e) Feature #4208", "",
        ]
        assert [path.name for path in outputs] == [
            "binx_timeseries_top5.png", "binx_response_top5.png",
        ]
        assert all(path.is_file() for path in outputs)
        assert len(captured) == 2
        for metadata in captured:
            assert metadata["titles"] == expected_titles
            assert metadata["off"] == 1
            assert metadata["legends"] == 1
            assert len(set(metadata["xlims"])) == 1
            assert len(set(metadata["ylims"])) == 1
        for path in outputs:
            with pil_image.open(path) as image:
                assert image.info["dpi"][0] == pytest.approx(300, abs=1)

    def test_blocking_summary_only_bypasses_forecast_paths(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Summary-only reads CSVs without forecast or BINX computation.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        _write_blocking_summary_inputs(tmp_path)

        def forbidden(*args, **kwargs):
            raise AssertionError("summary-only opened a forecast path")

        monkeypatch.setattr(fmb, "_check_gamma_zero", forbidden)
        monkeypatch.setattr(fmb, "_forecast_daily_z500", forbidden)
        monkeypatch.setattr(fmb.binx, "open_dataset", forbidden)
        outputs = fmb.main([
            "--summary-only",
            "--event-id", "1",
            "--summary-features", *map(str, SUMMARY_FEATURES),
            "--output-dir", str(tmp_path),
        ])

        assert [path.name for path in outputs] == [
            "binx_timeseries_top5.png", "binx_response_top5.png",
        ]

    def test_build_substitution_passes_feature_and_gamma(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''_build_substitution forwards feature_index and gamma.'''
        pytest.importorskip("flow_forecast")
        from evaluation.sae import forecast_sae

        monkeypatch.setattr(
            forecast_sae, "load_normalisation",
            lambda path: (
                torch.zeros(4), 1.0,
                {"layer_index": 0, "normalisation_mode": ONLINE_MODE},
            ),
        )
        monkeypatch.setattr(
            forecast_sae, "load_sae_checkpoint",
            lambda path: _build_online_sae(),
        )

        class _Module:
            network = _build_network()

        class _Model:
            module = _Module()

        class _Fabric:
            device = torch.device("cpu")

        substitution = forecast_sae._build_substitution(
            _make_cfg(tmp_path / "f.zarr"), _Model(), _Fabric(),
        )

        assert substitution.mode == "modify"
        assert substitution.feature_index == 3
        assert substitution.gamma == pytest.approx(-0.5)
        assert substitution.steps_per_forecast == 2

    def test_step_table_reports_modified_tokens(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Modify runs add n_modified_tokens to the per-step table.'''
        pytest.importorskip("flow_forecast")
        from evaluation.sae import forecast_sae

        network = _build_network()
        substitution = SAESubstitution(
            network, _build_online_sae(), torch.zeros(4), 1.0, 0,
            mode="modify", feature_index=0, gamma=0.1,
            steps_per_forecast=2,
        )
        inputs = torch.randn(
            1, 6, 4, generator=torch.Generator().manual_seed(19921225)
        )
        with substitution:
            for _ in range(2):
                network.blocks[1](network.blocks[0](inputs))

        forecast_sae._write_step_statistics(
            _make_cfg(tmp_path / "f.zarr"), substitution, 6.0,
        )

        table = pd.read_csv(tmp_path / "sae_insitu_by_step.csv")
        assert "n_modified_tokens" in table.columns
        np.testing.assert_array_equal(
            table["n_modified_tokens"].to_numpy(),
            substitution.step_statistics()["n_modified_tokens"],
        )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestFeatureModificationUnittest:
    r'''Isolated tests for the analysis helpers.'''

    @pytest.mark.parametrize(
        ("gamma", "tag"),
        [("-0.05", "m0p05"), ("0", "0"), ("+0.5", "0p5"), ("-1", "m1")],
    )
    def test_gamma_tag_matches_sweep_naming(
            self,
            gamma: str,
            tag: str,
    ) -> None:
        r'''gamma_tag mirrors the bash substitution of the sweep.'''
        assert fmh.gamma_tag(gamma) == tag

    def test_store_path_resolves_relative_to_repository(self) -> None:
        r'''Relative templates resolve from the repository root.'''
        path = fmh.store_path("data/f{feature}_g{tag}.zarr", 5, "-0.1")

        assert path == fmh.REPO_ROOT / "data/f5_gm0p1.zarr"

    def test_read_store_field_selects_init_variable_level(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''read_store_field returns hours and a (lead, lon, lat) field.'''
        data = _make_state()
        store = _create_store(tmp_path / "s.zarr", data)

        with xr.open_zarr(store) as dataset:
            lead, field = fmh.read_store_field(
                dataset, INIT_TIMES[1], fmh.Z_NAME, 500,
            )

        np.testing.assert_allclose(lead, LEAD_HOURS)
        np.testing.assert_allclose(field, data[1, :, 0, 1, 1])

    def test_compare_with_reference_flags_differences(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A single changed value makes one initial state differ.'''
        data = _make_state()
        changed = data.copy()
        changed[1, 2, 0, 0, 0, 3, 1] += 0.25
        left = _create_store(tmp_path / "a.zarr", data)
        right = _create_store(tmp_path / "b.zarr", changed)

        with xr.open_zarr(left) as first, xr.open_zarr(right) as second:
            table = fmh.compare_with_reference(first, second)

        assert table["identical"].tolist() == [True, False]
        assert table["max_abs_diff"].iloc[1] == pytest.approx(
            0.25, abs=1e-4
        )

    def test_compare_with_reference_skips_missing_initial_times(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Initial times absent from the reference are flagged, not read.'''
        data = _make_state()
        left = _create_store(tmp_path / "a.zarr", data)
        right = _create_store(tmp_path / "b.zarr", data)

        with xr.open_zarr(left) as first, xr.open_zarr(right) as second:
            table = fmh.compare_with_reference(
                first, second.isel(init_time=[0]),
            )

        assert table["in_reference"].tolist() == [True, False]
        assert table["identical"].tolist() == [True, False]
        assert np.isnan(table["max_abs_diff"].iloc[1])

    def test_regional_statistics_weights_by_cosine_latitude(self) -> None:
        r'''The mean uses cos(lat) weights; the max ignores outside.'''
        fields = np.zeros((1, LONGITUDE.size, LATITUDE.size))
        fields[0, :, 2] = 1.0
        fields[0, :, 3] = 3.0
        fields[0, 4, 0] = 100.0
        weights = np.cos(np.deg2rad([45.0, 60.0]))
        expected = (weights * [1.0, 3.0]).sum() / weights.sum()

        mean, peak = fmh.regional_statistics(
            fields, LONGITUDE, LATITUDE, (-180.0, 180.0, 30.0, 70.0),
        )

        np.testing.assert_allclose(mean, [expected])
        np.testing.assert_allclose(peak, [3.0])

    def test_blocking_store_template_fills_event(self) -> None:
        r'''The event number is written with two digits.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )

        template = fmb.event_store_template("e{event}_f{feature}", 3)

        assert template == "e03_f{feature}"

    def test_blocking_response_is_difference_to_gamma_zero(self) -> None:
        r'''Lead and window columns hold BINX(gamma) - BINX(0).'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        dates = pd.date_range("2020-09-25", periods=4)
        table = fmb.binx_long_table(
            {
                "0": pd.Series([0.1, 0.2, 0.6, 0.7], index=dates),
                "-0.5": pd.Series([0.1, 0.1, 0.4, 0.3], index=dates),
                "0.5": pd.Series([0.2, 0.4, 0.9, np.nan], index=dates),
            },
            dates[0],
        )

        response = fmb.binx_response(
            table, ["-0.5", "0", "0.5"], "0", [2], dates[1:],
        )

        np.testing.assert_allclose(response["gamma"], [-0.5, 0.0, 0.5])
        np.testing.assert_allclose(
            response["lead_2d"], [-0.2, 0.0, 0.3], atol=1e-12,
        )
        np.testing.assert_allclose(
            response["window_mean"],
            [np.mean([-0.1, -0.2, -0.4]), 0.0, np.mean([0.2, 0.3])],
            atol=1e-12,
        )
        assert table["lead_days"].max() == 3

    def test_load_blocking_summary_tables_preserves_rank_order(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Summary inputs retain the requested feature-rank order.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        _write_blocking_summary_inputs(tmp_path)

        series, responses, start = fmb.load_summary_tables(
            tmp_path, 1, SUMMARY_FEATURES,
        )

        assert list(series) == SUMMARY_FEATURES
        assert list(responses) == SUMMARY_FEATURES
        assert start == pd.Timestamp("2020-05-24")
        assert series[7652]["source"].iloc[0] == "-0.5"

    def test_blocking_map_lead_dates_follow_start(self) -> None:
        r'''Map columns are the start plus each lead, in lead order.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        start = pd.Timestamp("2020-06-06")

        shown = fmb.map_lead_dates(start, [1, 2, 7])

        assert list(shown) == list(
            pd.to_datetime(["2020-06-07", "2020-06-08", "2020-06-13"])
        )

    def test_blocking_map_column_titles_give_lead(self) -> None:
        r'''Column titles read MM-DD (+N d) with N the lead in days.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        start = pd.Timestamp("2020-06-06")

        titles = fmb._map_column_titles(
            fmb.map_lead_dates(start, [1, 7]), start,
        )

        assert titles == ["06-07 (+1 d)", "06-13 (+7 d)"]

    def test_blocking_defaults_read_m8192_k128_sweep(self) -> None:
        r'''Default stores and outputs belong to the m8192_k128 SAE.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )

        args = fmb.build_parser().parse_args([])

        assert "_sae_l7_m8192_k128_modify_" in args.store_template
        assert pathlib.Path(args.output_dir).name == (
            "sae_feature_modification_blocking_m8192_k128"
        )
        assert args.regional_anomaly and args.global_anomaly
        assert args.map_lead_days == [1, 2, 3, 4, 5, 6, 7]
        assert args.clim_path.name == "clim_data_same_arch.zarr"

    def test_blocking_z500_anomaly_subtracts_day_of_year_mean(
            self,
    ) -> None:
        r'''The anomaly removes the climatology of each date's day.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        dates = pd.date_range("2020-05-25", periods=2, freq="D")
        grid = {"latitude": [-45.0, 45.0], "longitude": [0.0, 90.0, 180.0]}
        days = np.arange(1, 367)
        climatology = xr.DataArray(
            np.broadcast_to(days[:, None, None], (366, 2, 3)),
            dims=("dayofyear", "latitude", "longitude"),
            coords={"dayofyear": days, **grid},
        ).astype(np.float32)
        daily = xr.DataArray(
            np.full((2, 2, 3), 5500.0, dtype=np.float32),
            dims=("time", "latitude", "longitude"),
            coords={"time": dates, **grid},
        )

        anomaly = fmb.z500_anomaly(daily, climatology)

        assert anomaly.dims == daily.dims
        np.testing.assert_allclose(
            anomaly.values[:, 1, 2], 5500.0 - dates.dayofyear.to_numpy(),
        )

    def test_blocking_anomaly_levels_are_symmetric_steps(self) -> None:
        r'''Anomaly levels are symmetric 40 gpm steps around zero.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        rows = {
            "ERA5": np.array([[-130.0, 10.0]]),
            "γ = 0": np.array([[50.0, np.nan]]),
        }

        levels = fmb._anomaly_levels(rows)

        np.testing.assert_allclose(levels, -levels[::-1])
        np.testing.assert_allclose(np.diff(levels), fmb.Z500_LEVEL_STEP)
        assert levels[-1] == pytest.approx(160.0)

    def test_blocking_z500_layout_keeps_map_aspect(self) -> None:
        r'''Z500 panels keep the map aspect and the inch margins.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        ns = SimpleNamespace(
            z500_map_lon_min=0.0, z500_map_lon_max=140.0,
            z500_map_lat_min=20.0, z500_map_lat_max=90.0,
        )

        (width, height), spacing = fmb._z500_figure_layout(8, 6, ns)

        panel_width = (
            (spacing["right"] - spacing["left"]) * width
            / (6 + 5 * spacing["wspace"])
        )
        panel_height = (
            (spacing["top"] - spacing["bottom"]) * height
            / (8 + 7 * spacing["hspace"])
        )
        assert panel_width == pytest.approx(fmb.Z500_PANEL_WIDTH_IN)
        assert panel_height == pytest.approx(0.5 * panel_width)
        assert (1.0 - spacing["top"]) * height == pytest.approx(
            fmb.Z500_TOP_IN
        )

    def test_blocking_difference_levels_are_round_and_symmetric(
            self,
    ) -> None:
        r'''Difference levels are even, symmetric and leave outliers out.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        rng = np.random.default_rng(seed=19921225)
        values = rng.normal(scale=10.0, size=400).astype(np.float32)
        values[0] = 1000.0
        rows = {"γ = 0.5": values, "γ = -0.5": np.array([np.nan])}

        levels = fmb._difference_levels(rows)

        np.testing.assert_allclose(levels, -levels[::-1], atol=1e-9)
        np.testing.assert_allclose(np.diff(levels), levels[1] - levels[0])
        assert np.isclose(levels, 0.0).any()
        assert levels[-1] >= np.percentile(
            np.abs(values), fmb.Z500_DIFFERENCE_PERCENTILE,
        )
        assert levels[-1] < 1000.0

    def test_blocking_column_colorbar_layout_uses_bottom_margin(
            self,
    ) -> None:
        r'''Column bars take the bottom margin and wider map gaps.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        ns = SimpleNamespace(
            z500_map_lon_min=0.0, z500_map_lon_max=140.0,
            z500_map_lat_min=20.0, z500_map_lat_max=90.0,
        )

        (width, height), spacing = fmb._z500_figure_layout(
            6, 6, ns, column_colorbars=True,
        )

        assert spacing["bottom"] * height == pytest.approx(
            fmb.Z500_COLUMN_BAR_BOTTOM_IN
        )
        assert (1.0 - spacing["right"]) * width == pytest.approx(
            fmb.Z500_COLUMN_BAR_RIGHT_IN
        )
        panel_width = (
            (spacing["right"] - spacing["left"]) * width
            / (6 + 5 * spacing["wspace"])
        )
        assert panel_width == pytest.approx(fmb.Z500_PANEL_WIDTH_IN)
        assert spacing["wspace"] * panel_width == pytest.approx(
            fmb.Z500_COLUMN_BAR_WSPACE_IN
        )
        assert spacing["hspace"] * 0.5 * panel_width == pytest.approx(
            fmb.Z500_COLUMN_BAR_HSPACE_IN
        )

    @pytest.mark.parametrize(
        ("bound", "tick"),
        [(8.0, 5.0), (40.0, 25.0), (200.0, 100.0), (300.0, 200.0)],
    )
    def test_blocking_column_bar_ticks_stay_inside_bar(
            self,
            bound: float,
            tick: float,
    ) -> None:
        r'''Bar ticks are -t, 0, t with t round and short of the end.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )

        ticks = fmb._column_bar_ticks(bound)

        np.testing.assert_allclose(ticks, [-tick, 0.0, tick])

    def test_blocking_column_colorbars_span_their_column(self) -> None:
        r'''Each column gets its own two-sided bar exactly as wide.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        rng = np.random.default_rng(seed=19921225)
        figure, axes = fmb.plt.subplots(1, 2, figsize=(6.0, 4.0))
        figure.subplots_adjust(bottom=0.5)
        meshes = []
        for axis, scale in zip(axes, (1.0, 10.0)):
            values = rng.normal(scale=scale, size=(4, 8))
            meshes.append(axis.contourf(
                values.astype(np.float32),
                levels=fmb._difference_levels({"γ": values}),
                extend="both",
            ))

        bars = fmb._add_column_colorbars(
            figure, list(axes), meshes, (6.0, 4.0), "difference",
        )

        for axis, bar in zip(axes, bars):
            map_box = axis.get_position()
            bar_box = bar.ax.get_position(original=True)
            assert bar.orientation == "horizontal"
            assert bar.extend == "both"
            assert bar_box.x0 == pytest.approx(map_box.x0)
            assert bar_box.width == pytest.approx(map_box.width)
            assert bar_box.y1 < map_box.y0
            ticks = bar.get_ticks()
            assert len(ticks) == 3
            np.testing.assert_allclose(ticks, -ticks[::-1])
            assert ticks[-1] < bar.vmax
        assert bars[0].vmax < bars[1].vmax
        assert fmb.Z500_COLORBAR_LABELS["difference"] in [
            text.get_text() for text in figure.texts
        ]
        fmb.plt.close(figure)

    def test_blocking_check_only_uses_event_store(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--check-only compares the event's gamma 0 store.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        data = _make_state()
        _create_store(tmp_path / "ref.zarr", data)
        _create_store(tmp_path / "e03_f9_g0.zarr", data)

        check = fmb.main([
            "--event-id", "3", "--feature", "9", "--gammas", "0",
            "--check-only",
            "--store-template",
            str(tmp_path / "e{event}_f{feature}_g{tag}.zarr"),
            "--reference-store", str(tmp_path / "ref.zarr"),
            "--output-dir", str(tmp_path / "out"),
        ])

        assert bool(check["identical"].all())
        assert (tmp_path / "out/event_03_feature_9/gamma0_check.csv").exists()

    def test_daily_maximum_groups_complete_lead_days(self) -> None:
        r'''Day d is the maximum over leads in (24(d-1), 24d].'''
        rng = np.random.default_rng(seed=19921225)
        lead = np.arange(6.0, 61.0, 6.0)
        fields = rng.normal(size=(lead.size, 3, 2))

        days, tmax = fmh.daily_maximum(fields, lead)

        np.testing.assert_array_equal(days, [1, 2])
        np.testing.assert_allclose(tmax[0], fields[:4].max(axis=0))
        np.testing.assert_allclose(tmax[1], fields[4:8].max(axis=0))

    def test_gamma_colors_are_diverging(self) -> None:
        r'''Negative gammas are blue, positive red, zero grey.'''
        colors = fmh.gamma_colors(["-0.5", "-0.1", "0", "0.1", "0.5"])

        assert colors["0"] == fmh.ZERO_GAMMA_COLOR
        assert colors["-0.5"][2] > colors["-0.5"][0]
        assert colors["0.5"][0] > colors["0.5"][2]
        assert colors["0.5"] != colors["0.1"]


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestFeatureModificationErrors:
    r'''Error condition tests for the analysis helpers.'''

    def test_main_without_zero_gamma_raises(self) -> None:
        r'''A sweep without gamma = 0 has no bitwise reference.'''
        with pytest.raises(ValueError, match="gamma = 0"):
            fmh.main(["--gammas", "0.1", "0.5"])

    def test_read_store_field_unknown_variable_raises(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An absent variable raises KeyError.'''
        store = _create_store(tmp_path / "s.zarr", _make_state())

        with xr.open_zarr(store) as dataset:
            with pytest.raises(KeyError, match="absent"):
                fmh.read_store_field(dataset, INIT_TIMES[0], "nope")

    def test_read_store_field_unknown_init_raises(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An initial time outside the store raises KeyError.'''
        store = _create_store(tmp_path / "s.zarr", _make_state())

        with xr.open_zarr(store) as dataset:
            with pytest.raises(KeyError, match="Initial time"):
                fmh.read_store_field(
                    dataset, pd.Timestamp("2021-01-01"), fmh.T2M_NAME,
                )

    def test_daily_maximum_without_complete_day_raises(self) -> None:
        r'''Leads shorter than one full day raise ValueError.'''
        with pytest.raises(ValueError, match="complete forecast day"):
            fmh.daily_maximum(np.zeros((2, 3, 2)), np.array([6.0, 12.0]))

    def test_regional_statistics_empty_region_raises(self) -> None:
        r'''A region without grid points raises ValueError.'''
        with pytest.raises(ValueError, match="no grid point"):
            fmh.regional_statistics(
                np.zeros((1, LONGITUDE.size, LATITUDE.size)),
                LONGITUDE, LATITUDE, (10.0, 20.0, 80.0, 85.0),
            )

    def test_blocking_map_lead_dates_negative_lead_raises(self) -> None:
        r'''A lead before the start raises ValueError.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )

        with pytest.raises(ValueError, match="must not be negative"):
            fmb.map_lead_dates(pd.Timestamp("2020-06-06"), [-1, 1])

    def test_blocking_z500_anomaly_rejects_other_grid(self) -> None:
        r'''A climatology on another grid raises instead of shrinking.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        days = np.arange(1, 367)
        climatology = xr.DataArray(
            np.zeros((366, 2, 2), dtype=np.float32),
            dims=("dayofyear", "latitude", "longitude"),
            coords={
                "dayofyear": days, "latitude": [-45.0, 45.0],
                "longitude": [0.0, 90.0],
            },
        )
        daily = xr.DataArray(
            np.zeros((1, 2, 3), dtype=np.float32),
            dims=("time", "latitude", "longitude"),
            coords={
                "time": pd.date_range("2020-05-25", periods=1),
                "latitude": [-45.0, 45.0],
                "longitude": [0.0, 90.0, 180.0],
            },
        )

        with pytest.raises(ValueError, match="do not match"):
            fmb.z500_anomaly(daily, climatology)

    def test_blocking_summary_requires_five_distinct_features(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A five-panel summary needs five distinct feature IDs.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )

        with pytest.raises(ValueError, match="exactly five distinct"):
            fmb.load_summary_tables(tmp_path, 1, [1, 2, 3, 4, 4])

    def test_blocking_summary_names_missing_feature_file(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A missing CSV error names its feature and filename.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        _write_blocking_summary_inputs(tmp_path)
        missing = (
            tmp_path / "event_01_feature_3495" / "binx_response.csv"
        )
        missing.unlink()

        with pytest.raises(FileNotFoundError, match="3495.*binx_response.csv"):
            fmb.load_summary_tables(tmp_path, 1, SUMMARY_FEATURES)

    def test_blocking_summary_rejects_different_time_keys(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Every feature must describe the same source/date/lead rows.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        _write_blocking_summary_inputs(tmp_path)
        path = tmp_path / "event_01_feature_3270" / "binx.csv"
        table = pd.read_csv(path)
        table.loc[0, "date"] = "2020-06-30"
        table.to_csv(path, index=False)

        with pytest.raises(ValueError, match="date/source/lead"):
            fmb.load_summary_tables(tmp_path, 1, SUMMARY_FEATURES)

    def test_blocking_summary_rejects_different_response_columns(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Every feature must expose the same lead-response columns.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        _write_blocking_summary_inputs(tmp_path)
        path = tmp_path / "event_01_feature_3270" / "binx_response.csv"
        table = pd.read_csv(path).rename(columns={"lead_8d": "lead_9d"})
        table.to_csv(path, index=False)

        with pytest.raises(ValueError, match="response columns"):
            fmb.load_summary_tables(tmp_path, 1, SUMMARY_FEATURES)

    def test_blocking_summary_rejects_different_gammas(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Every feature must use the same gamma sweep.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        _write_blocking_summary_inputs(tmp_path)
        path = tmp_path / "event_01_feature_3270" / "binx_response.csv"
        table = pd.read_csv(path)
        table.loc[0, "gamma"] = -0.3
        table.to_csv(path, index=False)

        with pytest.raises(ValueError, match="gamma values"):
            fmb.load_summary_tables(tmp_path, 1, SUMMARY_FEATURES)

    def test_blocking_summary_reports_missing_required_column(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Malformed input reports the missing column and its file.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        _write_blocking_summary_inputs(tmp_path)
        path = tmp_path / "event_01_feature_3270" / "binx.csv"
        pd.read_csv(path).drop(columns="binx").to_csv(path, index=False)

        with pytest.raises(ValueError, match="binx.csv.*binx"):
            fmb.load_summary_tables(tmp_path, 1, SUMMARY_FEATURES)

    def test_blocking_summary_requires_lead_response_column(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A response table without lead diagnostics cannot be plotted.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        _write_blocking_summary_inputs(tmp_path)
        path = tmp_path / "event_01_feature_3270" / "binx_response.csv"
        table = pd.read_csv(path)
        table.drop(
            columns=[name for name in table if name.startswith("lead_")]
        ).to_csv(path, index=False)

        with pytest.raises(ValueError, match="no lead response columns"):
            fmb.load_summary_tables(tmp_path, 1, SUMMARY_FEATURES)

    def test_open_missing_store_raises(self, tmp_path: pathlib.Path) -> None:
        r'''A missing store raises FileNotFoundError.'''
        with pytest.raises(FileNotFoundError, match="Store not found"):
            fmh._open_zarr(tmp_path / "missing.zarr")
