# -*- coding: utf-8 -*-
r'''Tests for the SAE feature-modification experiment.

Covers the ``sae.mode=modify`` wiring of evaluation/sae/forecast_sae.py
and the sweep analysis in
evaluation/sae/feature_modification_heatwave.py.
'''

# System modules
import pathlib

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

    def test_blocking_map_dates_follow_stride(self) -> None:
        r'''Map columns start at the event start and keep every n-th.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )
        dates = pd.date_range("2020-09-25", periods=11)

        shown = fmb.map_dates(dates, 2, 4)

        assert list(shown) == list(dates[[0, 2, 4, 6]])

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

    def test_blocking_map_dates_non_positive_stride_raises(self) -> None:
        r'''A zero stride raises ValueError.'''
        fmb = pytest.importorskip(
            "evaluation.sae.feature_modification_blocking"
        )

        with pytest.raises(ValueError, match="positive"):
            fmb.map_dates(pd.date_range("2020-09-25", periods=3), 0, 2)

    def test_open_missing_store_raises(self, tmp_path: pathlib.Path) -> None:
        r'''A missing store raises FileNotFoundError.'''
        with pytest.raises(FileNotFoundError, match="Store not found"):
            fmh._open_zarr(tmp_path / "missing.zarr")
