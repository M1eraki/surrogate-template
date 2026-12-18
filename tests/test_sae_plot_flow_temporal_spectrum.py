# -*- coding: utf-8 -*-
r'''Tests for MyModel/flow_sae/plot_flow_sae_temporal_spectrum.py.

Reuses the small strict flow cache of the flow feature-map tests -- two
Euler steps stacked in blocks, 512 tokens, eight six-hourly snapshots
-- and a strict online SAE, with spectral settings scaled to two days.
Each step's series is checked against direct encoding of its block
only, its spectrum against the functions of ``sae_temporal_spectrum``,
the reuse and re-encoding of saved series, the combined figure and
table, and the error conditions.
'''

# System modules
import json
import os
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

# Internal modules
from MyModel.flow_sae import group_flow_times_by_dominant_feature as gft
from MyModel.flow_sae import plot_flow_sae_temporal_spectrum as pst
from evaluation.sae import sae_temporal_spectrum as spectrum
from MyModel.interpret import token_coordinates
from tests.test_sae_plot_flow_feature_maps import (
    DICT_NAME,
    N_DICT,
    N_SNAPSHOTS,
    SEED,
    _create_flow_cache,
    _create_sae_checkpoint,
    _make_direct_codes,
)


# Two days of six-hourly samples resolve periods of 0.5 to 2 days.
SETTINGS = {
    "sample_interval_hours": 6.0,
    "period_min_days": 0.5,
    "period_max_days": 2.0,
    "days_per_year": 365.2425,
    "target_half_width_cycles_per_year": 0.05,
    "figure_width_mm": 120.0,
    "figure_height_mm": 85.0,
    "background_bins_per_side": 2,
    "spectrum_features_per_batch": 5,
    "quantile_frequencies_per_batch": 3,
    "snapshots_per_batch": 3,
    "figure_dpi": 20,
    "targets": {"semidiurnal": 0.5, "diurnal": 1.0},
}
STEP_FILES = (
    "area_weighted_series.npy", "series_provenance.json",
    "feature_timescale_scores.csv", "spectrum_summary.npz",
)
CLOSE = {"rtol": 1e-4, "atol": 1e-6}


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _create_settings(path: pathlib.Path, **overrides: object) -> pathlib.Path:
    r'''Write spectral settings with the keys of sae_spectrum.yaml.'''
    values = {**SETTINGS, **overrides}
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(values), path)
    return path


def _make_argv(flow_run: dict, *extra: str) -> list:
    r'''Return the arguments of a small, fast run on the test cache.'''
    return [
        "--cache-path", str(flow_run["cache_path"]),
        "--sae-path", str(flow_run["sae_path"]),
        "--spectrum-config", str(flow_run["settings_path"]),
        "--output-dir", str(flow_run["output_dir"]),
        "--device", "cpu",
        *extra,
    ]


def _make_expected_series(flow_run: dict, block: int) -> np.ndarray:
    r'''Return the area-weighted series of a block, encoded directly.'''
    _, token_lat = token_coordinates(degrees=True)
    weights = spectrum._area_weights(np.asarray(token_lat))
    codes = _make_direct_codes(flow_run, block)
    return np.einsum("btf,t->fb", codes, weights)


def _count_encodings(monkeypatch: pytest.MonkeyPatch) -> list:
    r'''Record every call of the series encoder, which still runs.'''
    calls = []
    original = spectrum._encode_area_weighted_series

    def _recording(*args: object, **kwargs: object) -> None:
        calls.append(args[-1])
        original(*args, **kwargs)

    monkeypatch.setattr(spectrum, "_encode_area_weighted_series", _recording)
    return calls


@pytest.fixture()
def flow_run(tmp_path: pathlib.Path) -> dict:
    r'''
    Write a flow test cache, a strict SAE and two-day settings.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.

    Returns
    -------
    dict
        The ``cache_dir``, ``cache_path``, ``sae_path``,
        ``settings_path`` and the ``output_dir`` of the spectra.
    '''
    cache_dir = tmp_path / "cache"
    cache_path = _create_flow_cache(cache_dir)
    sae_path = _create_sae_checkpoint(
        cache_dir / DICT_NAME / "sae_best.pt",
    )
    return {
        "cache_dir": cache_dir,
        "cache_path": cache_path,
        "sae_path": sae_path,
        "settings_path": _create_settings(tmp_path / "spectrum.yaml"),
        "output_dir": tmp_path / "spectrum",
    }


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestFlowSpectrumFunctional:
    r'''End-to-end tests for the per-step flow spectra.'''

    def test_main_writes_step_outputs_and_comparison(
            self,
            flow_run: dict,
    ) -> None:
        r'''Each step gets its outputs; the steps share one figure.'''
        pst.main(_make_argv(flow_run))

        output = flow_run["output_dir"]
        for step in ("step01", "step25"):
            for name in STEP_FILES:
                assert (output / step / name).exists()
        assert (output / "figure_sae_timescales_steps01-25.png").exists()
        table = pd.read_csv(output / "timescale_summary_steps01-25.csv")
        assert table["euler_step"].tolist() == [1, 25]
        assert set(table["n_features"]) == {N_DICT}
        assert "share_strongest_diurnal" in table.columns

    def test_main_series_is_area_weighted_mean_of_each_block(
            self,
            flow_run: dict,
    ) -> None:
        r'''A step's series encodes its own block only.'''
        pst.main(_make_argv(flow_run))

        for block, step in enumerate(("step01", "step25")):
            series = np.load(
                flow_run["output_dir"] / step / "area_weighted_series.npy"
            )
            assert series.shape == (N_DICT, N_SNAPSHOTS)
            np.testing.assert_allclose(
                series, _make_expected_series(flow_run, block), **CLOSE,
            )

    def test_main_summary_is_spectrum_of_the_series(
            self,
            flow_run: dict,
    ) -> None:
        r'''Quartiles are those of the det functions on the series.'''
        pst.main(_make_argv(flow_run))

        step_dir = flow_run["output_dir"] / "step25"
        result = spectrum._compute_normalized_spectra(
            np.load(step_dir / "area_weighted_series.npy"), 6.0, 0.5, 2.0,
            5,
        )
        quantiles = spectrum._population_quantiles(result, 3)
        order = np.argsort(result.period_days)
        with np.load(step_dir / "spectrum_summary.npz") as summary:
            np.testing.assert_allclose(
                summary["period_days"], result.period_days[order],
            )
            np.testing.assert_allclose(
                summary["power_median"], quantiles["median"][order],
            )

    def test_main_reuses_saved_series_without_encoding(
            self,
            flow_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A second run draws from the saved series.'''
        pst.main(_make_argv(flow_run))
        figure = (
            flow_run["output_dir"] / "figure_sae_timescales_steps01-25.png"
        )
        figure.unlink()
        calls = _count_encodings(monkeypatch)

        pst.main(_make_argv(flow_run))

        assert calls == []
        assert figure.exists()

    def test_main_reencode_flag_encodes_again(
            self,
            flow_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--reencode encodes every step even with a saved series.'''
        pst.main(_make_argv(flow_run))
        calls = _count_encodings(monkeypatch)

        pst.main(_make_argv(flow_run, "--reencode"))

        assert [path.parent.name for path in calls] == ["step01", "step25"]

    def test_main_reencodes_after_the_sae_changes(
            self,
            flow_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A new SAE checkpoint invalidates the saved series.'''
        pst.main(_make_argv(flow_run))
        stat = flow_run["sae_path"].stat()
        os.utime(
            flow_run["sae_path"],
            ns=(stat.st_atime_ns, stat.st_mtime_ns + 10 ** 9),
        )
        calls = _count_encodings(monkeypatch)

        pst.main(_make_argv(flow_run))

        assert len(calls) == 2


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestFlowSpectrumUnittest:
    r'''Isolated unit tests for the per-step spectrum helpers.'''

    def test_parser_defaults(self) -> None:
        r'''Train cache, the flow SAE and the det settings file.'''
        args = pst.build_parser().parse_args([])

        assert args.cache_path == gft.CACHE_DIR / "train.npy"
        assert args.sae_path == gft.SAE_PATH
        assert args.spectrum_config == pst.CONFIG_PATH
        assert args.euler_steps is None
        assert not args.reencode

    def test_load_spectrum_settings_reads_repo_config(self) -> None:
        r'''Settings are the values of configs/sae/sae_spectrum.yaml.'''
        settings = pst.load_spectrum_settings(pst.CONFIG_PATH)
        config = OmegaConf.load(pst.CONFIG_PATH)

        for key in (*pst.FLOAT_SETTINGS, *pst.INT_SETTINGS):
            assert settings[key] == pytest.approx(float(config[key]))
        assert list(settings["targets"]) == list(config["targets"])
        assert isinstance(settings["figure_dpi"], int)

    def test_step_summary_table_counts_valid_features(self) -> None:
        r'''Medians and shares are over the valid features only.'''
        rows = [
            {"valid": True, "dominant_period_days": 1.0,
             "diurnal_band_power": 0.6, "strongest_target": "diurnal"},
            {"valid": True, "dominant_period_days": 3.0,
             "diurnal_band_power": 0.2, "strongest_target": "annual"},
            {"valid": False, "dominant_period_days": float("nan"),
             "diurnal_band_power": float("nan"), "strongest_target": ""},
        ]

        table = pst.step_summary_table({1: rows}, {"diurnal": 1.0})

        row = table.iloc[0]
        assert (row["n_features"], row["n_valid_features"]) == (3, 2)
        assert row["median_dominant_period_days"] == pytest.approx(2.0)
        assert row["median_diurnal_band_power"] == pytest.approx(0.4)
        assert row["share_strongest_diurnal"] == pytest.approx(0.5)

    def test_reusable_series_checks_record_and_shape(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Only a series with the same record and shape is reused.'''
        record = {"n_samples": 4, "euler_step": 25}
        np.save(tmp_path / pst.SERIES_NAME, np.zeros((3, 4), np.float32))
        (tmp_path / pst.PROVENANCE_NAME).write_text(json.dumps(record))

        assert pst._reusable_series(tmp_path, record, 3)
        assert not pst._reusable_series(
            tmp_path, {**record, "euler_step": 1}, 3,
        )
        assert not pst._reusable_series(tmp_path, record, 5)
        (tmp_path / pst.PROVENANCE_NAME).write_text("{")
        assert not pst._reusable_series(tmp_path, record, 3)

    def test_validate_sample_interval_accepts_six_hours(self) -> None:
        r'''Six-hourly stamps match a six-hour setting.'''
        stamps = np.array(
            ["2020-01-01T00", "2020-01-01T06", "2020-01-01T12"],
            dtype="datetime64[h]",
        )

        pst._validate_sample_interval(stamps, 6.0)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestFlowSpectrumErrors:
    r'''Error condition tests for the per-step flow spectra.'''

    def test_main_rejects_uncached_step(self, flow_run: dict) -> None:
        r'''A step the cache does not hold is refused.'''
        with pytest.raises(ValueError, match=r"\[3\] are not cached"):
            pst.main(_make_argv(flow_run, "--euler-steps", "3"))

    def test_main_rejects_other_sampling_interval(
            self,
            flow_run: dict,
    ) -> None:
        r'''Settings for another sampling interval are refused.'''
        _create_settings(flow_run["settings_path"], sample_interval_hours=3.0)

        with pytest.raises(ValueError, match="sampling interval of 3 h"):
            pst.main(_make_argv(flow_run))

    def test_main_rejects_periods_beyond_the_record(
            self,
            flow_run: dict,
    ) -> None:
        r'''Periods longer than the record are refused before encoding.'''
        _create_settings(flow_run["settings_path"], period_max_days=1000.0)

        with pytest.raises(ValueError, match="resolvable range"):
            pst.main(_make_argv(flow_run))

        assert not flow_run["output_dir"].exists()

    def test_main_rejects_missing_sae(self, flow_run: dict) -> None:
        r'''A missing SAE checkpoint is reported by name.'''
        argv = _make_argv(flow_run)
        argv[argv.index("--sae-path") + 1] = str(
            flow_run["cache_dir"] / "missing.pt"
        )

        with pytest.raises(FileNotFoundError, match="SAE checkpoint"):
            pst.main(argv)

    def test_main_rejects_batch_below_one(self, flow_run: dict) -> None:
        r'''--snapshots-per-batch below one is refused.'''
        with pytest.raises(ValueError, match="--snapshots-per-batch"):
            pst.main(_make_argv(flow_run, "--snapshots-per-batch", "0"))

    def test_load_spectrum_settings_rejects_missing_keys(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Missing files and settings are reported.'''
        path = tmp_path / "spectrum.yaml"
        with pytest.raises(FileNotFoundError, match="spectrum settings"):
            pst.load_spectrum_settings(path)

        OmegaConf.save(OmegaConf.create({"period_min_days": 0.5}), path)
        with pytest.raises(ValueError, match="lacks the settings"):
            pst.load_spectrum_settings(path)

    def test_plot_step_spectra_rejects_different_period_axes(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Steps of different record lengths cannot share the axis.'''
        rng = np.random.default_rng(seed=SEED)
        spectra = []
        for step, n_samples in ((1, 8), (25, 10)):
            result = spectrum._compute_normalized_spectra(
                rng.normal(size=(4, n_samples)), 6.0, 0.5, 2.0, 4,
            )
            spectra.append({
                "step": step, "pseudo_time": 0.0, "result": result,
                "quantiles": spectrum._population_quantiles(result, 3),
            })

        with pytest.raises(ValueError, match="different period axes"):
            pst.plot_step_spectra(
                tmp_path / "steps.png", spectra, dict(SETTINGS), 20,
            )

    def test_validate_sample_interval_rejects_single_snapshot(self) -> None:
        r'''One snapshot has no spacing.'''
        with pytest.raises(ValueError, match="more than one snapshot"):
            pst._validate_sample_interval(
                np.array(["2020-01-01T00"], dtype="datetime64[h]"), 6.0,
            )


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestFlowSpectrumEdgeCases:
    r'''Boundary condition tests for the per-step flow spectra.'''

    def test_main_single_step(self, flow_run: dict) -> None:
        r'''One step is drawn alone under its own label.'''
        pst.main(_make_argv(flow_run, "--euler-steps", "25"))

        output = flow_run["output_dir"]
        assert (output / "figure_sae_timescales_step25.png").exists()
        table = pd.read_csv(output / "timescale_summary_step25.csv")
        assert table["euler_step"].tolist() == [25]
        assert not (output / "step01").exists()

    def test_main_records_the_step_provenance(self, flow_run: dict) -> None:
        r'''The record names the step and its number of samples.'''
        pst.main(_make_argv(flow_run, "--euler-steps", "1"))

        record = json.loads(
            (flow_run["output_dir"] / "step01" / "series_provenance.json")
            .read_text()
        )
        assert record["euler_step"] == 1
        assert record["n_samples"] == N_SNAPSHOTS
        assert record["sae_path"] == str(flow_run["sae_path"].resolve())
