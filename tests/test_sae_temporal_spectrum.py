# -*- coding: utf-8 -*-
r'''Tests for the SAE area-weighted temporal-spectrum workflow.'''

# System modules
from pathlib import Path

# External modules
from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

# Internal modules


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_spectrum_config_targets_only_main_sae() -> None:
    r'''The defaults use the main dictionary and one PNG figure.'''
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        cfg = compose(config_name="sae/sae_spectrum")

    assert cfg.layer_index == 7
    assert cfg.sae_path.endswith("dict_m4096_k32/sae_best.pt")
    assert cfg.cache_path.endswith("layer7/train.npy")
    assert cfg.output_names.figure == "figure_sae_timescales.png"
    assert set(cfg.targets) == {
        "semidiurnal", "diurnal", "semiannual", "annual",
    }
    assert "unweighted" not in str(cfg).lower()
    assert not hasattr(cfg, "c1")
    assert not hasattr(cfg, "c2")


def test_area_weights_are_normalized_cosine_latitude() -> None:
    r'''Weights equal normalized cosine cell areas.'''
    from evaluation.sae.sae_temporal_spectrum import _area_weights

    actual = _area_weights(np.array([-60.0, 0.0, 60.0]))

    np.testing.assert_allclose(actual, [0.25, 0.5, 0.25])
    assert actual.sum() == pytest.approx(1.0)


def test_weighted_spatial_mean_matches_known_field() -> None:
    r'''Token activations reduce with supplied spatial weights.'''
    from evaluation.sae.sae_temporal_spectrum import _weighted_spatial_mean

    values = np.array(
        [[[1.0, 2.0], [3.0, 4.0], [5.0, 8.0]]]
    )

    actual = _weighted_spatial_mean(
        values, np.array([0.25, 0.5, 0.25])
    )

    np.testing.assert_allclose(actual, [[3.0, 4.5]])


@pytest.mark.parametrize(
    "times, message",
    [
        (np.array([0.0, 1.0, np.nan]), "finite"),
        (np.array([0.0, 1.0, 1.0]), "strictly increasing"),
        (np.array([0.0, 1.0, 3.0]), "gap"),
    ],
)
def test_cache_metadata_rejects_bad_times(
        times: np.ndarray,
        message: str,
) -> None:
    r'''Bad timestamp sequences fail before encoding.'''
    from evaluation.sae.sae_temporal_spectrum import _validate_cache_metadata

    with pytest.raises(ValueError, match=message):
        _validate_cache_metadata(
            (3, 2, 4), times, np.array([-30.0, 30.0]), 4
        )


def test_cache_metadata_rejects_width_mismatch() -> None:
    r'''Cache input width must agree with the trained SAE.'''
    from evaluation.sae.sae_temporal_spectrum import _validate_cache_metadata

    with pytest.raises(ValueError, match="n_input"):
        _validate_cache_metadata(
            (3, 2, 5),
            np.arange(3),
            np.array([-30.0, 30.0]),
            4,
        )


class IdentityFeatureSAE(torch.nn.Module):
    r'''Tiny encoder exposing the production interface.'''

    def __init__(self) -> None:
        super().__init__()
        self.n_input = 2
        self.n_dict = 2

    def encode(
            self,
            values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Return values unchanged.'''
        return values, values


def test_encode_writes_only_weighted_series(
        tmp_path: Path,
) -> None:
    r'''Streaming writes feature-by-time float32 output.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _encode_area_weighted_series,
    )

    cache = np.array(
        [
            [[1.0, 2.0], [3.0, 6.0]],
            [[5.0, 4.0], [1.0, 8.0]],
        ],
        dtype=np.float16,
    )
    output = tmp_path / "area_weighted_series.npy"

    _encode_area_weighted_series(
        IdentityFeatureSAE(),
        cache,
        np.array([0.25, 0.75]),
        torch.device("cpu"),
        1,
        output,
    )

    actual = np.load(output)
    np.testing.assert_allclose(
        actual,
        np.array([[2.5, 2.0], [5.0, 7.0]]),
    )
    assert actual.dtype == np.float32
    assert not list(tmp_path.glob("*unweighted*"))
    assert not list(tmp_path.glob("*.tmp.npy"))


def test_existing_output_requires_overwrite(
        tmp_path: Path,
) -> None:
    r'''A completed artifact prevents accidental replacement.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _output_paths,
        _refuse_existing_outputs,
    )

    paths = _output_paths(
        tmp_path,
        {
            "series": "area_weighted_series.npy",
            "scores": "feature_timescale_scores.csv",
            "summary": "spectrum_summary.npz",
            "figure": "figure_sae_timescales.png",
        },
    )
    paths["figure"].touch()

    with pytest.raises(FileExistsError, match="overwrite=true"):
        _refuse_existing_outputs(paths, overwrite=False)


def test_load_sae_rebuilds_checkpoint(tmp_path: Path) -> None:
    r'''Checkpoint loading restores dimensions and frozen eval mode.'''
    from MyModel.interpret import TopKSAE
    from evaluation.sae.sae_temporal_spectrum import _load_sae

    source = TopKSAE(
        n_input=2,
        n_dict=4,
        k=1,
        k_aux=2,
        aux_alpha=0.125,
    )
    path = tmp_path / "sae.pt"
    torch.save(
        {
            "state_dict": source.state_dict(),
            "n_input": 2,
            "n_dict": 4,
            "k": 1,
            "k_aux": 2,
            "aux_alpha": 0.125,
        },
        path,
    )

    loaded = _load_sae(path, torch.device("cpu"))

    assert loaded.n_input == 2
    assert loaded.n_dict == 4
    assert not loaded.training
    assert not any(
        parameter.requires_grad
        for parameter in loaded.parameters()
    )


def _cosine(period_days: float, n_samples: int) -> np.ndarray:
    r'''Return a six-hourly cosine with the requested period.'''
    days = np.arange(n_samples, dtype=np.float64) * 0.25
    return np.cos(2.0 * np.pi * days / period_days)


def test_four_synthetic_periods_are_recovered() -> None:
    r'''Dominant bins recover the four physical scales.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _compute_normalized_spectra,
    )

    n_samples = 4 * 365 * 4
    expected = np.array([0.5, 1.0, 182.5, 365.0])
    series = np.stack(
        [_cosine(value, n_samples) for value in expected]
    )

    result = _compute_normalized_spectra(
        series,
        6.0,
        0.5,
        1000.0,
        features_per_batch=2,
    )
    peaks = result.period_days[
        np.argmax(result.normalized_power, axis=1)
    ]

    np.testing.assert_allclose(
        peaks[:2], expected[:2], atol=1e-12
    )
    np.testing.assert_allclose(
        peaks[2:], expected[2:], rtol=0.01
    )
    assert result.nyquist_period_days == pytest.approx(0.5)


def test_full_resolvable_spectrum_sums_to_one() -> None:
    r'''All positive-frequency power is normalized per feature.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _compute_normalized_spectra,
    )

    result = _compute_normalized_spectra(
        np.stack([_cosine(1.0, 400), _cosine(25.0, 400)]),
        6.0,
        0.5,
        100.0,
        features_per_batch=1,
    )

    np.testing.assert_allclose(
        result.normalized_power.sum(axis=1),
        1.0,
        atol=1e-6,
    )


def test_constant_feature_is_excluded() -> None:
    r'''A constant feature receives no artificial spectrum.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _compute_normalized_spectra,
    )

    result = _compute_normalized_spectra(
        np.stack([np.ones(400), _cosine(1.0, 400)]),
        6.0,
        0.5,
        100.0,
        features_per_batch=2,
    )

    np.testing.assert_array_equal(
        result.valid_feature, [False, True]
    )
    assert np.all(np.isnan(result.normalized_power[0]))


def test_annual_feature_selects_annual_target() -> None:
    r'''An annual signal ranks the annual named band first.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _compute_normalized_spectra,
        _score_features,
    )

    n_samples = 4 * 365 * 4
    result = _compute_normalized_spectra(
        _cosine(365.0, n_samples)[None, :],
        6.0,
        0.5,
        1000.0,
        features_per_batch=1,
    )

    rows = _score_features(
        result,
        {
            "semidiurnal": 0.5,
            "diurnal": 1.0,
            "semiannual": 182.62125,
            "annual": 365.2425,
        },
        0.05,
        365.2425,
        20,
    )

    assert rows[0]["strongest_target"] == "annual"
    assert rows[0]["annual_peak_to_background"] > 1.0


def test_unresolvable_period_limit_raises() -> None:
    r'''The interval cannot extend beyond physical resolution.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _validate_period_limits,
    )

    with pytest.raises(ValueError, match="resolvable"):
        _validate_period_limits(
            100,
            6.0,
            0.25,
            25.0,
            [0.5, 1.0],
        )


def test_nonfinite_series_is_rejected() -> None:
    r'''A non-finite activation series aborts spectral analysis.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _compute_normalized_spectra,
    )

    series = np.ones((1, 100), dtype=np.float64)
    series[0, 4] = np.nan

    with pytest.raises(ValueError, match="finite"):
        _compute_normalized_spectra(
            series,
            6.0,
            0.5,
            25.0,
            features_per_batch=1,
        )


def _small_spectrum_result() -> object:
    r'''Return two valid spectra and one excluded feature.'''
    from evaluation.sae.sae_temporal_spectrum import SpectrumResult

    frequency = np.array([2.0, 1.0, 0.01, 0.005, 0.0025])
    power = np.array(
        [
            [0.4, 0.2, 0.1, 0.2, 0.1],
            [0.2, 0.4, 0.2, 0.1, 0.1],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    return SpectrumResult(
        frequency_cycles_per_day=frequency,
        period_days=1.0 / frequency,
        normalized_power=power,
        valid_feature=np.array([True, True, False]),
        nyquist_period_days=0.5,
    )


def test_population_quantiles_exclude_invalid_rows() -> None:
    r'''Quartiles are ordered and use only valid features.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _population_quantiles,
    )

    quantiles = _population_quantiles(
        _small_spectrum_result(), frequencies_per_batch=2
    )

    assert np.all(quantiles["q25"] <= quantiles["median"])
    assert np.all(quantiles["median"] <= quantiles["q75"])


def test_output_validation_rejects_reversed_quantiles() -> None:
    r'''Invalid population ordering cannot be finalized.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _population_quantiles,
        _validate_spectrum_outputs,
    )

    result = _small_spectrum_result()
    quantiles = _population_quantiles(result, 2)
    quantiles["q25"][0] = quantiles["q75"][0] + 1.0

    with pytest.raises(ValueError, match="ordered"):
        _validate_spectrum_outputs(result, quantiles)


def test_summary_records_excluded_features(tmp_path: Path) -> None:
    r'''NPZ records validity and fixed analysis definitions.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _population_quantiles,
        _write_summary_npz,
    )

    result = _small_spectrum_result()
    path = tmp_path / "spectrum_summary.npz"
    _write_summary_npz(
        path,
        result,
        _population_quantiles(result, 2),
        {"annual": 365.2425},
        {
            "sample_interval_hours": 6.0,
            "source_cache_path": "cache.npy",
            "source_meta_path": "meta.npz",
            "source_sae_path": "sae.pt",
        },
        0.05,
    )

    with np.load(path) as saved:
        np.testing.assert_array_equal(
            saved["excluded_feature_indices"], [2]
        )
        assert int(saved["n_valid_features"]) == 2
        assert (
            str(saved["weight_definition"])
            == "normalized_cos_latitude"
        )
        assert (
            str(saved["time_axis_definition"])
            == "sample_order_fixed_dt"
        )
        assert "target_frequency_cycles_per_day" in saved
        assert np.all(np.diff(saved["period_days"]) > 0.0)


def test_score_csv_has_fixed_columns_and_excluded_row(
        tmp_path: Path,
) -> None:
    r'''CSV is flat, ordered, and retains invalid features.'''
    from evaluation.sae.sae_temporal_spectrum import _write_scores_csv

    rows = [
        {
            "feature_index": 0,
            "valid": True,
            "dominant_period_days": 1.0,
            "dominant_normalized_power": 0.4,
            "semidiurnal_band_power": 0.2,
            "semidiurnal_peak_to_background": 2.0,
            "diurnal_band_power": 0.4,
            "diurnal_peak_to_background": 4.0,
            "semiannual_band_power": 0.1,
            "semiannual_peak_to_background": 1.0,
            "annual_band_power": 0.1,
            "annual_peak_to_background": 1.0,
            "strongest_target": "diurnal",
        },
        {
            "feature_index": 1,
            "valid": False,
            "dominant_period_days": float("nan"),
            "dominant_normalized_power": float("nan"),
            "semidiurnal_band_power": float("nan"),
            "semidiurnal_peak_to_background": float("nan"),
            "diurnal_band_power": float("nan"),
            "diurnal_peak_to_background": float("nan"),
            "semiannual_band_power": float("nan"),
            "semiannual_peak_to_background": float("nan"),
            "annual_band_power": float("nan"),
            "annual_peak_to_background": float("nan"),
            "strongest_target": "",
        },
    ]
    path = tmp_path / "feature_timescale_scores.csv"

    _write_scores_csv(path, rows)

    lines = path.read_text().splitlines()
    assert lines[0].split(",") == list(rows[0])
    assert len(lines) == 3


def test_plot_writes_png_only(tmp_path: Path) -> None:
    r'''Renderer writes a readable PNG and no vector side product.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _plot_population_spectrum,
        _population_quantiles,
    )

    result = _small_spectrum_result()
    output = tmp_path / "figure_sae_timescales.png"
    _plot_population_spectrum(
        output,
        result,
        _population_quantiles(result, 2),
        {
            "semidiurnal": 0.5,
            "diurnal": 1.0,
            "semiannual": 182.62125,
            "annual": 365.2425,
        },
        0.5,
        1000.0,
        89.0,
        65.0,
        100,
    )

    import matplotlib.image as mpimg

    assert mpimg.imread(output).ndim in (2, 3)
    assert not list(tmp_path.glob("*.pdf"))
    assert not list(tmp_path.glob("*.svg"))
    assert not list(tmp_path.glob("*.tif*"))


def test_plot_uses_configured_period_boundaries(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    r'''Axes include the physical Nyquist and configured upper limit.'''
    import matplotlib.axes

    from evaluation.sae.sae_temporal_spectrum import (
        _plot_population_spectrum,
        _population_quantiles,
    )

    captured = []
    original = matplotlib.axes.Axes.set_xlim

    def capture_limits(
            axis: object,
            *args: object,
            **kwargs: object,
    ) -> object:
        r'''Record explicit limits while retaining Matplotlib behavior.'''
        if len(args) >= 2:
            captured.append((args[0], args[1]))
        return original(axis, *args, **kwargs)

    monkeypatch.setattr(
        matplotlib.axes.Axes, "set_xlim", capture_limits
    )
    result = _small_spectrum_result()

    _plot_population_spectrum(
        tmp_path / "bounded.png",
        result,
        _population_quantiles(result, 2),
        {
            "semidiurnal": 0.5,
            "diurnal": 1.0,
            "semiannual": 182.62125,
            "annual": 365.2425,
        },
        period_min_days=0.5,
        period_max_days=1000.0,
        width_mm=89.0,
        height_mm=65.0,
        dpi=80,
    )

    assert (0.5, 1000.0) in captured


def test_missing_source_path_fails_first(tmp_path: Path) -> None:
    r'''Missing cache, metadata, or checkpoint fails preflight.'''
    from evaluation.sae.sae_temporal_spectrum import (
        _validate_source_paths,
    )

    with pytest.raises(FileNotFoundError, match="cache"):
        _validate_source_paths(
            tmp_path / "cache.npy",
            tmp_path / "meta.npz",
            tmp_path / "sae.pt",
        )


def test_spectrum_task_writes_exact_output_set(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    r'''Tiny end-to-end run writes the four approved artifacts.'''
    from evaluation.sae.sae_temporal_spectrum import spectrum_task

    cache = np.zeros((400, 2, 2), dtype=np.float16)
    cache[:, :, 0] = _cosine(1.0, 400)[:, None]
    cache[:, :, 1] = _cosine(25.0, 400)[:, None]
    cache_path = tmp_path / "cache.npy"
    meta_path = tmp_path / "meta.npz"
    sae_path = tmp_path / "sae.pt"
    out_dir = tmp_path / "spectrum"
    np.save(cache_path, cache)
    np.savez(
        meta_path,
        times=np.arange(400, dtype=np.float64),
        token_lat=np.array([-30.0, 30.0]),
    )
    sae_path.touch()
    monkeypatch.setattr(
        "evaluation.sae.sae_temporal_spectrum._load_sae",
        lambda path, device: IdentityFeatureSAE(),
    )
    cfg = OmegaConf.create(
        {
            "cache_path": str(cache_path),
            "meta_path": str(meta_path),
            "sae_path": str(sae_path),
            "out_dir": str(out_dir),
            "snapshots_per_batch": 32,
            "spectrum_features_per_batch": 1,
            "quantile_frequencies_per_batch": 32,
            "sample_interval_hours": 6.0,
            "period_min_days": 0.5,
            "period_max_days": 100.0,
            "days_per_year": 365.2425,
            "target_half_width_cycles_per_year": 100.0,
            "background_bins_per_side": 2,
            "targets": {
                "semidiurnal": 0.5,
                "diurnal": 1.0,
                "semiannual": 20.0,
                "annual": 50.0,
            },
            "output_names": {
                "series": "area_weighted_series.npy",
                "scores": "feature_timescale_scores.csv",
                "summary": "spectrum_summary.npz",
                "figure": "figure_sae_timescales.png",
            },
            "figure_width_mm": 89.0,
            "figure_height_mm": 65.0,
            "figure_dpi": 80,
            "overwrite": False,
            "device": "cpu",
        }
    )

    spectrum_task(cfg)

    assert sorted(path.name for path in out_dir.iterdir()) == [
        "area_weighted_series.npy",
        "feature_timescale_scores.csv",
        "figure_sae_timescales.png",
        "spectrum_summary.npz",
    ]
