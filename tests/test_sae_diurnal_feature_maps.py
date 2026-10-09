# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_diurnal_feature_maps.py.

Covers the UTC-hour bookkeeping, the single encoding pass, the diurnal
selection on synthetic spectra and the 4 x 4 figure.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

# Internal modules
from evaluation.sae import plot_sae_diurnal_feature_maps as diurnal
from evaluation.sae import sae_temporal_spectrum as spectrum


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _IdentitySAEStub:
    r'''Encodes each input vector to its positive part.'''

    def __init__(self, width: int) -> None:
        self.n_input = width
        self.n_dict = width

    def encode(self, values: torch.Tensor) -> tuple[torch.Tensor, None]:
        return values.clamp(min=0.0), None


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_series(n_samples: int = 4 * 366) -> np.ndarray:
    r'''Diurnal, semiannual and constant feature series at 6 h spacing.'''
    step = np.arange(n_samples, dtype=np.float64)
    semiannual = np.sin(2.0 * np.pi * step / (4 * 183))
    return np.stack([
        1.0 + np.sin(2.0 * np.pi * step / 4.0) + 0.1 * semiannual,
        semiannual,
        np.ones(n_samples),
    ]).astype(np.float32)


def _token_coordinates() -> tuple[np.ndarray, np.ndarray]:
    r'''Token centres in the model order: longitude patch major.'''
    lon = np.repeat(5.625 + 11.25 * np.arange(32), 16)
    lat = np.tile(-84.375 + 11.25 * np.arange(16), 32)
    return lon, lat


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestDiurnalUnittest:
    r'''Isolated tests for hours, encoding and selection.'''

    def test_cache_hours_reads_utc_hour(self) -> None:
        r'''Synoptic hours are returned as integers.'''
        stamps = np.arange(
            np.datetime64("2020-01-01T00", "h"),
            np.datetime64("2020-01-02T00", "h"),
            np.timedelta64(6, "h"),
        )

        assert diurnal.cache_hours(stamps).tolist() == [0, 6, 12, 18]

    def test_whole_day_samples_drops_an_incomplete_last_day(self) -> None:
        r'''2923 samples keep 2920; whole-day records are unchanged.'''
        assert diurnal.whole_day_samples(2923) == 2920
        assert diurnal.whole_day_samples(1464) == 1464

    def test_scores_work_after_trimming_to_whole_days(self) -> None:
        r'''A 2923-sample record scores once trimmed to whole days.'''
        series = _make_series(2923)
        kept = diurnal.whole_day_samples(series.shape[1])

        scores = diurnal.score_diurnal_features(series[:, :kept], 0.05, 20)

        assert scores["dominant_is_diurnal"].tolist() == [True, False, False]

    def test_noon_longitude_follows_the_sun_westward(self) -> None:
        r'''Local noon is at 180, 90 E, 0 and 90 W for the four hours.'''
        assert [diurnal.noon_longitude(hour) for hour in diurnal.HOURS] == [
            -180.0, 90.0, 0.0, -90.0,
        ]

    def test_encoding_builds_series_and_hourly_means(self) -> None:
        r'''Series are weighted means; maps average each UTC hour.'''
        cache = np.zeros((8, 512, 3), dtype=np.float32)
        cache[:, :, 0] = (np.arange(8) + 1.0)[:, None]
        hours = np.tile(np.asarray(diurnal.HOURS), 2)
        _, token_lat = _token_coordinates()

        series, hourly = diurnal.encode_series_and_hourly_maps(
            _IdentitySAEStub(3), cache, hours,
            spectrum._area_weights(token_lat), torch.device("cpu"), 3,
        )

        np.testing.assert_allclose(series[0], np.arange(8) + 1.0, rtol=1e-6)
        np.testing.assert_allclose(series[1:], 0.0)
        assert hourly.shape == (4, 3, 512)
        np.testing.assert_allclose(hourly[:, 0, 0], [3.0, 4.0, 5.0, 6.0])

    def test_scores_flag_only_the_diurnal_feature(self) -> None:
        r'''Only the 24 h series has its dominant period at 24 h.'''
        scores = diurnal.score_diurnal_features(_make_series(), 0.05, 20)

        assert scores["dominant_is_diurnal"].tolist() == [True, False, False]
        assert scores.loc[0, "dominant_period_days"] == pytest.approx(1.0)
        assert not scores.loc[2, "valid"]

    def test_select_features_ranks_by_24h_band_power(self) -> None:
        r'''Diurnal features are ordered by 24 h band power.'''
        table = pd.DataFrame({
            "feature_index": [0, 1, 2, 3],
            "dominant_is_diurnal": [True, False, True, True],
            "diurnal_band_power": [0.2, 0.9, 0.5, 0.4],
        })

        assert diurnal.select_features(table, 2) == [2, 3]
        assert diurnal.select_features(table, 4, [1, 0]) == [1, 0]


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestDiurnalFunctional:
    r'''Figure-level tests.'''

    def test_plot_draws_one_row_per_feature_and_column_per_hour(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Two features give 2 x 4 maps, hour titles and two bars.'''
        rng = np.random.default_rng(seed=19921225)
        hourly = rng.random((4, 5, 512)).astype(np.float32)
        scores = pd.DataFrame({
            "feature_index": np.arange(5),
            "diurnal_band_power": np.linspace(0.1, 0.5, 5),
        })
        token_lon, token_lat = _token_coordinates()

        figure = diurnal.plot_hourly_maps(
            hourly, [3, 1], scores, token_lon, token_lat, "YlGnBu",
            "nearest", tmp_path / "maps.png", dpi=60,
        )

        maps = figure.axes[:8]
        assert [axis.get_title() for axis in maps[:4]] == [
            "00 UTC", "06 UTC", "12 UTC", "18 UTC",
        ]
        assert len(figure.axes) == 10
        assert (tmp_path / "maps.png").exists()
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestDiurnalErrors:
    r'''Error condition tests.'''

    def test_cache_hours_rejects_off_synoptic_time(self) -> None:
        r'''A 03 UTC time raises ValueError.'''
        with pytest.raises(ValueError, match="unexpected hours"):
            diurnal.cache_hours(
                np.asarray(["2020-01-01T03"], dtype="datetime64[h]")
            )

    def test_whole_day_samples_rejects_less_than_a_day(self) -> None:
        r'''Three 6 h samples do not make a day.'''
        with pytest.raises(ValueError, match="one day"):
            diurnal.whole_day_samples(3)

    def test_select_features_needs_a_diurnal_feature(self) -> None:
        r'''No diurnal feature raises ValueError.'''
        table = pd.DataFrame({
            "feature_index": [0],
            "dominant_is_diurnal": [False],
            "diurnal_band_power": [0.1],
        })

        with pytest.raises(ValueError, match="24 h"):
            diurnal.select_features(table, 4)

    def test_encoding_needs_every_hour(self) -> None:
        r'''A record without 18 UTC raises ValueError.'''
        cache = np.zeros((3, 512, 2), dtype=np.float32)
        _, token_lat = _token_coordinates()

        with pytest.raises(ValueError, match="UTC hour"):
            diurnal.encode_series_and_hourly_maps(
                _IdentitySAEStub(2), cache, np.asarray([0, 6, 12]),
                spectrum._area_weights(token_lat), torch.device("cpu"), 2,
            )
