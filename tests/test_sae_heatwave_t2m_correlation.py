# -*- coding: utf-8 -*-
r'''Tests for the daily T2m-correlated SAE feature selection.

T2m is averaged onto the tokenizer's 2 by 2 patches in token order, and
each day's features are ranked by their Pearson correlation with it over
the 512 tokens.
'''

# System modules

# External modules
import numpy as np
import pytest

# Internal modules
from evaluation.sae.plot_sae_european_heatwave_daily_t2m_correlated_feature import (  # noqa: E501
    downsample_to_tokens,
    rank_features,
    region_token_mask,
    token_centres,
    token_correlations,
)


EUROPE = (-10.0, 60.0, 30.0, 70.0)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _model_coordinates() -> tuple:
    r'''Return the 64 longitudes and 32 latitudes of the model grid.'''
    longitude = np.arange(64, dtype=np.float64) * 5.625
    latitude = np.linspace(-87.1875, 87.1875, 32)
    return longitude, latitude


def _make_day(seed: int = 19921225) -> tuple:
    r'''Return random activations and a token temperature field.'''
    rng = np.random.default_rng(seed=seed)
    target = rng.normal(size=512) * 5.0 + 290.0
    activations = np.maximum(rng.normal(size=(512, 6)), 0.0)
    return activations, target


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestT2mCorrelationFunctional:
    r'''Downsampling and correlation follow the token conventions.'''

    def test_downsample_averages_tokenizer_patches(self) -> None:
        r'''Token t averages lon cells 2(t//16)+{0,1}, lat 2(t%16)+{0,1}.'''
        lon = np.arange(64, dtype=np.float64)[:, None]
        lat = np.arange(32, dtype=np.float64)[None, :]
        fields = np.stack([100.0 * lon + lat, -(100.0 * lon + lat)])

        tokens = downsample_to_tokens(fields)

        token = np.arange(512)
        expected = (
            100.0 * (2 * (token // 16) + 0.5) + (2 * (token % 16) + 0.5)
        )
        assert tokens.shape == (2, 512)
        np.testing.assert_allclose(tokens[0], expected)
        np.testing.assert_allclose(tokens[1], -expected)

    def test_correlations_match_numpy_pearson(self) -> None:
        r'''Every defined correlation equals numpy's corrcoef.'''
        activations, target = _make_day()

        actual = token_correlations(activations, target)

        expected = [
            np.corrcoef(activations[:, j], target)[0, 1]
            for j in range(activations.shape[1])
        ]
        np.testing.assert_allclose(actual, expected, rtol=1e-10)

    def test_token_centres_match_downsampled_coordinates(self) -> None:
        r'''Patch centres are the 2x2 means in the same token order.'''
        longitude, latitude = _model_coordinates()
        lon_field = np.broadcast_to(longitude[:, None], (64, 32))[None]
        lat_field = np.broadcast_to(latitude[None, :], (64, 32))[None]

        token_lon, token_lat = token_centres(longitude, latitude)

        np.testing.assert_allclose(
            token_lon, ((downsample_to_tokens(lon_field)[0] + 180.0)
                        % 360.0) - 180.0,
        )
        np.testing.assert_allclose(
            token_lat, downsample_to_tokens(lat_field)[0],
        )

    def test_region_mask_selects_tokens_with_centres_inside(self) -> None:
        r'''Only patch centres inside the extent count, across 0 deg E.'''
        longitude, latitude = _model_coordinates()
        token_lon, token_lat = token_centres(longitude, latitude)

        mask = region_token_mask(longitude, latitude, EUROPE)

        inside = (
            (token_lon >= -10.0) & (token_lon <= 60.0)
            & (token_lat >= 30.0) & (token_lat <= 70.0)
        )
        np.testing.assert_array_equal(mask, inside)
        # The last patch is centred at 351.5625 deg E, wraps to -8.4375
        # and lies inside the European extent.
        assert np.any(mask & np.isclose(token_lon, -8.4375))
        assert 3 <= int(mask.sum()) < 512

    def test_regional_correlation_uses_only_selected_tokens(self) -> None:
        r'''Outside tokens cannot change a regional correlation.'''
        activations, target = _make_day()
        longitude, latitude = _model_coordinates()
        mask = region_token_mask(longitude, latitude, EUROPE)
        disturbed = activations.copy()
        disturbed[~mask] = 1.0e6

        regional = token_correlations(activations[mask], target[mask])

        np.testing.assert_allclose(
            regional,
            token_correlations(disturbed[mask], target[mask]),
        )
        assert regional.shape == (activations.shape[1],)

    def test_affine_feature_has_unit_correlation(self) -> None:
        r'''A feature proportional to T2m correlates perfectly.'''
        activations, target = _make_day()
        activations[:, 2] = 3.0 * (target - target.min())
        activations[:, 3] = target.max() - target

        actual = token_correlations(activations, target)

        assert actual[2] == pytest.approx(1.0)
        assert actual[3] == pytest.approx(-1.0)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestT2mCorrelationUnittest:
    r'''Undefined correlations and the ranking rules.'''

    def test_constant_feature_has_no_correlation(self) -> None:
        r'''A feature that never fires that day yields NaN.'''
        activations, target = _make_day()
        activations[:, 4] = 0.0

        actual = token_correlations(activations, target)

        assert np.isnan(actual[4])
        assert np.all(np.isfinite(np.delete(actual, 4)))

    def test_rank_orders_by_descending_correlation(self) -> None:
        r'''The highest correlation comes first; NaN is skipped.'''
        correlations = np.array([0.1, np.nan, 0.9, -0.5, 0.4])
        activations = np.ones((512, 5))

        ranked = rank_features(correlations, activations, top_k=3)

        np.testing.assert_array_equal(ranked, [2, 4, 0])

    def test_rank_applies_minimum_active_tokens(self) -> None:
        r'''Features firing on too few tokens are not ranked.'''
        correlations = np.array([0.9, 0.5])
        activations = np.zeros((512, 2))
        activations[:2, 0] = 1.0
        activations[:50, 1] = 1.0

        ranked = rank_features(
            correlations, activations, top_k=2, min_active_tokens=10,
        )

        np.testing.assert_array_equal(ranked, [1])


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestT2mCorrelationErrors:
    r'''Malformed inputs are refused.'''

    def test_downsample_rejects_wrong_grid(self) -> None:
        r'''Fields must be on the 64 by 32 model grid.'''
        with pytest.raises(ValueError, match="64, 32"):
            downsample_to_tokens(np.zeros((1, 32, 64)))

    def test_constant_target_is_refused(self) -> None:
        r'''A constant T2m field has no defined correlation.'''
        activations, _ = _make_day()

        with pytest.raises(ValueError, match="constant"):
            token_correlations(activations, np.full(512, 290.0))

    def test_shape_mismatch_is_refused(self) -> None:
        r'''Activations and target must cover the same tokens.'''
        activations, target = _make_day()

        with pytest.raises(ValueError, match="Expected activations"):
            token_correlations(activations[:256], target)

    def test_single_token_is_refused(self) -> None:
        r'''A correlation needs at least two tokens.'''
        activations, target = _make_day()

        with pytest.raises(ValueError, match="n_tokens >= 2"):
            token_correlations(activations[:1], target[:1])

    def test_region_without_tokens_is_refused(self) -> None:
        r'''An extent holding fewer than three patch centres fails.'''
        longitude, latitude = _model_coordinates()

        with pytest.raises(ValueError, match="inside the map extent"):
            region_token_mask(longitude, latitude, (0.0, 1.0, 0.0, 1.0))

    def test_token_centres_require_model_grid(self) -> None:
        r'''Coordinates must describe the 64 by 32 grid.'''
        with pytest.raises(ValueError, match="64 longitudes"):
            token_centres(np.zeros(32), np.zeros(32))

    def test_non_finite_values_are_refused(self) -> None:
        r'''NaN activations cannot be correlated.'''
        activations, target = _make_day()
        activations[0, 0] = np.nan

        with pytest.raises(ValueError, match="finite"):
            token_correlations(activations, target)

    def test_rank_requires_positive_top_k(self) -> None:
        r'''top_k must be at least one.'''
        with pytest.raises(ValueError, match="top_k"):
            rank_features(np.array([0.5]), np.ones((512, 1)), top_k=0)

    def test_rank_requires_an_eligible_feature(self) -> None:
        r'''A day with no defined correlation cannot select a feature.'''
        with pytest.raises(ValueError, match="No feature"):
            rank_features(
                np.array([np.nan, np.nan]), np.zeros((512, 2)), top_k=1,
            )
