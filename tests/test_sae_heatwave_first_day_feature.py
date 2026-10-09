# -*- coding: utf-8 -*-
r'''Tests for first-day feature tracking in the heatwave daily-max plot.

``daily`` picks a new maximum feature each day; ``first-day`` picks it on
the first day and follows that feature through the rest of the event.
'''

# System modules

# External modules
import numpy as np
import pytest

# Internal modules
from evaluation.sae.plot_sae_european_heatwave_daily_max_feature import (
    _selection_kind,
    select_event_features,
    select_ranked_feature,
)
from evaluation.sae.plot_sae_ural_blocking_daily_max_feature import (
    select_daily_winner_for_scope,
)


EUROPE = (-10.0, 60.0, 30.0, 70.0)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_event() -> tuple:
    r'''Return three days of activations and token coordinates.

    Feature 2 wins day 0 at token 10, feature 1 wins day 1 while feature 2
    peaks at token 20, and feature 2 is silent on day 2. Feature 3 is the
    strongest anywhere on day 0 but sits outside Europe at token 300.
    '''
    days = [np.zeros((512, 4)) for _ in range(3)]
    days[0][10, 2] = 5.0
    days[0][300, 3] = 9.0
    days[1][20, 2] = 2.0
    days[1][40, 1] = 7.0
    days[2][60, 1] = 4.0
    token_lon = np.full(512, 100.0)
    token_lat = np.full(512, -60.0)
    token_lon[[10, 20, 40, 60]] = 10.0
    token_lat[[10, 20, 40, 60]] = 50.0
    return days, token_lon, token_lat


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestFirstDayFeatureFunctional:
    r'''Daily and first-day selections over a synthetic event.'''

    def test_daily_tracking_reselects_every_day(self) -> None:
        r'''daily keeps the existing per-day maximum.'''
        days, lon, lat = _make_event()

        selected = select_event_features(
            days, "global", "daily", lon, lat, EUROPE,
        )

        assert [item[0] for item in selected] == [3, 1, 1]

    def test_first_day_tracking_follows_one_feature(self) -> None:
        r'''first-day draws the region winner of day 0 on every day.'''
        days, lon, lat = _make_event()

        selected = select_event_features(
            days, "region", "first-day", lon, lat, EUROPE,
        )

        assert [item[0] for item in selected] == [2, 2, 2]
        assert [item[1] for item in selected][:2] == [10, 20]
        assert [item[2] for item in selected] == [5.0, 2.0, 0.0]
        for day, (_, _, _, token_map) in zip(days, selected):
            np.testing.assert_array_equal(
                token_map, day[:, 2].reshape(32, 16),
            )

    def test_first_day_global_scope_uses_global_winner(self) -> None:
        r'''With the global scope, day 0's global winner is followed.'''
        days, lon, lat = _make_event()

        selected = select_event_features(
            days, "global", "first-day", lon, lat, EUROPE,
        )

        assert [item[0] for item in selected] == [3, 3, 3]
        assert selected[0][2] == 9.0
        assert selected[1][2] == 0.0


class TestFeatureRankFunctional:
    r'''Ranked selections by each feature's in-scope peak.'''

    def test_rank_one_matches_daily_maximum(self) -> None:
        r'''Rank 1 is exactly the original daily-maximum selection.'''
        days, lon, lat = _make_event()

        for scope in ("global", "region"):
            ranked = select_ranked_feature(
                days[0], 1, scope, lon, lat, EUROPE,
            )
            original = select_daily_winner_for_scope(
                days[0], scope, lon, lat, EUROPE,
            )
            assert ranked[:3] == original[:3]
            np.testing.assert_array_equal(ranked[3], original[3])

    def test_rank_two_is_a_different_feature(self) -> None:
        r'''Rank 2 is the next distinct feature, not rank 1's next token.'''
        days, lon, lat = _make_event()
        days[0][11, 3] = 8.0

        feature, token, peak, token_map = select_ranked_feature(
            days[0], 2, "global", lon, lat, EUROPE,
        )

        assert (feature, token, peak) == (2, 10, 5.0)
        np.testing.assert_array_equal(
            token_map, days[0][:, 2].reshape(32, 16),
        )

    def test_daily_rank_two_reselects_each_day(self) -> None:
        r'''Daily tracking takes the second-ranked feature every day.'''
        days, lon, lat = _make_event()

        selected = select_event_features(
            days, "global", "daily", lon, lat, EUROPE, rank=2,
        )

        assert [item[0] for item in selected][:2] == [2, 2]
        assert [item[2] for item in selected][:2] == [5.0, 2.0]

    def test_first_day_rank_two_follows_that_feature(self) -> None:
        r'''First-day tracking follows day 0's second-ranked feature.'''
        days, lon, lat = _make_event()

        selected = select_event_features(
            days, "global", "first-day", lon, lat, EUROPE, rank=2,
        )

        assert [item[0] for item in selected] == [2, 2, 2]
        assert [item[2] for item in selected] == [5.0, 2.0, 0.0]

    def test_selection_kind_keeps_default_name(self) -> None:
        r'''Only non-default choices change the output file names.'''
        assert _selection_kind("daily", 1) == "daily_max_feature"
        assert _selection_kind("first-day", 1) == "first_day_max_feature"
        assert _selection_kind("daily", 2) == "daily_rank2_feature"
        assert _selection_kind("first-day", 3) == "first_day_rank3_feature"


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestFirstDayFeatureErrors:
    r'''Invalid inputs are refused.'''

    def test_unknown_tracking_is_refused(self) -> None:
        r'''Only daily and first-day are supported.'''
        days, lon, lat = _make_event()

        with pytest.raises(ValueError, match="feature tracking"):
            select_event_features(days, "global", "weekly", lon, lat, EUROPE)

    @pytest.mark.parametrize("rank", [0, 5])
    def test_rank_outside_dictionary_is_refused(self, rank: int) -> None:
        r'''Ranks must lie between 1 and the dictionary size.'''
        days, lon, lat = _make_event()

        with pytest.raises(ValueError, match="Feature rank"):
            select_ranked_feature(days[0], rank, "global", lon, lat, EUROPE)

    def test_empty_event_is_refused(self) -> None:
        r'''An event needs at least one day.'''
        _, lon, lat = _make_event()

        with pytest.raises(ValueError, match="At least one"):
            select_event_features([], "global", "daily", lon, lat, EUROPE)
