# -*- coding: utf-8 -*-
r'''Tests for the Typhoon Higos SAE feature and 10 m wind plot.'''

# System modules

# External modules
import numpy as np
import pytest

# Internal modules
import evaluation.sae.plot_sae_typhoon_higos_daily_max_feature as higos


HIGOS_EXTENT = (100.0, 135.0, 5.0, 35.0)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestHigosFunctional:
    r'''Event times, wind speed and layout.'''

    def test_daily_times_cover_the_event_inclusively(self) -> None:
        r'''16 to 20 August at 00 UTC gives five daily times.'''
        times = higos.event_times("2020-08-16T00", "2020-08-20T00", 24)

        expected = np.arange(
            np.datetime64("2020-08-16T00", "h"),
            np.datetime64("2020-08-21T00", "h"),
            np.timedelta64(24, "h"),
        )
        np.testing.assert_array_equal(times, expected)

    def test_six_hourly_times_include_both_ends(self) -> None:
        r'''A six-hour step yields every analysis time, ends included.'''
        times = higos.event_times("2020-08-16T00", "2020-08-20T00", 6)

        assert times.size == 17
        assert times[0] == np.datetime64("2020-08-16T00", "h")
        assert times[-1] == np.datetime64("2020-08-20T00", "h")

    def test_wind_speed_is_component_magnitude(self) -> None:
        r'''Speed is sqrt(u^2 + v^2) on the model grid.'''
        u = np.full((2, 64, 32), 3.0)
        v = np.full((2, 64, 32), -4.0)

        np.testing.assert_allclose(higos.wind_speed(u, v), 5.0)

    def test_rows_are_exactly_one_map_tall(self) -> None:
        r'''Each row's cell equals the extent-aspect map height.'''
        (width, height), adjust, _ = higos.figure_layout(5, HIGOS_EXTENT)

        panel_width = (
            width * (adjust["right"] - adjust["left"])
            / (5 + adjust["wspace"] * 4)
        )
        cell = (adjust["top"] - adjust["bottom"]) * height / (
            2.0 + adjust["hspace"]
        )
        assert cell == pytest.approx(panel_width * 30.0 / 35.0)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestHigosUnittest:
    r'''Output naming.'''

    def test_output_stem_names_the_selection(self) -> None:
        r'''Tracking and rank choices produce distinct file stems.'''
        default = higos._output_stem("daily", 1)
        tracked = higos._output_stem("first-day", 2)

        assert default.endswith("daily_max_feature_wind10m")
        assert tracked.endswith("first_day_rank2_feature_wind10m")
        assert default != tracked


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestHigosErrors:
    r'''Invalid windows and fields are refused.'''

    @pytest.mark.parametrize("step", [0, 5, -6])
    def test_step_must_be_positive_multiple_of_six(self, step: int) -> None:
        r'''Only whole six-hour multiples match the analysis times.'''
        with pytest.raises(ValueError, match="multiple of 6"):
            higos.event_times("2020-08-16T00", "2020-08-20T00", step)

    def test_reversed_window_is_refused(self) -> None:
        r'''The end may not precede the start.'''
        with pytest.raises(ValueError, match="precedes"):
            higos.event_times("2020-08-20T00", "2020-08-16T00", 24)

    def test_window_must_be_whole_steps(self) -> None:
        r'''The end must be reached by whole steps.'''
        with pytest.raises(ValueError, match="whole number"):
            higos.event_times("2020-08-16T00", "2020-08-20T06", 24)

    def test_wind_components_must_match_grid(self) -> None:
        r'''Components must share the 64 by 32 model grid.'''
        with pytest.raises(ValueError, match="Wind components"):
            higos.wind_speed(np.zeros((1, 64, 32)), np.zeros((1, 32, 64)))

    def test_layout_requires_panels(self) -> None:
        r'''At least one panel per row is needed.'''
        with pytest.raises(ValueError, match="n_panels"):
            higos.figure_layout(0, HIGOS_EXTENT)
