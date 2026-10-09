# -*- coding: utf-8 -*-
r'''Tests for the December 2020 Eurasian cold-wave SAE plot.'''

# System modules

# External modules
import numpy as np
import pytest

# Internal modules
import evaluation.sae.plot_sae_eurasia_cold_wave_max_feature as cold
import evaluation.sae.plot_sae_typhoon_higos_daily_max_feature as typhoon


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestColdWaveFunctional:
    r'''Default window and coldest-point search.'''

    def test_default_window_is_twelve_hourly_28_to_31_december(self) -> None:
        r'''28 Dec 00 UTC to 31 Dec 12 UTC every 12 h gives 8 panels.'''
        times = typhoon.event_times(
            cold.START_TIME, cold.END_TIME, cold.STEP_HOURS,
        )

        assert times.size == 8
        assert times[0] == np.datetime64("2020-12-28T00", "h")
        assert times[-1] == np.datetime64("2020-12-31T12", "h")
        assert np.all(np.diff(times) == np.timedelta64(12, "h"))

    def test_coldest_points_locate_each_minimum(self) -> None:
        r'''Each time's minimum value and coordinates are returned.'''
        longitude = np.array([10.0, 20.0, 30.0])
        latitude = np.array([40.0, 50.0])
        fields = np.zeros((2, 2, 3))
        fields[0, 1, 2] = -30.0
        fields[1, 0, 0] = -12.5

        points = cold.coldest_points(fields, longitude, latitude)

        assert points == [(-30.0, 30.0, 50.0), (-12.5, 10.0, 40.0)]

    def test_rows_stay_one_map_tall_with_shorter_header(self) -> None:
        r'''The shorter header keeps each row exactly one map tall.'''
        extent = (0.0, 150.0, 20.0, 80.0)
        (width, height), adjust, _ = cold.figure_layout(8, extent)

        panel_width = (
            width * (adjust["right"] - adjust["left"])
            / (8 + adjust["wspace"] * 7)
        )
        cell = (adjust["top"] - adjust["bottom"]) * height / (
            2.0 + adjust["hspace"]
        )
        assert cell == pytest.approx(panel_width * 60.0 / 150.0)
        assert (1.0 - adjust["top"]) * height == pytest.approx(
            cold.HEADER_IN
        )

    def test_float64_clipping_reaches_the_outer_levels(self) -> None:
        r'''float32 fields clipped to float64 limits can miss the levels.'''
        vmin = -38.7123456789
        field32 = np.array([vmin - 1.0], dtype=np.float32)

        clipped32 = np.clip(field32, vmin, 0.0)
        clipped64 = np.clip(field32.astype(np.float64), vmin, 0.0)

        assert clipped64[0] == vmin
        assert clipped32[0] != vmin


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestColdWaveUnittest:
    r'''Output naming.'''

    def test_output_stem_names_window_and_selection(self) -> None:
        r'''The stem carries the window, step, tracking and rank.'''
        default = cold._output_stem("daily", 1)
        ranked = cold._output_stem("first-day", 2)

        assert default == (
            "cold_wave_2020122800_2020123112_12h_daily_max_feature_t2m"
        )
        assert ranked.endswith("first_day_rank2_feature_t2m")


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestColdWaveErrors:
    r'''Mismatched coordinates are refused.'''

    def test_coldest_points_require_matching_coordinates(self) -> None:
        r'''Coordinates must match the field's latitude-longitude axes.'''
        with pytest.raises(ValueError, match="do not match"):
            cold.coldest_points(
                np.zeros((1, 2, 3)), np.zeros(2), np.zeros(3),
            )
