# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_timescales.py.

Covers the conversion of cache times to hours that the seasonal
regression relies on, for both cache time encodings.
'''

# System modules

# External modules
import numpy as np

# Internal modules
from evaluation.sae import plot_sae_timescales as timescales


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _ns_times(stamps: list) -> np.ndarray:
    r'''Encode timestamps as cache times: Unix nanoseconds in float64.'''
    values = np.array(stamps, dtype="datetime64[ns]")
    return values.astype(np.int64).astype(np.float64)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestTimescalesUnittest:
    r'''Isolated tests of the time conversion.'''

    def test_times_in_hours_reads_nanoseconds(self) -> None:
        r'''Unix-nanosecond times come out in hours since 1970.'''
        times = _ns_times(["1970-01-01T06", "1970-01-01T12"])

        hours = timescales._times_in_hours(times)

        np.testing.assert_allclose(hours, [6.0, 12.0])

    def test_times_in_hours_reads_cf_hours(self) -> None:
        r'''CF hours since 1959 keep their six-hour spacing.'''
        times = np.array([0.0, 6.0])

        hours = timescales._times_in_hours(times)

        np.testing.assert_allclose(np.diff(hours), [6.0])

    def test_harmonic_design_has_six_columns(self) -> None:
        r'''The design holds intercept, trend and two harmonic pairs.'''
        hours = timescales._times_in_hours(
            _ns_times(["2000-01-01T00", "2000-01-01T06",
                       "2000-01-01T12"])
        )

        design = timescales._harmonic_design(hours)

        assert design.shape == (3, 6)
        np.testing.assert_allclose(design[:, 0], np.ones(3))
