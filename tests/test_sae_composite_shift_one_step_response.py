# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/composite_shift_one_step_response.py.

Covers the initial times, the signed settings, the weighted statistics,
the reference patterns, the correlation, linearity and per-init tables,
the figures and the argument checks.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import composite_shift_european_blocking as shiftmod
from evaluation.sae import composite_shift_one_step_response as step
from evaluation.sae import plot_european_blocking_z500_composites as comp


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_fields(
        latitude: np.ndarray | None = None,
        longitude: np.ndarray | None = None,
) -> tuple[xr.Dataset, np.ndarray]:
    r'''Two blocking and one non-blocking initial time.

    The blocking anomaly is a random pattern ``P`` (0 on the
    non-blocking time), the analysis and model increments are ``-P``
    and ``-2 P``, and the responses to ``+1`` and ``-1`` are ``-P / 2``
    and ``P / 2`` on every initial time.
    '''
    latitude = (
        np.array([-30.0, 40.0, 60.0, 80.0]) if latitude is None
        else latitude
    )
    longitude = (
        np.array([0.0, 20.0, 40.0, 300.0]) if longitude is None
        else longitude
    )
    rng = np.random.default_rng(seed=19921225)
    pattern = rng.normal(
        size=(latitude.size, longitude.size),
    ).astype(np.float32)
    on = np.array([1.0, 1.0, 0.0], dtype=np.float32)[:, None, None]
    every = np.ones((3, 1, 1), dtype=np.float32)
    dims = ("init", "latitude", "longitude")
    fields = xr.Dataset(
        {
            "analysis_anomaly": (dims, on * pattern),
            "analysis_increment": (dims, -on * pattern),
            "model_increment": (dims, -2.0 * on * pattern),
            "response_shift=-1": (dims, 0.5 * every * pattern),
            "response_shift=+1": (dims, -0.5 * every * pattern),
        },
        coords={
            "init": pd.date_range("2020-01-01", periods=3),
            "group": ("init", ["blocking", "blocking", "non_blocking"]),
            "latitude": latitude,
            "longitude": longitude,
        },
    )
    return fields, pattern


def _make_weights(fields: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    r'''TM-sector and BI-domain weights of the test grid.'''
    latitude = fields["latitude"].values
    longitude = fields["longitude"].values
    return (
        step.region_weights(latitude, longitude, (0.0, 60.0, 35.0, 85.0)),
        step.region_weights(latitude, longitude, (10.0, 50.0, 50.0, 80.0)),
    )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestOneStepResponseFunctional:
    r'''Tables and figures from synthetic one-step fields.'''

    def test_correlation_table_reads_tendency(self) -> None:
        r'''A response opposite to the state matches the tendency.'''
        fields, _ = _make_fields()
        weights, box = _make_weights(fields)

        table = step.correlation_table(
            fields, step.signed_settings([1.0]), weights, box,
        )
        row = table[(table["source"] == "shift=+1")
                    & (table["subset"] == "all")].iloc[0]
        state = table[table["source"] == "state"].iloc[0]

        assert len(table) == 3 + 2 * 3
        assert row["corr_state"] == pytest.approx(-1.0)
        assert row["corr_tendency_model"] == pytest.approx(1.0)
        assert row["corr_tendency_analysis"] == pytest.approx(1.0)
        assert row["n_inits"] == 3
        assert state["corr_tendency_model"] == pytest.approx(-1.0)

    def test_linearity_table_mirror_image(self) -> None:
        r'''R(-c) = -R(+c) gives correlation -1 and no residual.'''
        fields, pattern = _make_fields()
        weights, box = _make_weights(fields)

        table = step.linearity_table(fields, [1.0], weights, box)

        assert table["corr_plus_minus"].iloc[0] == pytest.approx(-1.0)
        assert table["antisymmetry_residual"].iloc[0] == pytest.approx(0.0)
        assert table["rms_plus_gpm"].iloc[0] == pytest.approx(
            step.weighted_rms(0.5 * pattern, weights),
        )

    def test_init_table_own_correlations(self) -> None:
        r'''Per init, the response damps the own anomaly; NaN if flat.'''
        fields, _ = _make_fields()
        weights, box = _make_weights(fields)

        table = step.init_table(
            fields, step.signed_settings([1.0]), weights, box,
        )
        plus = table[table["source"] == "shift=+1"].reset_index(drop=True)

        assert len(table) == 3 * 2
        assert plus["corr_own_anomaly"].iloc[0] == pytest.approx(-1.0)
        assert plus["corr_own_model_increment"].iloc[0] == (
            pytest.approx(1.0)
        )
        assert np.isnan(plus["corr_own_anomaly"].iloc[2])
        assert plus["group"].tolist() == [
            "blocking", "blocking", "non_blocking",
        ]

    def test_figures_written(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Field panels and the response curve are saved.'''
        fields, _ = _make_fields(
            np.linspace(-87.1875, 87.1875, 32), np.arange(64) * 5.625,
        )
        weights, box = _make_weights(fields)
        table = step.correlation_table(
            fields, step.signed_settings([1.0]), weights, box,
        )
        panels = [
            ("state", step.group_difference(fields["analysis_anomaly"])),
            ("response", step.subset_mean(fields["response_shift=+1"],
                                          "all")),
        ]

        maps = step.plot_field_panels(
            panels, 2, "title", tmp_path / "maps.png",
            (0.0, 60.0, 35.0, 85.0), dpi=30,
        )
        curve = step.plot_response_curve(table, "title",
                                         tmp_path / "curve.png", dpi=30)

        assert (tmp_path / "maps.png").exists()
        assert (tmp_path / "curve.png").exists()
        plt.close(maps)
        plt.close(curve)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestOneStepResponseUnittest:
    r'''Isolated tests of selection, settings and statistics.'''

    def test_select_inits_hours_and_groups(self) -> None:
        r'''Labelled days give one initial time per hour, in order.'''
        days = pd.DataFrame({
            "time": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "group": ["non_blocking", "excluded", "blocking"],
        })

        inits = step.select_inits(days, [0, 12])

        assert inits["init_time"].dt.strftime("%d %H").tolist() == [
            "01 00", "01 12", "03 00", "03 12",
        ]
        assert inits["group"].tolist() == [
            "non_blocking", "non_blocking", "blocking", "blocking",
        ]

    def test_select_inits_thins_each_group(self) -> None:
        r'''max_per_group keeps evenly spaced times of each group.'''
        days = pd.DataFrame({
            "time": pd.date_range("2020-01-01", periods=6),
            "group": ["blocking"] * 5 + ["non_blocking"],
        })

        inits = step.select_inits(days, [0], max_per_group=2)

        assert inits["init_time"].dt.strftime("%d").tolist() == [
            "01", "05", "06",
        ]

    def test_signed_settings_both_signs(self) -> None:
        r'''Every coefficient runs with both signs, in value order.'''
        settings = step.signed_settings([1.5, 3.0])

        assert [label for label, _ in settings] == [
            "shift=-3", "shift=-1.5", "shift=+1.5", "shift=+3",
        ]
        np.testing.assert_allclose(
            [value for _, value in settings], [-3.0, -1.5, 1.5, 3.0],
        )

    def test_region_weights_wraps_longitude(self) -> None:
        r'''A box across 0 E keeps both sides, weighted by cos(lat).'''
        weights = step.region_weights(
            np.array([0.0, 60.0]), np.array([350.0, 10.0, 90.0]),
            (-20.0, 20.0, 30.0, 80.0),
        )

        np.testing.assert_allclose(
            weights, np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]]),
            atol=1e-12,
        )

    def test_weighted_statistics(self) -> None:
        r'''Mean, RMS and correlation honour the weights.'''
        field = np.array([[1.0, 3.0, 100.0]])
        weights = np.array([[1.0, 1.0, 0.0]])

        assert step.weighted_mean(field, weights) == pytest.approx(2.0)
        assert step.weighted_rms(field, weights) == pytest.approx(
            np.sqrt(5.0),
        )
        assert step.weighted_correlation(
            field, np.array([[2.0, 6.0, -50.0]]), weights,
        ) == pytest.approx(1.0)

    def test_weighted_correlation_flat_is_nan(self) -> None:
        r'''A flat field has no pattern correlation.'''
        assert np.isnan(step.weighted_correlation(
            np.ones((2, 2)), np.arange(4.0).reshape(2, 2), np.ones((2, 2)),
        ))

    def test_reference_patterns_group_difference(self) -> None:
        r'''References are blocking minus non-blocking means.'''
        fields, pattern = _make_fields()

        references = step.reference_patterns(fields)

        np.testing.assert_allclose(references["state"].values, pattern)
        np.testing.assert_allclose(
            references["tendency_model"].values, -2.0 * pattern,
        )

    def test_parser_defaults(self) -> None:
        r'''00 UTC, composite coefficients, TM-sector correlations.'''
        args = step.build_parser().parse_args([])

        assert args.init_hours == [0]
        assert args.coefficients == list(shiftmod.DEFAULT_COEFFICIENTS)
        assert args.mean_mode == "with_zeros"
        assert args.correlation_region == list(comp.DEFAULT_TOKEN_REGION)
        assert args.max_inits_per_group is None
        assert shiftmod.run_tag(args) == "composite-with_zeros"


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestOneStepResponseErrors:
    r'''Invalid selections, regions and arguments.'''

    def test_select_inits_needs_both_groups(self) -> None:
        r'''A table without blocking days is rejected.'''
        days = pd.DataFrame({"time": ["2020-01-01"],
                             "group": ["non_blocking"]})

        with pytest.raises(ValueError, match="No blocking day"):
            step.select_inits(days, [0])

    def test_region_without_points_rejected(self) -> None:
        r'''A box between grid points is rejected.'''
        with pytest.raises(ValueError, match="no grid point"):
            step.region_weights(np.array([0.0]), np.array([0.0]),
                                (10.0, 20.0, 30.0, 40.0))

    def test_subset_without_inits_rejected(self) -> None:
        r'''A subset must hold initial times.'''
        fields, _ = _make_fields()

        with pytest.raises(ValueError, match="No initial time"):
            step.subset_mean(fields["analysis_anomaly"], "excluded")

    @pytest.mark.parametrize(
        "argv, message",
        [(["--coefficients", "1", "1"], "coefficients"),
         (["--init-hours", "24"], "init-hours"),
         (["--hours", "0", "0"], "hours"),
         (["--step-hours", "5"], "step-hours"),
         (["--max-inits-per-group", "0"], "max-inits-per-group"),
         (["--correlation-region", "60", "0", "35", "85"], "extent")],
    )
    def test_validate_args(self, argv: list[str], message: str) -> None:
        r'''Unusable arguments are rejected.'''
        args = step.build_parser().parse_args(argv)

        with pytest.raises(ValueError, match=message):
            step._validate_args(args)
