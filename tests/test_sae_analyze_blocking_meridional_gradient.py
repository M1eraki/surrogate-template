# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/analyze_blocking_meridional_gradient.py.

Covers the run loading and source and case selection, the TM shift and
longitudes, the gradients and responses of a synthetic swap run, the
check against ``lead_diagnostics.csv``, the width table, the printed
transitions and an end-to-end run with its files and figures.
'''

# System modules
import argparse
import json
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import analyze_blocking_meridional_gradient as gradient
from evaluation.sae import (
    plot_european_blocking_heatwave_forecast_leads as blocking,
)


LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625
INITS = pd.to_datetime(["2020-01-10", "2020-02-10"])
STEERED = "swap,gamma=0.1"
UNCHANGED = "swap,gamma=0.5"
# Blocked longitude indices per lead day: the steered forecast loses
# the 3-cell run at lead 1 (one cell left) and gains one at lead 2.
BLOCKED = {
    "original": [[], [1, 2, 3], [], [4, 5]],
    STEERED: [[], [2], [4, 5], [4, 5]],
    UNCHANGED: [[], [1, 2, 3], [], [4, 5]],
}
TM = {"ghgs_threshold": 0.0, "ghgn_threshold": -10.0,
      "sector_lon_min": 0.0, "sector_lon_max": 60.0,
      "min_blocked_cells": 2, "zonal_width": "cells"}


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_field(blocked: list[int]) -> np.ndarray:
    r'''Z500 falling poleward, with a 60 N high at ``blocked``.'''
    amplitude = np.zeros(LONGITUDE.size)
    amplitude[list(blocked)] = 400.0
    high = np.exp(-((LATITUDE[:, None] - 60.0) / 12.0) ** 2)
    return (5800.0 - 3.0 * LATITUDE[:, None]
            + amplitude[None, :] * high).astype(np.float32)


def _make_z500(nonfinite: bool = True) -> xr.Dataset:
    r'''Daily Z500 of the run; the steered lead 3 of case 2 blows up.'''
    sources = {}
    for source, leads in BLOCKED.items():
        case = np.stack([_make_field(cells) for cells in leads])
        sources[source] = np.stack([case, case.copy()])
    if nonfinite:
        sources[STEERED][1, 3] = np.nan
    sources["analysis"] = sources["original"].copy()
    dims = ("init", "lead", "latitude", "longitude")
    return xr.Dataset(
        {name: (dims, values) for name, values in sources.items()},
        coords={"init": INITS, "lead": np.arange(4),
                "latitude": LATITUDE, "longitude": LONGITUDE},
    )


def _stored_rows(z500: xr.Dataset) -> pd.DataFrame:
    r'''TM rows of every case and source, as the swap scripts store.'''
    rows = []
    for source in ("original", STEERED, UNCHANGED):
        for init in INITS:
            field = z500[source].sel(init=init)
            for lead in field["lead"].values:
                day = field.sel(lead=lead).expand_dims(
                    time=[init + pd.Timedelta(days=int(lead))],
                )
                finite = bool(np.isfinite(day.values).all())
                flag, cells = False, 0
                if finite:
                    sector = blocking.detect_european_blocking_days(
                        blocking.detect_blocked_longitudes(
                            blocking.calculate_tm_gradients(
                                blocking.interpolate_tm_latitudes(day),
                            ),
                        ),
                    )
                    flag = bool(sector["european_blocking_day"][0])
                    cells = int(sector["max_contiguous_blocked_cells"][0])
                rows.append({
                    "init_date": init, "source": source,
                    "lead_days": int(lead),
                    "valid_date": init + pd.Timedelta(days=int(lead)),
                    "finite": finite, "european_blocking_day": flag,
                    "max_contiguous_blocked_cells": cells,
                })
    return pd.DataFrame(rows)


def _create_run(
        directory: pathlib.Path,
        flip: tuple[str, int] | None = None,
        init_group: str = "blocking",
        n_features: int = 1,
) -> pathlib.Path:
    r'''A swap run directory; ``flip`` inverts one stored flag.'''
    directory.mkdir(parents=True, exist_ok=True)
    z500 = _make_z500()
    z500.to_netcdf(directory / "daily_z500.nc")
    stored = _stored_rows(z500)
    if flip is not None:
        source, lead = flip
        row = ((stored["source"] == source)
               & (stored["lead_days"] == lead)
               & (stored["init_date"] == INITS[0]))
        stored.loc[row, "european_blocking_day"] = ~stored.loc[
            row, "european_blocking_day"]
    stored.to_csv(directory / "lead_diagnostics.csv", index=False)
    (directory / "run_parameters.json").write_text(json.dumps({
        "settings": [
            {"source": STEERED, "gamma": 0.1, "zeroed": True},
            {"source": UNCHANGED, "gamma": 0.5, "zeroed": True},
        ],
        "amplified": {"colour": "blue",
                      "features": list(range(n_features))},
        "arguments": {**TM, "dpi": 200, "init_group": init_group,
                      "lead": 1, "n_top": n_features},
    }))
    return directory


def _tag(init_group: str, n_top: int) -> str:
    r'''Name of a lead-1 lifecycle run without validation.'''
    start = ("blocking-day-minus1" if init_group == "blocking"
             else "non-blocking")
    up, down = (("blue", "red") if init_group == "blocking"
                else ("red", "blue"))
    return (f"lead1_from-{start}_amplify-{up}{n_top}_zero-{down}{n_top}"
            "_region_nosplit_lifecycle")


def _tm() -> argparse.Namespace:
    r'''TM settings of the synthetic run.'''
    return argparse.Namespace(**TM)


def _dataset() -> xr.Dataset:
    r'''Gradients of both cases, both gammas.'''
    return gradient.build_dataset(
        _make_z500(), list(INITS), {STEERED: 0.1, UNCHANGED: 0.5}, _tm(),
    )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestMeridionalGradientFunctional:
    r'''End-to-end runs on a synthetic swap run.'''

    def test_main_writes_outputs_and_reports_transitions(
            self,
            tmp_path: pathlib.Path,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''main checks, saves, draws and prints gained and lost days.'''
        run_dir = _create_run(tmp_path / "run")

        table = gradient.main([
            "--run-dir", str(run_dir), "--gammas", "0.1",
            "--output-dir", str(tmp_path / "out"), "--dpi", "40",
        ])

        output = tmp_path / "out" / "run"
        assert (output / "meridional_gradients.nc").is_file()
        assert (output / "tm_width.csv").is_file()
        for init in INITS:
            for name in gradient.FIGURE_NAMES.values():
                assert (output / f"{init:%Y-%m-%d}" / name).is_file()
        first = table[table["init_date"] == INITS[0]]
        assert first["tm_change"].tolist() == ["", "lost", "gained", ""]
        assert table["tm_change"].iloc[-1] == "nonfinite"
        printed = capsys.readouterr().out
        assert "match lead_diagnostics.csv on 15 lead days" in printed
        assert ("2020-01-10 γ = 0.1: gains TM blocking at lead days [2]; "
                "loses it at lead days [1]") in printed
        saved = xr.open_dataset(output / "meridional_gradients.nc")
        assert saved["source"].values.tolist() == ["original", STEERED]
        assert bool(saved["tm_longitude"].sel(
            init=INITS[0], source="original", lead=1,
        ).values[1:4].all())
        saved.close()

    def test_main_stops_on_classification_mismatch(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A stored flag that differs stops the run before any output.'''
        run_dir = _create_run(tmp_path / "run", flip=("original", 1))

        with pytest.raises(gradient.ClassificationMismatch,
                           match="2020-01-10 original lead 1"):
            gradient.main(["--run-dir", str(run_dir),
                           "--output-dir", str(tmp_path / "out")])

        assert not (tmp_path / "out").exists()

    def test_main_finds_the_run_by_group_and_features(
            self,
            tmp_path: pathlib.Path,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''--init-group and --n-top pick the run among several.'''
        swap_dir = tmp_path / "swap"
        for group, count in (("blocking", 1), ("blocking", 3),
                             ("non_blocking", 3)):
            _create_run(swap_dir / _tag(group, count), init_group=group,
                        n_features=count)

        gradient.main([
            "--swap-dir", str(swap_dir), "--init-group", "non_blocking",
            "--n-top", "3", "--gammas", "0.5", "--inits", "2020-01-10",
            "--output-dir", str(tmp_path / "out"), "--dpi", "30",
        ])

        written = [path.name for path in (tmp_path / "out").iterdir()]
        assert written == [_tag("non_blocking", 3)]
        printed = capsys.readouterr().out
        assert "non_blocking initial times, top 3 features" in printed
        assert "gammas [0.5]" in printed

    def test_main_draws_a_fixed_delta(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--display-delta draws one triplet for one requested case.'''
        run_dir = _create_run(tmp_path / "run")

        gradient.main([
            "--run-dir", str(run_dir), "--inits", "2020-02-10",
            "--display-delta", "-5", "--output-dir", str(tmp_path / "out"),
            "--dpi", "40",
        ])

        cases = sorted(path.name for path in (tmp_path / "out" / "run")
                       .iterdir() if path.is_dir())
        assert cases == ["2020-02-10"]


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestMeridionalGradientUnittest:
    r'''Selection, TM shift and longitudes, responses and tables.'''

    def test_load_run_reads_tm_settings_and_flags(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The run's TM settings and boolean flags are read.'''
        run = gradient.load_run(_create_run(tmp_path / "run"))

        assert vars(run["tm"]) == TM
        assert run["diagnostics"]["european_blocking_day"].dtype == bool
        assert STEERED in run["z500"]

    def test_select_sources_by_variant_and_gamma(self) -> None:
        r'''Sources of one variant are kept, sorted, filtered by gamma.'''
        settings = [{"source": "swap,gamma=0.5", "gamma": 0.5},
                    {"source": "amplify,gamma=0.1", "gamma": 0.1},
                    {"source": "swap,gamma=0.1", "gamma": 0.1}]

        assert gradient.select_sources(settings) == {
            "swap,gamma=0.1": 0.1, "swap,gamma=0.5": 0.5,
        }
        assert gradient.select_sources(settings, gammas=[0.5]) == {
            "swap,gamma=0.5": 0.5,
        }
        assert gradient.select_sources(settings, "amplify") == {
            "amplify,gamma=0.1": 0.1,
        }

    @pytest.mark.parametrize(
        "extra, name",
        [
            ([], _tag("blocking", 1)),
            (["--init-group", "non_blocking", "--n-top", "10"],
             _tag("non_blocking", 10)),
            (["--n-top", "2", "--no-lifecycle", "--split-analysis"],
             "lead1_from-blocking-day-minus1_amplify-blue2_zero-red2"
             "_region"),
        ],
    )
    def test_run_directory_uses_the_swap_run_names(
            self,
            tmp_path: pathlib.Path,
            extra: list[str],
            name: str,
    ) -> None:
        r'''The run is named as the onset swap names it.'''
        (tmp_path / name).mkdir()
        (tmp_path / name / "run_parameters.json").write_text("{}")
        args = gradient.build_parser().parse_args(
            ["--swap-dir", str(tmp_path), *extra],
        )

        assert gradient.run_directory(args) == tmp_path / name

    def test_run_dir_overrides_the_selection(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--run-dir is taken as given and not checked.'''
        args = gradient.build_parser().parse_args(
            ["--run-dir", str(tmp_path), "--n-top", "5"],
        )
        run = {"recorded": {"init_group": "x"}, "run_dir": tmp_path}

        assert gradient.run_directory(args) == tmp_path
        gradient.check_selection(run, args)

    def test_select_inits_keeps_the_requested_order(self) -> None:
        r'''Requested cases are normalised and kept in their order.'''
        chosen = gradient.select_inits(INITS, ["2020-02-10 12:00",
                                               "2020-01-10"])

        assert chosen == [INITS[1], INITS[0]]

    def test_mismatch_report_names_threshold_ties(self) -> None:
        r'''A day whose gradient sits on its threshold is called a tie.'''
        data = _dataset()
        value = float(data["ghgs"].sel(init=INITS[0], source="original",
                                       lead=1).isel(delta=1,
                                                    longitude=2))
        tm = argparse.Namespace(**{**TM, "ghgs_threshold": value})
        rows = pd.DataFrame([{
            "init_date": INITS[0], "source": "original", "lead_days": 1,
            "european_blocking_day_stored": True,
            "max_contiguous_blocked_cells_stored": 3,
            "european_blocking_day_recomputed": False,
            "max_contiguous_blocked_cells_recomputed": 0,
        }])

        report = gradient._mismatch_report(rows, data, tm)

        assert "(tie)" in report
        assert "float32" in report

    def test_tm_longitudes_keep_long_sector_runs(self) -> None:
        r'''Single cells and runs cut to one cell by 60 E are left out.'''
        flags = np.zeros((1, LONGITUDE.size), dtype=bool)
        # 56.25 E is the last sector cell; 61.875 E lies beyond 60 E.
        flags[0, [0, 3, 4, 10, 11]] = True
        blocked = xr.DataArray(flags, dims=("time", "longitude"),
                               coords={"longitude": LONGITUDE})

        mask = gradient.tm_longitudes(blocked, _tm())

        assert np.flatnonzero(mask[0]).tolist() == [3, 4]

    def test_tm_shift_matches_blocked_longitudes(self) -> None:
        r'''The TM shift meets both thresholds exactly where blocked.'''
        data = _dataset()
        one = data.sel(init=INITS[0], source="original")

        blocked = one["blocked_longitude"].values
        ghgs, ghgn = one["ghgs_tm"].values, one["ghgn_tm"].values

        np.testing.assert_array_equal((ghgs > 0.0) & (ghgn < -10.0),
                                      blocked)
        assert set(np.unique(one["tm_delta"].values)) <= set(
            gradient.DELTAS,
        )

    def test_responses_use_the_original_tm_shift(self) -> None:
        r'''Responses at the TM shift take the original's Delta.'''
        data = _dataset()
        case = data.sel(init=INITS[0])
        shift = case["tm_delta"].sel(source="original")

        steered = case["ghgs"].sel(source=STEERED).where(
            case["delta"] == shift,
        ).max("delta")
        expected = steered - case["ghgs_tm"].sel(source="original")

        np.testing.assert_allclose(
            case["delta_ghgs_tm"].sel(steered=STEERED).values,
            expected.values,
        )
        np.testing.assert_allclose(
            case["delta_ghgs"].sel(steered=UNCHANGED).values, 0.0,
        )

    def test_width_table_and_check_count(self) -> None:
        r'''Widths are run lengths on blocking days; 30 days checked.'''
        data = _dataset()

        table = gradient.width_table(data)
        checked = gradient.check_classification(
            data, _stored_rows(_make_z500()), _tm(),
        )

        first = table[(table["init_date"] == INITS[0])
                      & (table["source"] == STEERED)]
        np.testing.assert_allclose(first["original_width_deg"],
                                   [0.0, 3 * 5.625, 0.0, 2 * 5.625])
        np.testing.assert_allclose(first["width_change_deg"],
                                   [0.0, -3 * 5.625, 2 * 5.625, 0.0])
        assert checked == 3 * 2 * 4 - 1

    def test_report_transitions_names_unchanged_gammas(self) -> None:
        r'''A gamma without change is reported as such.'''
        lines = gradient.report_transitions(
            gradient.width_table(_dataset()),
        )

        assert ("2020-01-10 γ = 0.5: no TM blocking day gained or lost"
                in lines)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestMeridionalGradientErrors:
    r'''Missing files, unknown cases or gammas and inconsistencies.'''

    def test_load_run_needs_the_run_files(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A directory without the run files raises.'''
        with pytest.raises(FileNotFoundError, match="run_parameters"):
            gradient.load_run(tmp_path)

    def test_missing_run_lists_the_available_ones(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An absent top-N run raises and lists the runs there are.'''
        _create_run(tmp_path / _tag("blocking", 3), n_features=3)
        args = gradient.build_parser().parse_args(
            ["--swap-dir", str(tmp_path), "--n-top", "2"],
        )

        with pytest.raises(FileNotFoundError) as error:
            gradient.run_directory(args)

        assert "amplify-blue2" in str(error.value)
        assert ("blocking, top 3, lead 1, gammas [0.1, 0.5]"
                in str(error.value))

    def test_check_selection_rejects_other_recorded_runs(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A run recording other features than its name raises.'''
        swap_dir = tmp_path / "swap"
        _create_run(swap_dir / _tag("blocking", 2), n_features=3)

        with pytest.raises(ValueError, match=r"n_top=3 \(asked 2\)"):
            gradient.main(["--swap-dir", str(swap_dir), "--n-top", "2",
                           "--output-dir", str(tmp_path / "out")])

    def test_main_rejects_gammas_of_other_runs(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A gamma the run has not raises and names the run's gammas.'''
        swap_dir = tmp_path / "swap"
        _create_run(swap_dir / _tag("blocking", 1))

        with pytest.raises(ValueError,
                           match=r"Gammas \[0\.05\] are not in .*"
                                 r"it has \[0\.1, 0\.5\]"):
            gradient.main(["--swap-dir", str(swap_dir), "--gammas", "0.05",
                           "0.1", "--output-dir", str(tmp_path / "out")])

    def test_run_directory_rejects_zero_features(self) -> None:
        r'''--n-top below 1 raises ValueError.'''
        args = gradient.build_parser().parse_args(["--n-top", "0"])

        with pytest.raises(ValueError, match="n-top"):
            gradient.run_directory(args)

    def test_load_run_needs_the_tm_settings(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A run that recorded no TM threshold raises KeyError.'''
        run_dir = _create_run(tmp_path / "run")
        path = run_dir / "run_parameters.json"
        parameters = json.loads(path.read_text())
        del parameters["arguments"]["ghgn_threshold"]
        path.write_text(json.dumps(parameters))

        with pytest.raises(KeyError, match="ghgn_threshold"):
            gradient.load_run(run_dir)

    def test_build_dataset_needs_every_source(self) -> None:
        r'''A gamma absent from daily_z500.nc raises KeyError.'''
        with pytest.raises(KeyError, match="swap,gamma=9"):
            gradient.build_dataset(_make_z500(), list(INITS),
                                   {"swap,gamma=9": 9.0}, _tm())

    def test_check_reports_stored_days_without_forecast(self) -> None:
        r'''A stored lead day beyond daily_z500.nc is a mismatch.'''
        stored = _stored_rows(_make_z500())
        extra = stored.iloc[[0]].assign(lead_days=9)

        with pytest.raises(gradient.ClassificationMismatch,
                           match="original lead 9"):
            gradient.check_classification(
                _dataset(), pd.concat([stored, extra]), _tm(),
            )

    def test_select_sources_rejects_unknown_gamma(self) -> None:
        r'''A gamma the run has not raises ValueError.'''
        settings = [{"source": "swap,gamma=0.1", "gamma": 0.1}]

        with pytest.raises(ValueError, match="Gammas"):
            gradient.select_sources(settings, gammas=[0.2])
        with pytest.raises(ValueError, match="'zero'"):
            gradient.select_sources(settings, "zero")

    def test_select_inits_rejects_unknown_dates(self) -> None:
        r'''A case the run has not raises ValueError.'''
        with pytest.raises(ValueError, match="2020-03-01"):
            gradient.select_inits(INITS, ["2020-03-01"])

    def test_tm_shift_rejects_disagreeing_flags(self) -> None:
        r'''A blocked flag the gradients do not support raises.'''
        ghgs = np.full((1, 3, 1), -1.0)
        ghgn = np.full((1, 3, 1), -20.0)

        with pytest.raises(RuntimeError, match="detect_blocked"):
            gradient.tm_shift(ghgs, ghgn, np.array([[True]]), _tm())

    def test_mismatch_far_from_thresholds_names_settings(self) -> None:
        r'''A flipped flag far from the thresholds blames the inputs.'''
        stored = _stored_rows(_make_z500())
        stored.loc[(stored["source"] == "original")
                   & (stored["lead_days"] == 1)
                   & (stored["init_date"] == INITS[1]),
                   "max_contiguous_blocked_cells"] = 9

        with pytest.raises(gradient.ClassificationMismatch,
                           match="far from the thresholds"):
            gradient.check_classification(_dataset(), stored, _tm())

    def test_main_rejects_zero_dpi(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A resolution below 1 raises ValueError.'''
        with pytest.raises(ValueError, match="dpi"):
            gradient.main(["--run-dir", str(tmp_path), "--dpi", "0"])


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestMeridionalGradientEdgeCases:
    r'''Non-finite lead days.'''

    def test_nonfinite_lead_keeps_nan_gradients(self) -> None:
        r'''A blown-up lead day has NaN gradients and no TM longitude.'''
        one = _dataset().sel(init=INITS[1], source=STEERED, lead=3)

        assert not bool(one["finite"])
        assert np.isnan(one["ghgs"].values).all()
        assert np.isnan(one["tm_delta"].values).all()
        assert not one["tm_longitude"].values.any()
        assert np.isnan(float(one["effective_width_deg"]))

    def test_check_skips_days_nonfinite_in_both(self) -> None:
        r'''A day non-finite in both tables is not compared.'''
        stored = _stored_rows(_make_z500())
        row = ((stored["source"] == STEERED) & (stored["lead_days"] == 3)
               & (stored["init_date"] == INITS[1]))
        stored.loc[row, "european_blocking_day"] = True

        checked = gradient.check_classification(_dataset(), stored, _tm())

        assert checked == 3 * 2 * 4 - 1
