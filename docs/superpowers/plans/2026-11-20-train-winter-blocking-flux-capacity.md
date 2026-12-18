# Winter blocking LWA flux capacity implementation plan

Spec: `docs/superpowers/specs/2026-11-19-train-winter-blocking-flux-capacity-design.md`

## File structure

| File | Responsibility |
|---|---|
| `evaluation/sae/wave_flow/train_blocking_flux_capacity.py` (new) | Winter days of the catalog, reading runs of days from the training store, falwa per state, daily cache, box means, fit, binned means, figure, CLI |
| `tests/test_sae_wave_flow_train_flux_capacity.py` (new) | Unit, error, edge and end-to-end tests on a synthetic catalog and store with a stand-in for `compute_lwa.falwa_terms` |
| `evaluation/sae/wave_flow/README.md` (modify) | Run-order entry and reading notes |

Reused, unchanged:
- `era5_lwa_hovmoller.read_window`, `event_fields`, `daily_means`, `falwa_weighted`;
- `analyze_flux_capacity.fit_capacity` and `_save`;
- `common.box_mean`, `common.write_json`;
- `export_multilevel.variable_names`;
- `plot_sae_single_feature._open_analysis`;
- `build_blocking_lifecycle_dataset.OUTPUT_DIR`, `TRAIN_PATH`.

Test command used below (the env python; `conda run` swallows output here):

```bash
PY=/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python
$PY -m pytest tests/test_sae_wave_flow_train_flux_capacity.py -q --no-cov -p no:cacheprovider
```

---

### Task 1: Module skeleton, parser, catalog and winter days

**Files:** create `evaluation/sae/wave_flow/train_blocking_flux_capacity.py`,
create `tests/test_sae_wave_flow_train_flux_capacity.py`.

**Steps:**

1. Write the test file with its helpers and the first tests:

```python
# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/wave_flow/train_blocking_flux_capacity.py.

Covers the winter days of the event catalog, the runs of consecutive
days and their 6-hourly states, the falwa loop on a synthetic store in
the training layout with a stand-in for ``compute_lwa.falwa_terms``,
the daily cache, the box means, binned means and parabola fit, the
figure and the whole script.
'''

# System modules
import json
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae.wave_flow import train_blocking_flux_capacity as flux


LATITUDE = np.array([30.0, 45.0, 60.0, 75.0])
LONGITUDE = np.arange(8) * 45.0
LEVELS = np.array([50.0, 500.0, 1000.0])
NAMES = ["temperature", "u_component_of_wind", "v_component_of_wind"]
BASE = pd.Timestamp("2000-02-20")
CAPACITY = 30.0
ALPHA = 0.5
# E1 is cut at 1 March, E2 is a summer event, E3 crosses the year.
EVENTS = (("E20000226", "2000-02-26", "2000-03-03"),
          ("E20000610", "2000-06-10", "2000-06-15"),
          ("E20001230", "2000-12-30", "2001-01-02"))
WINTER_DATES = pd.DatetimeIndex(pd.to_datetime(
    ["2000-02-26", "2000-02-27", "2000-02-28", "2000-02-29",
     "2000-12-30", "2000-12-31", "2001-01-01", "2001-01-02"],
)).as_unit("ns")
# A of the stand-in on those days: days since BASE, modulo 40.
WINTER_LWA = np.array([6.0, 7.0, 8.0, 9.0, 34.0, 35.0, 36.0, 37.0])
SETTINGS = {"store": "store.zarr", "kmax": 21, "dz": 1000.0}


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_catalog(
        root: Path,
        events: tuple[tuple[str, str, str], ...] = EVENTS,
) -> Path:
    r'''A catalog directory holding event_catalog.csv.'''
    directory = root / "catalog"
    directory.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(list(events),
                         columns=["event_id", "start_date", "end_date"])
    table.to_csv(directory / flux.CATALOG_FILE, index=False)
    return directory


def _make_store(end: str = "2001-01-10 18:00") -> xr.Dataset:
    r'''Packed 6-hourly store; u is the whole days since BASE.'''
    times = pd.date_range(BASE, end, freq="6h")
    shape = (times.size, len(NAMES), LEVELS.size, LONGITUDE.size,
             LATITUDE.size)
    truth = np.zeros(shape, dtype=np.float32)
    days = np.floor(np.asarray((times - BASE) / pd.Timedelta(days=1),
                               dtype=float))
    truth[:, 0] = 250.0
    truth[:, 1] = days[:, None, None, None]
    truth[:, 2] = 1.0
    return xr.Dataset(
        {"truth": (("time", "var_name", "level", "longitude", "latitude"),
                   truth)},
        coords={"time": times, "var_name": NAMES, "level": LEVELS,
                "longitude": LONGITUDE, "latitude": LATITUDE},
    )


def _fake_terms(
        lon: np.ndarray,
        lat: np.ndarray,
        plev: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        t: np.ndarray,
        kmax: int,
        dz: float,
) -> dict:
    r'''Stand-in for falwa_terms: A = top u modulo 40, F on a parabola.

    Divided by cos(latitude) as falwa_terms returns them, so the falwa
    weighted fields are uniform in space.
    '''
    a = np.mod(np.asarray(u[0], dtype=float), 40.0)
    cos = np.cos(np.deg2rad(np.asarray(lat, dtype=float)))[:, None]
    return {"lwa": a / cos,
            "zonal_flux": (CAPACITY * a - ALPHA * a * a) / cos,
            "zonal_flux_convergence": -a / cos}


def _failing_terms(*args: object) -> dict:
    r'''Stand-in that fails on every state of 2000-02-27 (u = 7).'''
    if float(np.asarray(args[3])[0, 0, 0]) == 7.0:
        raise ValueError("no convergence")
    return _fake_terms(*args)


def _patch_inputs(
        monkeypatch: pytest.MonkeyPatch,
        store: xr.Dataset,
        terms: object = _fake_terms,
) -> dict:
    r'''Serve the store and the stand-in terms; count their use.'''
    counts = {"terms": 0}

    def _open(path: Path) -> tuple[xr.Dataset, str]:
        return store, "truth"

    def _terms(*args: object) -> dict:
        counts["terms"] += 1
        return terms(*args)

    monkeypatch.setattr(flux.single, "_open_analysis", _open)
    monkeypatch.setattr(flux.era5.compute_lwa, "falwa_terms", _terms)
    return counts


def _run_args(tmp_path: Path, *extra: str) -> list[str]:
    r'''Command line of main on the synthetic catalog and store.'''
    return ["--catalog-dir", str(tmp_path / "catalog"),
            "--store", str(tmp_path / "store.zarr"),
            "--output-dir", str(tmp_path / "out"), "--dpi", "40",
            *extra]


def _make_cache(dates: pd.DatetimeIndex) -> xr.Dataset:
    r'''Daily fields of ones on the test grid.'''
    dates = pd.DatetimeIndex(dates).as_unit("ns")
    shape = (dates.size, LATITUDE.size, LONGITUDE.size)
    return xr.Dataset(
        {name: (("date", "latitude", "longitude"), np.ones(shape))
         for name in flux.FIELDS},
        coords={"date": dates, "latitude": LATITUDE,
                "longitude": LONGITUDE,
                "event_id": ("date", ["E"] * dates.size),
                "n_states": ("date", [4] * dates.size)},
    )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestTrainFluxCapacityFunctional:
    r'''End-to-end tests of main on the synthetic catalog and store.'''


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestTrainFluxCapacityUnittest:
    r'''Isolated tests of the days, reading, cache, fit and figure.'''

    def test_parser_defaults(self) -> None:
        r'''Default catalog, training store, box, falwa and bins.'''
        args = flux.build_parser().parse_args([])

        assert args.catalog_dir == flux.DEFAULT_CATALOG_DIR
        assert args.store == flux.DEFAULT_STORE
        assert tuple(args.box) == (0.0, 60.0, 50.0, 75.0)
        assert (args.kmax, args.dz, args.n_bins) == (21, 1000.0, 12)

    def test_winter_days_keep_djf_days_with_their_event(
            self,
            tmp_path: Path,
    ) -> None:
        r'''DJF days only, cut at 1 March, each with its event.'''
        catalog = flux.load_catalog(
            _make_catalog(tmp_path) / flux.CATALOG_FILE)

        days = flux.winter_days(catalog)

        assert (days["date"].dt.strftime("%Y-%m-%d").tolist()
                == WINTER_DATES.strftime("%Y-%m-%d").tolist())
        assert days["event_id"].tolist() == (["E20000226"] * 4
                                             + ["E20001230"] * 4)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestTrainFluxCapacityErrors:
    r'''Missing inputs and settings that cannot work are named.'''

    def test_load_catalog_names_the_builder(self, tmp_path: Path) -> None:
        r'''A missing catalog points to build_blocking_lifecycle_dataset.'''
        with pytest.raises(FileNotFoundError,
                           match="build_blocking_lifecycle_dataset"):
            flux.load_catalog(tmp_path / flux.CATALOG_FILE)

    def test_winter_days_need_a_winter_day(self, tmp_path: Path) -> None:
        r'''A catalog of summer events raises ValueError.'''
        catalog = flux.load_catalog(
            _make_catalog(tmp_path, EVENTS[1:2]) / flux.CATALOG_FILE)

        with pytest.raises(ValueError, match="winter"):
            flux.winter_days(catalog)

    def test_validate_args_rejects_reversed_box(self) -> None:
        r'''A box decreasing in longitude raises ValueError.'''
        args = flux.build_parser().parse_args(
            ["--box", "60", "0", "50", "75"])

        with pytest.raises(ValueError, match="--box"):
            flux._validate_args(args)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestTrainFluxCapacityEdgeCases:
    r'''Empty inputs, failed states and fits without enough days.'''
```

2. Verify it fails (module missing): `$PY -m pytest tests/test_sae_wave_flow_train_flux_capacity.py -q --no-cov -p no:cacheprovider`

3. Create the module:

```python
#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''LWA flux against LWA on the winter blocking days of the training set.

Question
    Nakamura and Huang (2018, Science, Fig. 4) found that the zonal LWA
    flux saturates with the column LWA, F ~ (C - alpha A) A, with a
    largest flux F_max = C^2 / (4 alpha) at A_c = C / (2 alpha):
    blocking forms where the incoming flux exceeds F_max ("traffic
    jam").  Where do the observed winter European blocking days of the
    training period sit on this relation?

Days
    Every day from ``start_date`` to ``end_date`` of every event of
    ``event_catalog.csv`` in ``--catalog-dir`` (TM European blocking
    events of at least 5 days, 1979-2018, written by
    ``build_blocking_lifecycle_dataset``), kept when its own month is
    December, January or February (``WINTER_MONTHS``).  No control day
    and no other season.

Fields
    ERA5 T, U and V on every level of the training store ``--store`` at
    00, 06, 12 and 18 UTC of every day, read one run of consecutive
    days at a time and only those three channels (``read_days``), go
    through ``compute_lwa.falwa_terms`` (falwa 2.3.2, ``QGFieldNH18``,
    via ``era5_lwa_hovmoller.event_fields``).  The states of a day are
    averaged and multiplied back by cos(latitude): falwa's own
    ``lwa_baro`` = <A>cos(phi) (m s-1) and F1 + F2 + F3 = <F_lambda>
    (m2 s-2), the axes of NH18.  One point per day: the cos(latitude)
    weighted mean over ``--box`` (default 0-60 E, 50-75 N).

Fit
    ``analyze_flux_capacity.fit_capacity``: least squares of
    F = C A - alpha A^2 through the origin on all days, giving C
    (m s-1), alpha, F_max, A_c and R^2; ``frac_above_A_c`` is the share
    of days with A > A_c.  Binned means: ``--n-bins`` equal-width bins
    of A between its 1st and 99th percentiles, mean F with 1.96
    standard errors where a bin holds at least ``MIN_BIN_DAYS`` days.
    Only blocking states are sampled, so most points lie at large A:
    the left branch of the parabola rests mainly on the fit passing
    through the origin.

Outputs, in ``--output-dir`` (default
evaluation/sae_wave_flow/train_flux_capacity)
    * ``daily_fields.nc``: cache of the daily gridded ``lwa`` and
      ``zonal_flux`` (falwa weighted), dims ``(date, latitude,
      longitude)``, with ``event_id`` and ``n_states`` (finite states)
      on ``date``; days already in it are not recomputed unless
      ``--overwrite``, and a cache of another store, ``kmax`` or ``dz``
      is refused;
    * ``daily_box_means.csv``: ``date``, ``event_id``, ``n_states``,
      ``lwa``, ``zonal_flux``;
    * ``fit_parameters.csv``: C, alpha, F_max, A_c, r2, n_days,
      n_events, frac_above_A_c and the box;
    * ``lwa_flux_scatter.png``: the days, the parabola, the binned
      means, A_c and F_max;
    * ``run_parameters.json``.

Examples
--------
Winter blocking days of the default catalog::

    python -m evaluation.sae.wave_flow.train_blocking_flux_capacity

States falwa cannot solve stored as NaN instead of stopping::

    python -m evaluation.sae.wave_flow.train_blocking_flux_capacity \
        --skip-failed
'''

# System modules
from __future__ import annotations

import argparse
import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).absolute().parent
EVALUATION_DIR = SCRIPT_DIR.parent.parent
MPLCONFIGDIR = EVALUATION_DIR / ".mplconfig"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

# External modules
import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Internal modules
from . import analyze_flux_capacity as capacity
from . import common
from . import compute_lwa
from . import era5_lwa_hovmoller as era5
from . import export_multilevel
from .. import build_blocking_lifecycle_dataset as lifecycle
from .. import plot_sae_single_feature as single


__all__ = [
    "FIELDS", "WINTER_MONTHS", "binned_means", "box_means",
    "build_parser", "compute_days", "consecutive_runs", "fit_summary",
    "load_cache", "load_catalog", "main", "merge_cache", "read_days",
    "state_times", "winter_days", "write_cache",
]

WINTER_MONTHS = (12, 1, 2)
# Daily fields kept: falwa lwa_baro and F1 + F2 + F3 (falwa weighted).
FIELDS = ("lwa", "zonal_flux")
CATALOG_FILE = "event_catalog.csv"
CACHE_FILE = "daily_fields.nc"
BOX_FILE = "daily_box_means.csv"
FIT_FILE = "fit_parameters.csv"
FIGURE_FILE = "lwa_flux_scatter.png"
RECORD_FILE = "run_parameters.json"
DEFAULT_CATALOG_DIR = (lifecycle.OUTPUT_DIR
                       / "train_19790101_20181231_event5d")
DEFAULT_STORE = lifecycle.TRAIN_PATH
DEFAULT_OUTPUT_DIR = common.OUTPUT_DIR / "train_flux_capacity"
TEMPERATURE_VARIABLE = "temperature"
DEFAULT_N_BINS = 12
MIN_BIN_DAYS = 10
BIN_PERCENTILES = (1.0, 99.0)
CI_FACTOR = 1.96
BIN_COLUMNS = ("lwa_low", "lwa_high", "lwa_mean", "flux_mean", "flux_ci",
               "n")
# F is fitted in m2 s-2 and drawn in 10^2 m2 s-2.
FLUX_DISPLAY_SCALE = 1.0e-2
CURVE_POINTS = 200
FIGURE_SIZE = (7.5, 6.2)
FIGURE_STYLE = {"font.size": 13.0, "axes.labelsize": 14.0,
                "axes.titlesize": 12.0, "figure.titlesize": 15.0,
                "figure.titleweight": "bold"}
POINT_STYLE = {"s": 14.0, "color": "#d62728", "alpha": 0.35,
               "linewidths": 0.0}
POINT_LABEL = "Blocking day"
PARABOLA_LABEL = r"$F = CA - \alpha A^2$"
BIN_LABEL = "Binned mean (95 %)"


def build_parser() -> argparse.ArgumentParser:
    r'''Command-line controls.

    Returns
    -------
    argparse.ArgumentParser
        Catalog, store, box, falwa, bins and output options.

    Examples
    --------
    >>> build_parser().parse_args([]).n_bins
    12
    '''
    parser = argparse.ArgumentParser(
        description=(
            "Zonal LWA flux against column LWA (falwa, NH18 Fig. 4) on the "
            "winter European blocking days of the training set, with the "
            "fitted flux-capacity parabola."
        )
    )
    parser.add_argument(
        "--catalog-dir", type=Path, default=DEFAULT_CATALOG_DIR,
        help="Output directory of build_blocking_lifecycle_dataset "
             "holding event_catalog.csv.",
    )
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE,
                        help="Training zarr (packed truth, 6-hourly).")
    parser.add_argument(
        "--box", type=float, nargs=4, default=list(common.ANALYSIS_BOX),
        metavar=("WEST", "EAST", "SOUTH", "NORTH"),
        help="Box of the daily mean, degrees (default 0 60 50 75).",
    )
    parser.add_argument("--kmax", type=int,
                        default=compute_lwa.DEFAULT_KMAX,
                        help="Pseudo-height levels of falwa.")
    parser.add_argument("--dz", type=float, default=compute_lwa.DEFAULT_DZ,
                        help="Pseudo-height spacing of falwa, m.")
    parser.add_argument("--n-bins", type=int, default=DEFAULT_N_BINS,
                        help="Equal-width bins of A for the binned means.")
    parser.add_argument("--skip-failed", action="store_true",
                        help="Store NaN for a state falwa cannot solve.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute every day instead of the cache.")
    parser.add_argument("--output-dir", type=Path,
                        default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=common.DEFAULT_DPI)
    return parser


def load_catalog(path: Path) -> pd.DataFrame:
    r'''Events of ``event_catalog.csv``.

    Parameters
    ----------
    path : Path
        The catalog file.

    Returns
    -------
    pd.DataFrame
        One row per event.

    Raises
    ------
    FileNotFoundError
        If the file is missing.

    Examples
    --------
    >>> load_catalog(Path("event_catalog.csv"))  # doctest: +SKIP
    '''
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}: run evaluation.sae."
            "build_blocking_lifecycle_dataset first."
        )
    return pd.read_csv(path)


def winter_days(catalog: pd.DataFrame) -> pd.DataFrame:
    r'''Every winter day of every event, with its event.

    Parameters
    ----------
    catalog : pd.DataFrame
        ``event_id``, ``start_date`` and ``end_date`` of every event.

    Returns
    -------
    pd.DataFrame
        ``date`` (datetime64[ns], increasing, unique) and ``event_id``
        of the days whose month is in ``WINTER_MONTHS``.

    Raises
    ------
    ValueError
        If no day is in winter.

    Examples
    --------
    >>> catalog = pd.DataFrame({"event_id": ["E1"],
    ...                         "start_date": ["2000-02-28"],
    ...                         "end_date": ["2000-03-02"]})
    >>> winter_days(catalog)["date"].dt.strftime("%m-%d").tolist()
    ['02-28', '02-29']
    '''
    rows = [(day, str(event_id))
            for event_id, start, end in zip(
                catalog["event_id"], pd.to_datetime(catalog["start_date"]),
                pd.to_datetime(catalog["end_date"]))
            for day in pd.date_range(start, end, freq="D")]
    days = pd.DataFrame({
        "date": pd.DatetimeIndex([row[0] for row in rows]).as_unit("ns"),
        "event_id": [row[1] for row in rows],
    })
    days = days[days["date"].dt.month.isin(WINTER_MONTHS)]
    if days.empty:
        raise ValueError("The catalog holds no winter (DJF) blocking day.")
    return (days.drop_duplicates("date").sort_values("date")
            .reset_index(drop=True))


def _validate_args(args: argparse.Namespace) -> None:
    r'''An increasing box and at least one bin.'''
    west, east, south, north = (float(value) for value in args.box)
    if not (west < east and south < north):
        raise ValueError("--box must increase in longitude and latitude.")
    if args.n_bins < 1:
        raise ValueError("--n-bins must be >= 1.")
```

4. Verify the five tests pass.

5. Commit:
```bash
git add evaluation/sae/wave_flow/train_blocking_flux_capacity.py \
        tests/test_sae_wave_flow_train_flux_capacity.py
git commit -m "feat: winter blocking days of the training catalog"
```

---

### Task 2: Runs of consecutive days and their states

**Files:** both files of Task 1.

**Steps:**

1. Add to `TestTrainFluxCapacityUnittest`:

```python
    def test_consecutive_runs_split_at_gaps(self) -> None:
        r'''Days split where a day is missing, in date order.'''
        dates = pd.to_datetime(["2000-01-05", "2000-01-01", "2000-01-02",
                                "2000-01-03", "2000-01-06", "2000-01-09"])

        runs = flux.consecutive_runs(dates)

        assert [len(run) for run in runs] == [3, 2, 1]
        assert runs[1][0] == pd.Timestamp("2000-01-05")

    def test_state_times_four_per_day(self) -> None:
        r'''00, 06, 12 and 18 UTC of every day.'''
        times = flux.state_times(pd.to_datetime(["2000-01-01",
                                                 "2000-01-02"]))

        assert len(times) == 8
        assert times[5] == pd.Timestamp("2000-01-02 06:00")
```

and to `TestTrainFluxCapacityEdgeCases`:

```python
    def test_consecutive_runs_of_no_day(self) -> None:
        r'''No day gives no run.'''
        assert flux.consecutive_runs(pd.DatetimeIndex([])) == []
```

2. Verify the three new tests fail.

3. Append to the module (after `winter_days`):

```python
def consecutive_runs(dates: pd.DatetimeIndex) -> list[pd.DatetimeIndex]:
    r'''Days split into runs of consecutive days, in date order.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Days, any order; times of day are dropped.

    Returns
    -------
    list[pd.DatetimeIndex]
        One index per run, datetime64[ns].

    Examples
    --------
    >>> runs = consecutive_runs(pd.to_datetime(
    ...     ["2000-01-01", "2000-01-02", "2000-01-05"]))
    >>> [len(run) for run in runs]
    [2, 1]
    '''
    days = pd.DatetimeIndex(dates).normalize().unique().sort_values()
    days = days.as_unit("ns")
    if days.empty:
        return []
    gaps = np.flatnonzero(np.diff(days.values)
                          != np.timedelta64(1, "D")) + 1
    starts, stops = [0, *gaps.tolist()], [*gaps.tolist(), days.size]
    return [days[start:stop] for start, stop in zip(starts, stops)]


def state_times(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    r'''The 6-hourly states of the given days.

    Examples
    --------
    >>> state_times(pd.to_datetime(["2000-01-01"])).strftime("%H").tolist()
    ['00', '06', '12', '18']
    '''
    hours = range(0, 24, common.STEP_HOURS)
    return pd.DatetimeIndex(
        [day + pd.Timedelta(hours=hour)
         for day in pd.DatetimeIndex(days).normalize() for hour in hours],
    ).as_unit("ns")
```

4. Verify the tests pass.

5. Commit:
```bash
git add evaluation/sae/wave_flow/train_blocking_flux_capacity.py \
        tests/test_sae_wave_flow_train_flux_capacity.py
git commit -m "feat: runs of consecutive blocking days and their states"
```

---

### Task 3: Reading a run and the daily falwa fields

**Files:** both files of Task 1.

**Steps:**

1. Add to `TestTrainFluxCapacityUnittest`:

```python
    def test_compute_days_gives_daily_falwa_weighted_fields(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Daily lwa and F times cos(lat) are the stand-in's, 4 states.'''
        store = _make_store()
        counts = _patch_inputs(monkeypatch, store)

        data, failed = flux.compute_days(store, "truth",
                                         WINTER_DATES[:2])

        assert failed == [] and counts["terms"] == 8
        assert data["lwa"].dims == ("date", "latitude", "longitude")
        np.testing.assert_allclose(data["lwa"].values[:, 2, 0],
                                   [6.0, 7.0])
        np.testing.assert_allclose(data["zonal_flux"].values[1],
                                   CAPACITY * 7.0 - ALPHA * 49.0)
        assert data["n_states"].values.tolist() == [4, 4]
```

to `TestTrainFluxCapacityErrors`:

```python
    def test_read_days_reports_missing_times(self) -> None:
        r'''Days beyond the store raise the ValueError of read_window.'''
        store = _make_store(end="2000-12-31 18:00")

        with pytest.raises(ValueError, match="lacks"):
            flux.read_days(store, "truth", WINTER_DATES[4:])

    def test_compute_days_raises_on_failed_state(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A failing state stops the run and names --skip-failed.'''
        store = _make_store()
        _patch_inputs(monkeypatch, store, _failing_terms)

        with pytest.raises(RuntimeError, match="skip-failed"):
            flux.compute_days(store, "truth", WINTER_DATES[:2])
```

and to `TestTrainFluxCapacityEdgeCases`:

```python
    def test_compute_days_skip_failed_leaves_the_day_nan(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''With skip_failed the day is NaN with no finite state.'''
        store = _make_store()
        _patch_inputs(monkeypatch, store, _failing_terms)

        data, failed = flux.compute_days(store, "truth",
                                         WINTER_DATES[:2],
                                         skip_failed=True)

        assert len(failed) == 4
        assert np.isnan(data["lwa"].values[1]).all()
        assert data["n_states"].values.tolist() == [4, 0]

    def test_compute_days_needs_a_day(self) -> None:
        r'''No day to compute raises ValueError.'''
        with pytest.raises(ValueError, match="No day"):
            flux.compute_days(_make_store(), "truth",
                              pd.DatetimeIndex([]))
```

2. Verify the five new tests fail.

3. Append to the module (after `state_times`):

```python
def read_days(
        dataset: xr.Dataset,
        state_key: str,
        days: pd.DatetimeIndex,
        temperature_variable: str = TEMPERATURE_VARIABLE,
) -> xr.Dataset:
    r'''ERA5 T, U and V of every state of some days, from one slice.

    Only the three channels and the times of the days held by the store
    are loaded, at once; ``era5_lwa_hovmoller.read_window`` then builds
    the fields from memory, so a 100-step chunk of all channels is not
    read again for every state.

    Parameters
    ----------
    dataset : xr.Dataset
        Store (``plot_sae_single_feature._open_analysis``).
    state_key : str
        Packed state variable.
    days : pd.DatetimeIndex
        Days to read (``state_times`` of them).
    temperature_variable : str
        Temperature channel.

    Returns
    -------
    xr.Dataset
        ``temperature``, ``u`` and ``v``, dims ``(time, pressure,
        latitude, longitude)``.

    Raises
    ------
    ValueError
        If a time or a channel is not in the store (``read_window``).

    Examples
    --------
    >>> fields = read_days(dataset, "truth", days)  # doctest: +SKIP
    '''
    times = state_times(days)
    stored = pd.DatetimeIndex(dataset["time"].values)
    held = [str(name) for name in dataset["var_name"].values]
    channels = [
        name for name in
        export_multilevel.variable_names(temperature_variable).values()
        if name in held
    ]
    subset = dataset[[state_key]].sel(
        var_name=channels, time=times[times.isin(stored)],
    ).load()
    return era5.read_window(subset, state_key, times, temperature_variable)


def compute_days(
        dataset: xr.Dataset,
        state_key: str,
        days: pd.DatetimeIndex,
        kmax: int = compute_lwa.DEFAULT_KMAX,
        dz: float = compute_lwa.DEFAULT_DZ,
        skip_failed: bool = False,
) -> tuple[xr.Dataset, list[dict]]:
    r'''Daily falwa-weighted <A>cos(phi) and <F_lambda> of some days.

    Parameters
    ----------
    dataset : xr.Dataset
        Store.
    state_key : str
        Packed state variable.
    days : pd.DatetimeIndex
        Days to compute, read one run of consecutive days at a time.
    kmax : int
        Pseudo-height levels of falwa.
    dz : float
        Pseudo-height spacing, m.
    skip_failed : bool
        Store NaN for a state falwa cannot solve instead of raising.

    Returns
    -------
    tuple[xr.Dataset, list[dict]]
        ``FIELDS`` with dims ``(date, latitude, longitude)`` and
        ``n_states`` (finite states) on ``date``; the failed states.

    Raises
    ------
    ValueError
        If no day is given, or a time is not in the store.
    RuntimeError
        If falwa fails on a state and ``skip_failed`` is False.

    Examples
    --------
    >>> data, failed = compute_days(dataset, "truth",
    ...                             days)  # doctest: +SKIP
    '''
    runs = consecutive_runs(days)
    if not runs:
        raise ValueError("No day to compute.")
    pieces, failed = [], []
    for index, run in enumerate(runs, start=1):
        fields = read_days(dataset, state_key, run)
        data, lost = era5.event_fields(fields, kmax, dz, skip_failed)
        failed += lost
        pieces.append(_daily_fields(data[list(FIELDS)], run))
        print(f"  {index}/{len(runs)}: {run[0]:%Y-%m-%d} - "
              f"{run[-1]:%Y-%m-%d}", flush=True)
    return xr.concat(pieces, dim="date"), failed


def _daily_fields(data: xr.Dataset, run: pd.DatetimeIndex) -> xr.Dataset:
    r'''Daily means of one run, times cos(latitude), on ``date``.'''
    start = run[0]
    daily = era5.falwa_weighted(era5.daily_means(data, start))
    offsets = np.asarray(daily["day"].values, dtype=int)
    times = pd.DatetimeIndex(data["time"].values)
    state_day = np.floor(np.asarray((times - start) / pd.Timedelta(days=1),
                                    dtype=float)).astype(int)
    finite = np.isfinite(data["lwa"]).any(("latitude", "longitude")).values
    counts = np.bincount(state_day[finite], minlength=offsets.max() + 1)
    dates = pd.DatetimeIndex(
        start + pd.to_timedelta(offsets, unit="D")).as_unit("ns")
    daily = (daily.assign_coords(date=("day", dates))
             .swap_dims({"day": "date"}).drop_vars("day"))
    return daily.assign_coords(n_states=("date", counts[offsets]))
```

4. Verify the tests pass.

5. Commit:
```bash
git add evaluation/sae/wave_flow/train_blocking_flux_capacity.py \
        tests/test_sae_wave_flow_train_flux_capacity.py
git commit -m "feat: daily falwa fields of runs of blocking days"
```

---

### Task 4: Daily cache

**Files:** both files of Task 1.

**Steps:**

1. Add to `TestTrainFluxCapacityUnittest`:

```python
    def test_cache_round_trip_and_merge(self, tmp_path: Path) -> None:
        r'''Written, read back and merged in date order, atomically.'''
        path = tmp_path / flux.CACHE_FILE
        flux.write_cache(_make_cache(WINTER_DATES[4:]), path, SETTINGS)

        loaded = flux.load_cache(path, SETTINGS)
        merged = flux.merge_cache(loaded, _make_cache(WINTER_DATES[:4]))

        dates = pd.DatetimeIndex(merged["date"].values)
        assert (dates.strftime("%Y-%m-%d").tolist()
                == WINTER_DATES.strftime("%Y-%m-%d").tolist())
        assert merged["event_id"].values.tolist() == ["E"] * 8
        assert merged["n_states"].values.tolist() == [4] * 8
        assert loaded.attrs["kmax"] == 21
        assert list(tmp_path.iterdir()) == [path]
```

to `TestTrainFluxCapacityErrors`:

```python
    def test_load_cache_refuses_other_settings(self, tmp_path: Path) -> None:
        r'''A cache of another kmax asks for --overwrite.'''
        path = tmp_path / flux.CACHE_FILE
        flux.write_cache(_make_cache(WINTER_DATES[:2]), path, SETTINGS)

        with pytest.raises(ValueError, match="--overwrite"):
            flux.load_cache(path, {**SETTINGS, "kmax": 10})
```

and to `TestTrainFluxCapacityEdgeCases`:

```python
    def test_load_cache_absent_is_none(self, tmp_path: Path) -> None:
        r'''No cache file gives None.'''
        assert flux.load_cache(tmp_path / flux.CACHE_FILE, SETTINGS) is None
```

2. Verify the three new tests fail.

3. Append to the module (after `compute_days`):

```python
def write_cache(cache: xr.Dataset, path: Path, settings: dict) -> None:
    r'''Write the daily fields with the settings they were computed with.

    Written to a partial file first and moved over ``path``, so an
    interrupted write leaves the previous cache whole.

    Parameters
    ----------
    cache : xr.Dataset
        Daily fields with ``event_id`` and ``n_states`` on ``date``.
    path : Path
        Cache file.
    settings : dict
        ``store``, ``kmax`` and ``dz``.

    Examples
    --------
    >>> write_cache(cache, Path("daily_fields.nc"),
    ...             settings)  # doctest: +SKIP
    '''
    # Fixed-width text: netCDF stores no StringDType coordinate.
    data = cache.assign_coords(event_id=(
        "date", np.asarray(cache["event_id"].values, dtype=str)))
    data.attrs = {
        "store": str(settings["store"]), "kmax": int(settings["kmax"]),
        "dz": float(settings["dz"]),
        "fields": "daily means of falwa lwa_baro = <A>cos(phi) and "
                  "F1 + F2 + F3 = <F_lambda>",
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.partial.nc")
    data.to_netcdf(partial)
    partial.replace(path)


def load_cache(path: Path, settings: dict) -> xr.Dataset | None:
    r'''The cached daily fields, None if there is no cache.

    Parameters
    ----------
    path : Path
        Cache file.
    settings : dict
        ``store``, ``kmax`` and ``dz`` of this run.

    Returns
    -------
    xr.Dataset or None
        The cache, loaded into memory.

    Raises
    ------
    ValueError
        If the cache records other settings.

    Examples
    --------
    >>> load_cache(Path("absent.nc"), {}) is None
    True
    '''
    path = Path(path)
    if not path.is_file():
        return None
    with xr.open_dataset(path) as stored:
        cache = stored.load()
    recorded = {"store": str(cache.attrs.get("store", "")),
                "kmax": int(cache.attrs.get("kmax", -1)),
                "dz": float(cache.attrs.get("dz", np.nan))}
    differ = {key: recorded[key] for key in settings
              if recorded[key] != settings[key]}
    if differ:
        raise ValueError(f"{path} was computed with {differ}: pass "
                         "--overwrite to recompute it.")
    return cache


def merge_cache(cache: xr.Dataset, new: xr.Dataset) -> xr.Dataset:
    r'''Cached and new daily fields, in date order.

    Examples
    --------
    >>> merged = merge_cache(cache, new)  # doctest: +SKIP
    '''
    return xr.concat([cache, new], dim="date").sortby("date")
```

4. Verify the tests pass.

5. Commit:
```bash
git add evaluation/sae/wave_flow/train_blocking_flux_capacity.py \
        tests/test_sae_wave_flow_train_flux_capacity.py
git commit -m "feat: daily falwa cache of the winter blocking days"
```

---

### Task 5: Box means, binned means and the fit

**Files:** both files of Task 1.

**Steps:**

1. Add to `TestTrainFluxCapacityUnittest`:

```python
    def test_box_means_weight_by_cosine(self) -> None:
        r'''cos(latitude) weighted mean over the cells of the box.'''
        fields = _make_cache(WINTER_DATES[:2])
        fields["lwa"] = fields["lwa"] * xr.DataArray(LATITUDE,
                                                     dims="latitude")

        means = flux.box_means(fields, (0.0, 60.0, 50.0, 75.0))

        weights = np.cos(np.deg2rad([60.0, 75.0]))
        np.testing.assert_allclose(
            means["lwa"], np.sum(weights * [60.0, 75.0]) / weights.sum())
        np.testing.assert_allclose(means["zonal_flux"], 1.0)

    def test_fit_summary_recovers_parabola_and_share_above(self) -> None:
        r'''C, alpha, A_c, F_max and the share of days above A_c.'''
        table = pd.DataFrame({
            "lwa": WINTER_LWA,
            "zonal_flux": CAPACITY * WINTER_LWA - ALPHA * WINTER_LWA ** 2,
            "event_id": ["E1"] * 4 + ["E3"] * 4,
        })

        fit = flux.fit_summary(table)

        assert fit["C"] == pytest.approx(CAPACITY)
        assert fit["alpha"] == pytest.approx(ALPHA)
        assert fit["A_c"] == pytest.approx(30.0)
        assert fit["F_max"] == pytest.approx(450.0)
        assert fit["frac_above_A_c"] == pytest.approx(0.5)
        assert (fit["n_days"], fit["n_events"]) == (8, 2)

    def test_binned_means_follow_a_linear_flux(self) -> None:
        r'''Equal-width bins between the 1st and 99th percentiles.'''
        a = np.linspace(0.0, 100.0, 1001)

        bins = flux.binned_means(a, 2.0 * a, 4)

        assert len(bins) == 4 and (bins["n"] >= flux.MIN_BIN_DAYS).all()
        np.testing.assert_allclose(bins["flux_mean"],
                                   2.0 * bins["lwa_mean"])
        assert bins["lwa_low"][0] == pytest.approx(1.0)
        inside = (a >= bins["lwa_low"][0]) & (a < bins["lwa_high"][0])
        assert bins["flux_ci"][0] == pytest.approx(
            1.96 * np.std(2.0 * a[inside], ddof=1) / np.sqrt(inside.sum()))
```

and to `TestTrainFluxCapacityEdgeCases`:

```python
    def test_binned_means_empty_with_few_days(self) -> None:
        r'''Fewer days than MIN_BIN_DAYS give no bin.'''
        bins = flux.binned_means(np.arange(5.0), np.arange(5.0), 4)

        assert bins.empty
        assert list(bins.columns) == list(flux.BIN_COLUMNS)

    def test_fit_summary_nan_with_too_few_days(self) -> None:
        r'''Fewer than three finite days: NaN fit and share.'''
        table = pd.DataFrame({"lwa": [1.0, np.nan],
                              "zonal_flux": [1.0, 2.0],
                              "event_id": ["E1", "E1"]})

        fit = flux.fit_summary(table)

        assert np.isnan(fit["C"]) and np.isnan(fit["frac_above_A_c"])
        assert fit["n_days"] == 1
```

2. Verify the five new tests fail.

3. Append to the module (after `merge_cache`):

```python
def box_means(
        fields: xr.Dataset,
        box: tuple[float, float, float, float],
) -> dict[str, np.ndarray]:
    r'''Box mean of every field of ``FIELDS``, one value per date.

    Examples
    --------
    >>> means = box_means(fields, (0, 60, 50, 75))  # doctest: +SKIP
    '''
    return {name: np.asarray(common.box_mean(fields[name], box).values,
                             dtype=float)
            for name in FIELDS}


def binned_means(
        lwa: np.ndarray,
        flux: np.ndarray,
        n_bins: int = DEFAULT_N_BINS,
) -> pd.DataFrame:
    r'''Mean F in equal-width bins of A, with 95 % intervals.

    Parameters
    ----------
    lwa, flux : np.ndarray
        A and F of every day; non-finite pairs are left out.
    n_bins : int
        Bins between the ``BIN_PERCENTILES`` of A.

    Returns
    -------
    pd.DataFrame
        ``BIN_COLUMNS``: bin edges, mean A and F, ``CI_FACTOR``
        standard errors of F and the number of days, for the bins with
        at least ``MIN_BIN_DAYS`` days.

    Examples
    --------
    >>> a = np.linspace(0.0, 100.0, 1001)
    >>> bins = binned_means(a, 2.0 * a, 4)
    >>> len(bins), bool(np.allclose(bins["flux_mean"],
    ...                             2.0 * bins["lwa_mean"]))
    (4, True)
    '''
    a = np.asarray(lwa, dtype=float).ravel()
    f = np.asarray(flux, dtype=float).ravel()
    ok = np.isfinite(a) & np.isfinite(f)
    a, f = a[ok], f[ok]
    if a.size < MIN_BIN_DAYS:
        return pd.DataFrame(columns=list(BIN_COLUMNS))
    low, high = np.percentile(a, BIN_PERCENTILES)
    if not high > low:
        return pd.DataFrame(columns=list(BIN_COLUMNS))
    edges = np.linspace(low, high, n_bins + 1)
    rows = []
    for k in range(n_bins):
        inside = (a >= edges[k]) & (
            a < edges[k + 1] if k < n_bins - 1 else a <= edges[k + 1])
        n = int(inside.sum())
        if n < MIN_BIN_DAYS:
            continue
        rows.append({
            "lwa_low": float(edges[k]), "lwa_high": float(edges[k + 1]),
            "lwa_mean": float(a[inside].mean()),
            "flux_mean": float(f[inside].mean()),
            "flux_ci": float(CI_FACTOR * f[inside].std(ddof=1)
                             / np.sqrt(n)),
            "n": n,
        })
    return pd.DataFrame(rows, columns=list(BIN_COLUMNS))


def fit_summary(table: pd.DataFrame) -> dict:
    r'''Flux-capacity parabola of the days and the share above A_c.

    Parameters
    ----------
    table : pd.DataFrame
        ``lwa``, ``zonal_flux`` and ``event_id`` of every day.

    Returns
    -------
    dict
        ``C``, ``alpha``, ``F_max``, ``A_c`` and ``r2`` of
        ``analyze_flux_capacity.fit_capacity``; ``n_days`` and
        ``n_events`` with finite values; ``frac_above_A_c``, NaN when
        A_c is.

    Examples
    --------
    >>> a = np.array([5.0, 10.0, 40.0, 50.0])
    >>> table = pd.DataFrame({"lwa": a, "zonal_flux": (30.0 - 0.5 * a) * a,
    ...                       "event_id": ["E1", "E1", "E2", "E2"]})
    >>> fit = fit_summary(table)
    >>> round(fit["A_c"], 6), fit["frac_above_A_c"], fit["n_events"]
    (30.0, 0.5, 2)
    '''
    lwa = table["lwa"].to_numpy(dtype=float)
    flux = table["zonal_flux"].to_numpy(dtype=float)
    ok = np.isfinite(lwa) & np.isfinite(flux)
    fit = capacity.fit_capacity(lwa[ok], flux[ok])
    a_c = float(fit["A_crit"])
    above = (float(np.mean(lwa[ok] > a_c))
             if np.isfinite(a_c) and ok.any() else float("nan"))
    return {
        "C": float(fit["C"]), "alpha": float(fit["alpha_F"]),
        "F_max": float(fit["F_max"]), "A_c": a_c, "r2": float(fit["r2"]),
        "n_days": int(ok.sum()),
        "n_events": int(table.loc[ok, "event_id"].nunique()),
        "frac_above_A_c": above,
    }
```

4. Verify the tests pass.

5. Commit:
```bash
git add evaluation/sae/wave_flow/train_blocking_flux_capacity.py \
        tests/test_sae_wave_flow_train_flux_capacity.py
git commit -m "feat: box means, binned means and capacity fit"
```

---

### Task 6: Figure

**Files:** both files of Task 1.

**Steps:**

1. Add to `TestTrainFluxCapacityUnittest`:

```python
    def test_plot_scatter_draws_days_parabola_and_bins(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Points, parabola, titles and the saved file.'''
        table = pd.DataFrame({
            "lwa": WINTER_LWA,
            "zonal_flux": CAPACITY * WINTER_LWA - ALPHA * WINTER_LWA ** 2,
            "event_id": ["E1"] * 4 + ["E3"] * 4,
        })
        a = np.linspace(0.0, 40.0, 200)
        path = tmp_path / flux.FIGURE_FILE

        figure = flux._plot_scatter(table, flux.fit_summary(table),
                                    flux.binned_means(a, a, 2), "T", "S",
                                    path, 40)

        axis = figure.axes[0]
        assert flux.PARABOLA_LABEL in [line.get_label()
                                       for line in axis.lines]
        assert len(axis.collections[0].get_offsets()) == 8
        assert figure._suptitle.get_text() == "T"
        assert axis.get_title() == "S"
        assert path.is_file()
```

and to `TestTrainFluxCapacityEdgeCases`:

```python
    def test_plot_scatter_without_fit(self, tmp_path: Path) -> None:
        r'''A NaN fit draws the days without the parabola.'''
        table = pd.DataFrame({"lwa": [1.0, 2.0], "zonal_flux": [1.0, 2.0],
                              "event_id": ["E1", "E1"]})

        figure = flux._plot_scatter(
            table, flux.fit_summary(table),
            flux.binned_means(table["lwa"], table["zonal_flux"]), "T",
            "S", tmp_path / "x.png", 40)

        assert flux.PARABOLA_LABEL not in [
            line.get_label() for line in figure.axes[0].lines]
```

2. Verify the two new tests fail.

3. Append to the module (after `fit_summary`):

```python
def _plot_scatter(
        table: pd.DataFrame,
        fit: dict,
        bins: pd.DataFrame,
        title: str,
        subtitle: str,
        path: Path,
        dpi: int,
) -> plt.Figure:
    r'''F against A of every day, the parabola, binned means, A_c, F_max.

    F is drawn in 10^2 m2 s-2 (``FLUX_DISPLAY_SCALE``); without a
    finite fit only the days and the binned means are drawn.
    '''
    lwa = table["lwa"].to_numpy(dtype=float)
    flux = table["zonal_flux"].to_numpy(dtype=float)
    ok = np.isfinite(lwa) & np.isfinite(flux)
    lwa, flux = lwa[ok], flux[ok] * FLUX_DISPLAY_SCALE
    with plt.rc_context(FIGURE_STYLE):
        figure, axis = plt.subplots(figsize=FIGURE_SIZE,
                                    constrained_layout=True)
        axis.axhline(0.0, color="0.7", linewidth=0.8)
        axis.scatter(lwa, flux, label=POINT_LABEL, **POINT_STYLE)
        if lwa.size and np.isfinite([fit["C"], fit["alpha"]]).all():
            a = np.linspace(0.0, 1.02 * float(lwa.max()), CURVE_POINTS)
            axis.plot(a, (fit["C"] * a - fit["alpha"] * a * a)
                      * FLUX_DISPLAY_SCALE, color="black", linewidth=2.0,
                      label=PARABOLA_LABEL)
        if np.isfinite(fit["A_c"]):
            axis.axvline(fit["A_c"], color="0.25", linestyle="--",
                         linewidth=1.2)
            axis.axhline(fit["F_max"] * FLUX_DISPLAY_SCALE, color="0.25",
                         linestyle="--", linewidth=1.2)
        if len(bins):
            axis.errorbar(bins["lwa_mean"],
                          bins["flux_mean"] * FLUX_DISPLAY_SCALE,
                          yerr=bins["flux_ci"] * FLUX_DISPLAY_SCALE,
                          fmt="s", color="black", markersize=6,
                          capsize=3, linewidth=1.2, label=BIN_LABEL)
        axis.set_xlim(left=0.0)
        axis.set_xlabel(r"$\langle A\rangle\cos\phi$ (m s$^{-1}$)")
        axis.set_ylabel(r"$\langle F_\lambda\rangle$ "
                        r"(10$^2$ m$^2$ s$^{-2}$)")
        axis.set_title(subtitle)
        axis.text(0.98, 0.98, _fit_text(fit), transform=axis.transAxes,
                  ha="right", va="top", fontsize=11,
                  bbox={"boxstyle": "round", "facecolor": "white",
                        "edgecolor": "0.6", "alpha": 0.9})
        axis.legend(loc="upper left", frameon=False, fontsize=11)
        axis.grid(alpha=0.3)
        figure.suptitle(title)
        capacity._save(figure, path, dpi)
    return figure


def _fit_text(fit: dict) -> str:
    r'''Fitted parameters, the sample and the share above A_c.

    Examples
    --------
    >>> _fit_text({"C": 30.0, "alpha": 0.5, "F_max": 450.0, "A_c": 30.0,
    ...            "r2": 0.9, "n_days": 8, "n_events": 2,
    ...            "frac_above_A_c": 0.5}).splitlines()[-1]
    'A > $A_c$: 50 %'
    '''
    return "\n".join([
        f"C = {fit['C']:.3g} m s$^{{-1}}$",
        f"α = {fit['alpha']:.3g}",
        f"$F_{{max}}$ = {fit['F_max'] * FLUX_DISPLAY_SCALE:.3g} "
        "(10$^2$ m$^2$ s$^{-2}$)",
        f"$A_c$ = {fit['A_c']:.3g} m s$^{{-1}}$",
        f"R$^2$ = {fit['r2']:.2f}",
        f"{fit['n_days']} days, {fit['n_events']} events",
        f"A > $A_c$: {100.0 * fit['frac_above_A_c']:.0f} %",
    ])


def _box_text(box: tuple[float, float, float, float]) -> str:
    r'''The box as a subtitle.

    Examples
    --------
    >>> _box_text((0.0, 60.0, 50.0, 75.0))
    'Box mean 0–60°E, 50–75°N'
    '''
    west, east, south, north = box
    return f"Box mean {west:g}–{east:g}°E, {south:g}–{north:g}°N"
```

4. Verify the tests pass.

5. Commit:
```bash
git add evaluation/sae/wave_flow/train_blocking_flux_capacity.py \
        tests/test_sae_wave_flow_train_flux_capacity.py
git commit -m "feat: LWA flux scatter of winter blocking days"
```

---

### Task 7: main

**Files:** both files of Task 1.

**Steps:**

1. Add to `TestTrainFluxCapacityFunctional`:

```python
    def test_main_writes_every_output(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path,
    ) -> None:
        r'''Cache, box means, fit, figure and record of the winter days.'''
        _make_catalog(tmp_path)
        counts = _patch_inputs(monkeypatch, _make_store())

        table = flux.main(_run_args(tmp_path))

        out = tmp_path / "out"
        for name in (flux.CACHE_FILE, flux.BOX_FILE, flux.FIT_FILE,
                     flux.FIGURE_FILE, flux.RECORD_FILE):
            assert (out / name).is_file()
        assert counts["terms"] == 4 * len(WINTER_DATES)
        np.testing.assert_allclose(table["lwa"], WINTER_LWA)
        fit = pd.read_csv(out / flux.FIT_FILE).iloc[0]
        assert fit["C"] == pytest.approx(CAPACITY)
        assert fit["A_c"] == pytest.approx(30.0)
        assert fit["frac_above_A_c"] == pytest.approx(0.5)
        record = json.loads((out / flux.RECORD_FILE).read_text())
        assert (record["n_days"], record["n_events"]) == (8, 2)

    def test_main_reuses_the_cache_until_overwrite(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path,
    ) -> None:
        r'''A second run computes nothing; --overwrite recomputes all.'''
        _make_catalog(tmp_path)
        counts = _patch_inputs(monkeypatch, _make_store())

        flux.main(_run_args(tmp_path))
        flux.main(_run_args(tmp_path))
        reused = counts["terms"]
        flux.main(_run_args(tmp_path, "--overwrite"))

        assert reused == 32
        assert counts["terms"] == 64
```

to `TestTrainFluxCapacityErrors`:

```python
    def test_main_refuses_a_cache_of_another_kmax(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path,
    ) -> None:
        r'''Another --kmax without --overwrite raises ValueError.'''
        _make_catalog(tmp_path)
        _patch_inputs(monkeypatch, _make_store())
        flux.main(_run_args(tmp_path))

        with pytest.raises(ValueError, match="--overwrite"):
            flux.main(_run_args(tmp_path, "--kmax", "10"))
```

and to `TestTrainFluxCapacityEdgeCases`:

```python
    def test_main_skip_failed_leaves_the_day_out(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path,
    ) -> None:
        r'''A failed day is NaN, recorded and left out of the fit.'''
        _make_catalog(tmp_path)
        _patch_inputs(monkeypatch, _make_store(), _failing_terms)

        table = flux.main(_run_args(tmp_path, "--skip-failed"))

        out = tmp_path / "out"
        assert np.isnan(table["lwa"][1]) and table["n_states"][1] == 0
        record = json.loads((out / flux.RECORD_FILE).read_text())
        assert len(record["failed_states"]) == 4
        assert pd.read_csv(out / flux.FIT_FILE)["n_days"][0] == 7
```

2. Verify the four new tests fail.

3. Append to the module (after `_box_text`; `main` is public but kept after
   the helpers it needs is fine), and end the file with the entry point:

```python
def main(argv: list[str] | None = None) -> pd.DataFrame:
    r'''Days, daily fields, box means, fit, figure and record.

    Parameters
    ----------
    argv : list[str] or None
        Command line; None reads ``sys.argv``.

    Returns
    -------
    pd.DataFrame
        ``date``, ``event_id``, ``n_states``, ``lwa`` and ``zonal_flux``
        of every winter blocking day.

    Raises
    ------
    FileNotFoundError
        If the catalog or the store is missing.
    ValueError
        If the arguments are invalid, no day is in winter, a time is
        not in the store or the cache records other settings.
    RuntimeError
        If falwa fails on a state without ``--skip-failed``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    '''
    args = build_parser().parse_args(argv)
    _validate_args(args)
    box = tuple(float(value) for value in args.box)
    catalog_path = Path(args.catalog_dir) / CATALOG_FILE
    days_table = winter_days(load_catalog(catalog_path))
    days = pd.DatetimeIndex(days_table["date"])
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {"store": str(args.store), "kmax": int(args.kmax),
                "dz": float(args.dz)}
    cache_path = out_dir / CACHE_FILE
    cache = None if args.overwrite else load_cache(cache_path, settings)
    todo = (days if cache is None
            else days[~days.isin(pd.DatetimeIndex(cache["date"].values))])
    print(f"{len(days)} winter blocking days of "
          f"{days_table['event_id'].nunique()} events; {len(todo)} to "
          "compute", flush=True)
    failed = []
    if len(todo):
        dataset, state_key = single._open_analysis(Path(args.store))
        new, failed = compute_days(dataset, state_key, todo, args.kmax,
                                   args.dz, args.skip_failed)
        ids = days_table.set_index("date").loc[
            pd.DatetimeIndex(new["date"].values), "event_id"]
        new = new.assign_coords(event_id=("date",
                                           ids.to_numpy(dtype=str)))
        cache = new if cache is None else merge_cache(cache, new)
        write_cache(cache, cache_path, settings)
    fields = cache.sel(date=days)
    table = days_table.assign(
        n_states=np.asarray(fields["n_states"].values, dtype=int),
        **box_means(fields, box),
    )
    fit = fit_summary(table)
    bins = binned_means(table["lwa"], table["zonal_flux"], args.n_bins)
    table.to_csv(out_dir / BOX_FILE, index=False, date_format="%Y-%m-%d")
    pd.DataFrame([{**fit, "west": box[0], "east": box[1],
                   "south": box[2], "north": box[3]}]).to_csv(
        out_dir / FIT_FILE, index=False)
    title = (f"DJF European blocking days, {days.year.min()}–"
             f"{days.year.max()}")
    _plot_scatter(table, fit, bins, title, _box_text(box),
                  out_dir / FIGURE_FILE, args.dpi)
    common.write_json(out_dir / RECORD_FILE, {
        "arguments": {key: (str(value) if isinstance(value, Path)
                            else value)
                      for key, value in vars(args).items()},
        "catalog": str(catalog_path),
        "store": str(args.store),
        "box": list(box),
        "winter_months": list(WINTER_MONTHS),
        "n_days": int(len(days)),
        "n_events": int(days_table["event_id"].nunique()),
        "computed_days": int(len(todo)),
        "failed_states": failed,
    })
    print(f"C = {fit['C']:.3g} m/s, alpha = {fit['alpha']:.3g}, A_c = "
          f"{fit['A_c']:.3g} m/s, F_max = {fit['F_max']:.3g} m2/s2, "
          f"R2 = {fit['r2']:.2f}, {100.0 * fit['frac_above_A_c']:.0f} % "
          "of the days above A_c")
    print(f"Wrote {out_dir}")
    return table


if __name__ == "__main__":
    main()
```

4. Verify the tests pass, then the whole file with doctests:
   `$PY -m pytest tests/test_sae_wave_flow_train_flux_capacity.py --doctest-modules evaluation/sae/wave_flow/train_blocking_flux_capacity.py -q --no-cov -p no:cacheprovider`

5. Commit:
```bash
git add evaluation/sae/wave_flow/train_blocking_flux_capacity.py \
        tests/test_sae_wave_flow_train_flux_capacity.py
git commit -m "feat: winter blocking LWA flux capacity script"
```

---

### Task 8: README, style checks and the real run

**Files:** modify `evaluation/sae/wave_flow/README.md`.

**Steps:**

1. In the run-order block of the README, after step 6, add:

```bash
# 7. 训练期 1979–2018 冬季（DJF）欧洲阻塞日的 LWA–通量关系（NH18 图 4）：
#    逐日方框平均的 <A>cosφ 与 <F_λ>，拟合 F = C·A − α·A²
python -m evaluation.sae.wave_flow.train_blocking_flux_capacity
```

   and after the 分析 1b reading notes add:

```markdown
**训练期冬季阻塞日的通量容量（`train_flux_capacity/fit_parameters.csv`、`lwa_flux_scatter.png`）**
- 样本只有冬季阻塞日，A 偏大；抛物线左半支主要由“过原点”约束，C、A_c 需谨慎解读。
- `frac_above_A_c`：A 超过 A_c 的阻塞日比例，即落在抛物线右支（通量随 A 增加而减小，“交通堵塞”）的比例。
```

2. Check line lengths:
   `awk 'length > 79 {print FILENAME": "FNR": "length}' evaluation/sae/wave_flow/train_blocking_flux_capacity.py tests/test_sae_wave_flow_train_flux_capacity.py`
   (expect no output).

3. Run the wave-flow tests together:
   `$PY -m pytest tests/test_sae_wave_flow*.py -q --no-cov -p no:cacheprovider`

4. Real run (about 15-30 min for 809 days; reading dominates):
   `$PY -m evaluation.sae.wave_flow.train_blocking_flux_capacity`
   then look at `evaluation/sae_wave_flow/train_flux_capacity/lwa_flux_scatter.png`; move the text box or legend if they cover points.

5. Commit:
```bash
git add evaluation/sae/wave_flow/README.md
git commit -m "docs: run the winter blocking flux capacity script"
```

---

## Self-review

- Spec coverage:
  - days and winter filter: Task 1;
  - reading one slice per run of consecutive days: Tasks 2-3;
  - falwa, daily means, falwa weighting: Task 3;
  - box means: Task 5;
  - cache with settings check and `--overwrite`: Tasks 4, 7;
  - fit, binned means, `frac_above_A_c`: Task 5;
  - figure: Task 6;
  - outputs and record: Task 7;
  - errors: Tasks 1, 3, 4, 7;
  - tests: every task;
  - README: Task 8.
- No placeholders. Every function called is defined in the plan or exists in
  the repository: `era5.read_window`, `era5.event_fields`,
  `era5.daily_means`, `era5.falwa_weighted`, `capacity.fit_capacity`,
  `capacity._save`, `common.box_mean`, `common.write_json`,
  `export_multilevel.variable_names`, `single._open_analysis`,
  `lifecycle.OUTPUT_DIR`, `lifecycle.TRAIN_PATH`.
- Names used across tasks: `FIELDS`, `CATALOG_FILE`, `CACHE_FILE`, `BOX_FILE`,
  `FIT_FILE`, `FIGURE_FILE`, `RECORD_FILE`, `BIN_COLUMNS`, `MIN_BIN_DAYS`,
  `PARABOLA_LABEL`, `DEFAULT_CATALOG_DIR`, `DEFAULT_STORE`, `fit_summary`
  keys `C`, `alpha`, `F_max`, `A_c`, `r2`, `n_days`, `n_events`,
  `frac_above_A_c`.
