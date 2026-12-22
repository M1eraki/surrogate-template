#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Score 1.5 degree forecasts on chosen variables only.

Runs the 1.5 degree branch of ``rmse_test_style.py`` without its
5.625 degree inputs, so it also works where only the 1.5 degree
truth, climatology and statistics exist, e.g. on Jean Zay. RMSE and
ACC come from the same functions, and the summary CSV has the same
columns, so ``plot_rmse_test_style_multi_source.py`` reads it as is.

Variables are named as the ``var_level`` labels of the summary,
``var@level`` or ``var@surface``; ``all`` scores every variable of the
forecast. Metrics already in the output for other forecasts or other
variables are kept, the requested ones are replaced.

Examples
--------
>>> python evaluation/rmse_test_style_hires.py \
...     --data-root /lustre/.../more_level_data \
...     --forecast XuanJi_det_swin_1p5_001=/lustre/.../forecast.zarr \
...     --var-levels geopotential@500 2m_temperature@surface
'''

# System modules
import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

# External modules
import pandas as pd
import xarray as xr

# Internal modules
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmse_test_style as rts  # noqa: E402


main_logger = logging.getLogger(__name__)

__all__ = ["main", "parse_var_level", "run", "select_targets"]


Target = Tuple[str, Optional[float]]

ALL_VAR_LEVELS = "all"
SURFACE_LEVEL = "surface"
# The panels of plot_rmse_test_style_multi_source.py.
DEFAULT_VAR_LEVELS = (
    "2m_temperature@surface",
    "10m_u_component_of_wind@surface",
    "10m_v_component_of_wind@surface",
    "mean_sea_level_pressure@surface",
    "specific_humidity@700",
    "temperature@500",
    "u_component_of_wind@250",
    "geopotential@500",
)
DEFAULT_OUTPUT_TAG = "hires"
METRIC_INDEX = ["forecast_name", "var_level", "lead_time"]


def parse_var_level(label: str) -> Target:
    r'''
    Turn a ``var@level`` label into a ``(var_name, level)`` target.

    Parameters
    ----------
    label : str
        ``var@level`` with a numeric level, or ``var@surface``.

    Returns
    -------
    Tuple[str, Optional[float]]
        Variable name and level, None for a surface variable.

    Raises
    ------
    ValueError
        If the label has no ``@``, no variable name, or a level that
        is neither ``surface`` nor a number.

    Examples
    --------
    >>> parse_var_level("geopotential@500")
    ('geopotential', 500.0)
    >>> parse_var_level("2m_temperature@surface")
    ('2m_temperature', None)
    '''
    var_name, sep, level = label.strip().rpartition("@")
    if not sep or not var_name or not level:
        raise ValueError(
            f"Variable {label!r} must be 'var@level' or 'var@surface'."
        )
    if level == SURFACE_LEVEL:
        return var_name, None
    try:
        return var_name, float(level)
    except ValueError as exc:
        raise ValueError(
            f"Level of {label!r} must be a number or 'surface'."
        ) from exc


def _parse_forecast(spec: str) -> Tuple[str, Path]:
    r'''
    Split a ``name=path`` forecast argument.

    Parameters
    ----------
    spec : str
        Forecast name, ``=`` and the path of its ``forecast.zarr``.

    Returns
    -------
    Tuple[str, Path]
        Forecast name, as written to the summary, and store path.

    Raises
    ------
    argparse.ArgumentTypeError
        If the name or the path is missing.

    Examples
    --------
    >>> _parse_forecast("det=/data/forecast.zarr")
    ('det', PosixPath('/data/forecast.zarr'))
    '''
    name, sep, path = spec.partition("=")
    if not sep or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError(
            f"Forecast {spec!r} must be 'name=path/to/forecast.zarr'."
        )
    return name.strip(), Path(path.strip())


def select_targets(
        ds_forecast: xr.Dataset,
        var_levels: Sequence[str],
) -> List[Target]:
    r'''
    Targets of a forecast for the requested ``var@level`` labels.

    Parameters
    ----------
    ds_forecast : xr.Dataset
        Packed forecast with ``truth``, ``var_name`` and ``level``.
    var_levels : sequence of str
        Labels to score, or the single label ``all``.

    Returns
    -------
    List[Tuple[str, Optional[float]]]
        Targets in the requested order, duplicates removed.

    Raises
    ------
    ValueError
        If no label is given, a label is malformed, or a variable or
        level is not in the forecast.

    Examples
    --------
    >>> select_targets(ds_forecast, ["geopotential@500"])
    ... # doctest: +SKIP
    [('geopotential', 500.0)]
    '''
    available = rts.build_all_targets(ds_forecast)
    if list(var_levels) == [ALL_VAR_LEVELS]:
        return available
    if not var_levels:
        raise ValueError("Give at least one variable to score.")
    targets = list(dict.fromkeys(
        parse_var_level(label) for label in var_levels
    ))
    missing = [target for target in targets if target not in available]
    if missing:
        names = [rts.var_level_name(*target) for target in missing]
        choices = [rts.var_level_name(*target) for target in available]
        raise ValueError(
            f"Variables {names} are not in the forecast. "
            f"Available: {choices}"
        )
    return targets


def _configure_paths(
        data_root: Path,
        forecasts: Sequence[Tuple[str, Path]],
        output_dir: Path,
        output_tag: str,
) -> None:
    r'''
    Point the 1.5 degree inputs and the outputs of ``rts`` here.

    The truth, climatology and statistics keep their file names and
    are looked up in ``data_root``.

    Parameters
    ----------
    data_root : Path
        Folder of the 1.5 degree truth, climatology and statistics.
    forecasts : sequence of tuple
        ``(name, path)`` of every forecast to score.
    output_dir : Path
        Folder of the metrics zarr and summary CSV.
    output_tag : str
        Middle part of the output file names.

    Examples
    --------
    >>> _configure_paths(Path("/data"), [("det", Path("/f.zarr"))],
    ...                  Path("/out"), "hires")  # doctest: +SKIP
    '''
    rts.HIRES_TRUTH_DATA_PATH = data_root / rts.HIRES_TRUTH_DATA_PATH.name
    rts.HIRES_CLIM_DATA_PATH = data_root / rts.HIRES_CLIM_DATA_PATH.name
    rts.HIRES_STATS_PATH = data_root / rts.HIRES_STATS_PATH.name
    rts.HIRES_FORECAST_SOURCES = dict(forecasts)
    stem = f"metrics_test_style_multi_source_{output_tag}"
    rts.OUTPUT_DIR = output_dir
    rts.OUTPUT_METRICS_ZARR = output_dir / f"{stem}.zarr"
    rts.OUTPUT_SUMMARY_CSV = output_dir / f"{stem}_summary.csv"


def _merge_with_existing(new_ds: xr.Dataset) -> xr.Dataset:
    r'''
    Add the saved metrics that this run does not recompute.

    Parameters
    ----------
    new_ds : xr.Dataset
        ``rmse`` and ``acc`` over ``(forecast_name, var_level,
        lead_time)`` of this run.

    Returns
    -------
    xr.Dataset
        ``new_ds`` plus every saved ``(forecast_name, var_level)``
        pair it does not contain.

    Examples
    --------
    >>> merged = _merge_with_existing(new_ds)  # doctest: +SKIP
    '''
    existing = rts._load_existing_metrics()
    if existing is None:
        return new_ds
    new_df = new_ds[["rmse", "acc"]].to_dataframe().reset_index()
    old_df = existing[["rmse", "acc"]].to_dataframe().reset_index()
    old_df = old_df.dropna(subset=["rmse", "acc"], how="all")
    keys = METRIC_INDEX[:2]
    replaced = old_df.set_index(keys).index.isin(
        new_df.set_index(keys).index
    )
    kept = old_df[~replaced]
    if kept.empty:
        return new_ds
    kept_pairs = kept[keys].drop_duplicates().itertuples(index=False)
    main_logger.info(
        "Keeping saved metrics of %s",
        sorted({f"{name}:{var_level}" for name, var_level in kept_pairs}),
    )
    merged = pd.concat([kept, new_df], ignore_index=True)
    return merged.set_index(METRIC_INDEX).to_xarray()


def _describe(
        out_ds: xr.Dataset,
        forecasts: Sequence[Tuple[str, Path]],
        targets: Sequence[Target],
) -> xr.Dataset:
    r'''
    Attach the inputs and metric definitions to the metrics.

    Parameters
    ----------
    out_ds : xr.Dataset
        Metrics to save.
    forecasts : sequence of tuple
        ``(name, path)`` scored in this run.
    targets : sequence of tuple
        Targets scored in this run.

    Returns
    -------
    xr.Dataset
        ``out_ds`` with attributes set.

    Examples
    --------
    >>> out_ds = _describe(out_ds, forecasts, targets)  # doctest: +SKIP
    '''
    out_ds.attrs.update({
        "method": "mymodel_test_style_acc_rmse_hires_only",
        "hires_truth_data_path": str(rts.HIRES_TRUTH_DATA_PATH),
        "hires_clim_data_path": str(rts.HIRES_CLIM_DATA_PATH),
        "hires_stats_path": str(rts.HIRES_STATS_PATH),
        "hires_forecast_paths_repr": "; ".join(
            f"{name}={path}" for name, path in forecasts
        ),
        "last_run_var_levels": ",".join(
            rts.var_level_name(*target) for target in targets
        ),
        "alignment": "valid_time = init_time + lead_time",
        "spatial_weighting": "training_stats_lat_weights",
        "rmse_definition": (
            "sqrt(mean_time(mean_space_w((forecast-truth)^2)))"
        ),
        "acc_definition": (
            "mean_time(weighted_spatial_anomaly_correlation)"
        ),
    })
    return out_ds


def run(
        data_root: Path,
        forecasts: Sequence[Tuple[str, Path]],
        var_levels: Sequence[str],
        output_dir: Path,
        output_tag: str = DEFAULT_OUTPUT_TAG,
) -> xr.Dataset:
    r'''
    Score the forecasts and save the metrics and summary CSV.

    Parameters
    ----------
    data_root : Path
        Folder of the 1.5 degree truth, climatology and statistics.
    forecasts : sequence of tuple
        ``(name, path)`` of every forecast to score.
    var_levels : sequence of str
        ``var@level`` labels to score, or ``all``.
    output_dir : Path
        Folder of the metrics zarr and summary CSV.
    output_tag : str, optional, default = "hires"
        Middle part of the output file names.

    Returns
    -------
    xr.Dataset
        Saved metrics, this run merged with the kept older ones.

    Raises
    ------
    ValueError
        If no forecast is given, a name repeats, or a variable is not
        in a forecast.
    FileNotFoundError
        If an input store or the statistics file is missing.

    Examples
    --------
    >>> run(Path("/data"), [("det", Path("/f.zarr"))],
    ...     ["geopotential@500"], Path("/out"))  # doctest: +SKIP
    '''
    names = [name for name, _ in forecasts]
    if not names:
        raise ValueError("Give at least one --forecast name=path.")
    if len(set(names)) != len(names):
        raise ValueError(f"Forecast names repeat: {names}")
    _configure_paths(data_root, forecasts, output_dir, output_tag)
    rts._check_hires_paths()

    per_source: List[List[Target]] = []
    for _, path in forecasts:
        with rts.open_dataset_auto(path) as ds_forecast:
            per_source.append(select_targets(ds_forecast, var_levels))
    # Named variables are in every forecast; "all" keeps the shared ones.
    targets = [
        target for target in per_source[0]
        if all(target in other for other in per_source[1:])
    ]
    main_logger.info(
        "Scoring %s on %d variables: %s", names, len(targets),
        [rts.var_level_name(*target) for target in targets],
    )
    new_ds = xr.concat(
        rts.evaluate_hires_sources(set(names), targets),
        dim="forecast_name",
    )
    out_ds = _describe(
        _merge_with_existing(new_ds), forecasts, targets,
    )
    rts._save_metrics_dataset(out_ds, write_zarr=True)
    return out_ds


def _build_parser() -> argparse.ArgumentParser:
    r'''
    Command-line options of the script.

    Returns
    -------
    argparse.ArgumentParser
        Parser of ``--data-root``, ``--forecast``, ``--var-levels``,
        ``--output-dir`` and ``--output-tag``.

    Examples
    --------
    >>> _build_parser().parse_args(
    ...     ["--data-root", "/d", "--forecast", "a=/f.zarr"]).var_levels
    ['2m_temperature@surface', ...]
    '''
    parser = argparse.ArgumentParser(
        description="Score 1.5 degree forecasts on chosen variables.",
    )
    parser.add_argument(
        "--data-root", type=Path, default=rts.DATA_ROOT,
        help="Folder of the 1.5 degree truth, climatology and stats.",
    )
    parser.add_argument(
        "--forecast", dest="forecasts", type=_parse_forecast,
        action="append", required=True, metavar="NAME=PATH",
        help="Forecast name in the summary and its forecast.zarr; "
             "repeat for several forecasts.",
    )
    parser.add_argument(
        "--var-levels", nargs="+", default=list(DEFAULT_VAR_LEVELS),
        metavar="VAR@LEVEL",
        help="Variables to score, e.g. geopotential@500 "
             "2m_temperature@surface, or 'all'. Default: the eight "
             "panels of the plot script.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Folder of the metrics. Default: 'evaluation' next to "
             "the folder of the first forecast.",
    )
    parser.add_argument(
        "--output-tag", default=DEFAULT_OUTPUT_TAG,
        help="Output names are metrics_test_style_multi_source_"
             "<tag>.zarr and _<tag>_summary.csv.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> xr.Dataset:
    r'''
    Run the scoring from the command line.

    Parameters
    ----------
    argv : sequence of str, optional, default = None
        Arguments; None reads ``sys.argv``.

    Returns
    -------
    xr.Dataset
        Saved metrics.

    Examples
    --------
    >>> main(["--data-root", "/d", "--forecast", "a=/f.zarr",
    ...       "--var-levels", "geopotential@500"])  # doctest: +SKIP
    '''
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _build_parser().parse_args(argv)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = args.forecasts[0][1].parent.parent / "evaluation"
    return run(
        data_root=args.data_root,
        forecasts=args.forecasts,
        var_levels=args.var_levels,
        output_dir=output_dir,
        output_tag=args.output_tag,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
