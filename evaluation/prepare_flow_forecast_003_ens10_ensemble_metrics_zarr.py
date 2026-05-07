#!/usr/bin/env python
# coding: utf-8

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import xarray as xr
from dask.diagnostics import ProgressBar


REPO_ROOT = Path(__file__).resolve().parents[1]
FORECAST_ROOT = REPO_ROOT / "data/forecasts"

DEFAULT_SOURCE_PATH = FORECAST_ROOT / "flow_forecast_nemb512_ens10_seed1" / "forecast.zarr"
DEFAULT_OUTPUT_PATH = FORECAST_ROOT / "flow_forecast_nemb512_ens10_seed1_ensemble_metrics" / "forecast.zarr"

DEFAULT_INIT_TIME_CHUNK = 32
DEFAULT_LEAD_TIME_CHUNK = 4


def derive_output_path(source: Path) -> Path:
    source = source.resolve()
    if source == DEFAULT_SOURCE_PATH.resolve():
        return DEFAULT_OUTPUT_PATH

    if source.name != "forecast.zarr":
        raise ValueError(
            f"Expected source zarr directory to be named 'forecast.zarr', got: {source}"
        )

    forecast_dir = source.parent
    return forecast_dir.parent / f"{forecast_dir.name}_ensemble_metrics" / source.name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rechunk a flow ensemble forecast zarr into an evaluation-friendly zarr "
            "for ensemble metrics. The output keeps the ensemble dimension, but "
            "stores var_name and level as singleton chunks so single target reads "
            "do not pull unrelated variables/levels from disk."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE_PATH,
        help=f"Input forecast zarr path. Default: {DEFAULT_SOURCE_PATH}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output rechunked zarr path. If omitted, derive "
            "<forecast_name>_ensemble_metrics/forecast.zarr next to the source."
        ),
    )
    parser.add_argument(
        "--init-time-chunk",
        type=int,
        default=DEFAULT_INIT_TIME_CHUNK,
        help=f"Chunk size for init_time. Default: {DEFAULT_INIT_TIME_CHUNK}",
    )
    parser.add_argument(
        "--lead-time-chunk",
        type=int,
        default=DEFAULT_LEAD_TIME_CHUNK,
        help=f"Chunk size for lead_time. Default: {DEFAULT_LEAD_TIME_CHUNK}",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output zarr directory if it already exists.",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = derive_output_path(args.source)
    return args


def open_dataset_auto(path: Path) -> xr.Dataset:
    try:
        return xr.open_zarr(path, consolidated=False)
    except Exception:
        return xr.open_zarr(path, consolidated=True)


def _remove_path(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
        return
    path.unlink()


def build_output_chunk_map(
    ds: xr.Dataset,
    *,
    init_time_chunk: int,
    lead_time_chunk: int,
) -> dict[str, int]:
    chunk_map: dict[str, int] = {}
    for dim_name, size in ds.sizes.items():
        if dim_name == "init_time":
            chunk_map[dim_name] = min(max(1, int(init_time_chunk)), int(size))
        elif dim_name == "lead_time":
            chunk_map[dim_name] = min(max(1, int(lead_time_chunk)), int(size))
        elif dim_name == "ensemble":
            chunk_map[dim_name] = int(size)
        elif dim_name == "var_name":
            chunk_map[dim_name] = 1
        elif dim_name == "level":
            chunk_map[dim_name] = 1
        elif dim_name in {"longitude", "latitude", "lon", "lat"}:
            chunk_map[dim_name] = int(size)
        else:
            chunk_map[dim_name] = int(size)
    return chunk_map


def estimate_truth_chunk_bytes(ds: xr.Dataset, chunk_map: dict[str, int]) -> int | None:
    if "truth" not in ds.data_vars:
        return None
    da = ds["truth"]
    itemsize = da.dtype.itemsize
    chunk_elems = 1
    for dim_name in da.dims:
        chunk_elems *= int(chunk_map.get(dim_name, ds.sizes[dim_name]))
    return int(chunk_elems * itemsize)


def format_bytes(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown"
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TB"


def strip_inherited_zarr_chunk_encoding(ds: xr.Dataset) -> xr.Dataset:
    ds = ds.copy()
    for name in ds.variables:
        ds[name].encoding.pop("chunks", None)
        ds[name].encoding.pop("preferred_chunks", None)
    return ds


def main() -> None:
    args = parse_args()
    if not args.source.exists():
        raise FileNotFoundError(f"Source forecast zarr not found: {args.source}")

    ds_source = open_dataset_auto(args.source)
    chunk_map = build_output_chunk_map(
        ds_source,
        init_time_chunk=args.init_time_chunk,
        lead_time_chunk=args.lead_time_chunk,
    )
    estimated_chunk_bytes = estimate_truth_chunk_bytes(ds_source, chunk_map)

    print(f"Source: {args.source}")
    print(f"Output: {args.output}")
    print(f"Chunk map: {chunk_map}")
    print(f"Estimated truth chunk size: {format_bytes(estimated_chunk_bytes)}")

    ds_rechunked = ds_source.chunk(chunk_map)
    ds_rechunked = strip_inherited_zarr_chunk_encoding(ds_rechunked)

    if args.output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output path already exists: {args.output}. Use --overwrite to replace it."
            )
        _remove_path(args.output)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProgressBar():
        ds_rechunked.to_zarr(args.output, mode="w", consolidated=False)

    print("Finished writing rechunked ensemble-metrics zarr.")


if __name__ == "__main__":
    main()
