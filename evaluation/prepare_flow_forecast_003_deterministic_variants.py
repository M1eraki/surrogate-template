from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

REPO_ROOT = Path(__file__).resolve().parents[1]
FORECAST_ROOT = REPO_ROOT / "data/forecasts"

DEFAULT_SOURCE_PATH = FORECAST_ROOT / "XuanJi_flow_forecast_03" / "forecast.zarr"
DEFAULT_MEAN_OUTPUT_PATH = FORECAST_ROOT / "XuanJi_flow_forecast_03_mean" / "forecast.zarr"
DEFAULT_MEMBER0_OUTPUT_PATH = FORECAST_ROOT / "XuanJi_flow_forecast_03_member0" / "forecast.zarr"

ENSEMBLE_DIM_NAMES = ("ensemble", "member")
DEFAULT_INIT_TIME_CHUNK = 64


def derive_output_paths(source: Path, member_index: int) -> tuple[Path, Path]:
    source = source.resolve()
    if source == DEFAULT_SOURCE_PATH.resolve() and member_index == 0:
        return DEFAULT_MEAN_OUTPUT_PATH, DEFAULT_MEMBER0_OUTPUT_PATH

    if source.name != "forecast.zarr":
        raise ValueError(
            f"Expected source zarr directory to be named 'forecast.zarr', got: {source}"
        )

    forecast_dir = source.parent
    parent = forecast_dir.parent
    mean_output = parent / f"{forecast_dir.name}_mean" / source.name
    member_output = parent / f"{forecast_dir.name}_member{member_index}" / source.name
    return mean_output, member_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Precompute deterministic flow forecast variants from an ensemble zarr: "
            "the ensemble mean and a single member."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE_PATH,
        help=f"Input forecast zarr path. Default: {DEFAULT_SOURCE_PATH}",
    )
    parser.add_argument(
        "--mean-output",
        type=Path,
        default=None,
        help=(
            "Output zarr path for the ensemble mean. If omitted, derive "
            "<forecast_name>_mean/forecast.zarr next to the source."
        ),
    )
    parser.add_argument(
        "--member-output",
        type=Path,
        default=None,
        help=(
            "Output zarr path for the selected member. If omitted, derive "
            "<forecast_name>_member{member_index}/forecast.zarr next to the source."
        ),
    )
    parser.add_argument(
        "--member-index",
        type=int,
        default=0,
        help="Member index to extract for the deterministic member forecast.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output zarr directories if they already exist.",
    )
    parser.add_argument(
        "--mean-only",
        action="store_true",
        help="Only write the ensemble-mean zarr; skip extracting member0.",
    )
    parser.add_argument(
        "--member-only",
        action="store_true",
        help="Only write the selected member zarr; skip computing the ensemble mean.",
    )
    args = parser.parse_args()
    if args.mean_only and args.member_only:
        raise ValueError("--mean-only and --member-only cannot be used together.")
    if args.mean_output is None or args.member_output is None:
        derived_mean, derived_member = derive_output_paths(args.source, args.member_index)
        if args.mean_output is None:
            args.mean_output = derived_mean
        if args.member_output is None:
            args.member_output = derived_member
    return args


def open_dataset_auto(path: Path) -> xr.Dataset:
    try:
        return xr.open_zarr(path, consolidated=False)
    except Exception:
        return xr.open_zarr(path, consolidated=True)


def get_ensemble_dim(ds: xr.Dataset) -> str | None:
    for dim_name in ENSEMBLE_DIM_NAMES:
        if dim_name in ds.dims:
            return dim_name
    return None


def _remove_path(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
        return
    path.unlink()


def _output_chunk_map(ds: xr.Dataset) -> dict[str, int]:
    chunk_map: dict[str, int] = {}
    for dim_name, size in ds.sizes.items():
        if dim_name == "init_time":
            chunk_map[dim_name] = min(DEFAULT_INIT_TIME_CHUNK, int(size))
        elif dim_name == "lead_time":
            chunk_map[dim_name] = int(size)
        elif dim_name == "var_name":
            chunk_map[dim_name] = 1
        elif dim_name == "level":
            chunk_map[dim_name] = 1
        elif dim_name in {"latitude", "longitude", "lat", "lon"}:
            chunk_map[dim_name] = int(size)
        else:
            chunk_map[dim_name] = int(size)
    return chunk_map


def _reduce_dataarray(
    da: xr.DataArray,
    ensemble_dim: str,
    mode: str,
    member_index: int,
) -> xr.DataArray:
    if ensemble_dim not in da.dims:
        return da

    if mode == "mean":
        if np.issubdtype(da.dtype, np.number):
            return da.mean(dim=ensemble_dim, skipna=True, keep_attrs=True)
        return da.isel({ensemble_dim: 0}, drop=True)

    if mode == "member":
        max_index = da.sizes[ensemble_dim] - 1
        member_index = min(max(0, member_index), max_index)
        return da.isel({ensemble_dim: member_index}, drop=True)

    raise ValueError(f"Unsupported mode={mode!r}. Use 'mean' or 'member'.")


def build_variant_dataset(
    ds: xr.Dataset,
    ensemble_dim: str,
    mode: str,
    member_index: int,
) -> xr.Dataset:
    reduced_data_vars = {
        name: _reduce_dataarray(da, ensemble_dim, mode=mode, member_index=member_index)
        for name, da in ds.data_vars.items()
    }
    out = xr.Dataset(reduced_data_vars, attrs=ds.attrs)

    for coord_name, coord in ds.coords.items():
        if ensemble_dim in coord.dims:
            continue
        if coord_name not in out.coords:
            out = out.assign_coords({coord_name: coord})

    return out.chunk(_output_chunk_map(out))


def write_dataset(ds: xr.Dataset, output_path: Path, overwrite: bool) -> None:
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output path already exists: {output_path}. "
                "Use --overwrite to replace it."
            )
        _remove_path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with ProgressBar():
        ds.to_zarr(output_path, mode="w", consolidated=False)


def main() -> None:
    args = parse_args()
    if not args.source.exists():
        raise FileNotFoundError(f"Source forecast zarr not found: {args.source}")

    ds_source = open_dataset_auto(args.source)
    ensemble_dim = get_ensemble_dim(ds_source)
    if ensemble_dim is None:
        raise ValueError(
            f"No ensemble dimension found in source dataset: {args.source}. "
            f"Expected one of {ENSEMBLE_DIM_NAMES}."
        )

    print(f"Source: {args.source}")
    print(f"Detected ensemble dim: {ensemble_dim}")
    print(f"Mean output: {args.mean_output}")
    print(f"Member output: {args.member_output} (member_index={args.member_index})")

    if not args.member_only:
        ds_mean = build_variant_dataset(
            ds_source,
            ensemble_dim=ensemble_dim,
            mode="mean",
            member_index=args.member_index,
        )
        write_dataset(ds_mean, args.mean_output, overwrite=args.overwrite)

    if not args.mean_only:
        ds_member = build_variant_dataset(
            ds_source,
            ensemble_dim=ensemble_dim,
            mode="member",
            member_index=args.member_index,
        )
        write_dataset(ds_member, args.member_output, overwrite=args.overwrite)

    print("Finished writing deterministic flow forecast variants.")


if __name__ == "__main__":
    main()
