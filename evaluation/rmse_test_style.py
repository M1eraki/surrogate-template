from __future__ import annotations

import sys
import shutil
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from tqdm.auto import tqdm

# =========================
# Config (edit as needed)
# =========================
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/net/libre/camelot/chaopeng.ji/data/more_level_val_data")

TRUTH_DATA_PATH = DATA_ROOT / "wb2_test_same_arch_64_32.zarr"
CLIM_DATA_PATH = DATA_ROOT / "clim_data_same_arch.zarr"
STATS_PATH = DATA_ROOT / "mean_std_all_timefirst_spatial_avg.pt"
FORECAST_ROOT = REPO_ROOT / "data/forecasts"
FORECAST_SOURCES: dict[str, Path] = {
    "geoarches_det_001_forecast": FORECAST_ROOT / "geoarches_det_001_forecast" / "forecast.zarr",
    "flow_forecast_003_ens10": FORECAST_ROOT / "flow_forecast_003_ens10_mean" / "forecast.zarr",
    "flow_forecast_003_ens10_member0": FORECAST_ROOT / "flow_forecast_003_ens10_member0" / "forecast.zarr",
    "flow_forecast_003_ens10_noise05": FORECAST_ROOT / "flow_forecast_003_ens10_noise05_mean" / "forecast.zarr",
    "flow_forecast_003_ens10_noise05_member0": FORECAST_ROOT / "flow_forecast_003_ens10_noise05_member0" / "forecast.zarr",
    "flow_forecast_003_ens10_seed1": FORECAST_ROOT / "flow_forecast_003_ens10_seed1_mean" / "forecast.zarr",
    "flow_forecast_003_ens10_seed1_member0": FORECAST_ROOT / "flow_forecast_003_ens10_seed1_member0" / "forecast.zarr",
    "flow_forecast_003_ens10_seed1_fp32": FORECAST_ROOT / "flow_forecast_003_ens10_seed1_fp32_mean" / "forecast.zarr",
    "flow_forecast_003_ens10_seed1_fp32_member0": FORECAST_ROOT / "flow_forecast_003_ens10_seed1_fp32_member0" / "forecast.zarr",
    "crps_flow": FORECAST_ROOT / "crps_flow_mean" / "forecast.zarr",
    "crps_flow_member0": FORECAST_ROOT / "crps_flow_member0" / "forecast.zarr",
    "crps_flow_forecast_ens10_seed1_fp32": FORECAST_ROOT / "crps_flow_forecast_ens10_seed1_fp32_mean" / "forecast.zarr",
    "crps_flow_forecast_ens10_seed1_fp32_member0": FORECAST_ROOT / "crps_flow_forecast_ens10_seed1_fp32_member0" / "forecast.zarr",
    "flow_forecast_nemb512_ens10_seed1": FORECAST_ROOT / "flow_forecast_nemb512_ens10_seed1_mean" / "forecast.zarr",
    "flow_forecast_nemb512_ens10_seed1_member0": FORECAST_ROOT / "flow_forecast_nemb512_ens10_seed1_member0" / "forecast.zarr",
    "det_crps_forecast_10ens_mean": FORECAST_ROOT / "det_crps_forecast_10ens_mean" / "forecast.zarr",
    "det_crps_forecast_10ens_member0": FORECAST_ROOT / "det_crps_forecast_10ens_member0" / "forecast.zarr",
    "det_crps_ens4_forecast_10ens_mean": FORECAST_ROOT / "det_crps_ens4_forecast_10ens_mean" / "forecast.zarr",
    "det_crps_ens4_forecast_10ens_member0": FORECAST_ROOT / "det_crps_ens4_forecast_10ens_member0" / "forecast.zarr",
    # "flow_forecast_003_ens10_50nint": FORECAST_ROOT / "flow_forecast_003_ens10_50nint_mean" / "forecast.zarr",
    # "flow_forecast_003_ens10_50nint_member0": FORECAST_ROOT / "flow_forecast_003_ens10_50nint_member0" / "forecast.zarr",
    "det_forecast_001": FORECAST_ROOT / "det_forecast_001" / "forecast.zarr",
    "det_forecast_002": FORECAST_ROOT / "det_forecast_002" / "forecast.zarr",
    "det_forecast_lonrope_fp32": (
        FORECAST_ROOT / "det_forecast_lonrope_fp32" / "forecast.zarr"
    ),
    "det_forecast_lon_circular_001_fp32": (
        FORECAST_ROOT
        / "det_forecast_lon_circular_001_fp32"
        / "forecast.zarr"
    ),
    "det_factorised_rope_forecast_001_fp32": (
        FORECAST_ROOT
        / "det_factorised_rope_forecast_001_fp32"
        / "forecast.zarr"
    ),
    "geoarches_det_rope_002_forecast": FORECAST_ROOT / "geoarches_det_rope_002_forecast" / "forecast.zarr",
}

# 1.5 degree (240 x 121) forecasts, scored on their own grid against the
# 1.5 degree truth, climatology and latitude weights below, in a single
# streaming pass over each store.
HIRES_TRUTH_DATA_PATH = DATA_ROOT / "wb2_test_same_arch_240_121_t1.zarr"
HIRES_CLIM_DATA_PATH = DATA_ROOT / "clim_data_same_arch_240_121.zarr"
HIRES_STATS_PATH = DATA_ROOT / (
    "mean_std_all_timefirst_spatial_avg_from_wb2_train_"
    "same_arch_240_121.pt"
)
HIRES_FORECAST_SOURCES: dict[str, Path] = {
    "swin_unet_1p5_d768_fp32": (
        FORECAST_ROOT
        / "same_arch_swin_unet_1p5_d768_forecast_fp32"
        / "forecast.zarr"
    ),
    "swin_unet_1p5_d1024_fp32": (
        FORECAST_ROOT
        / "same_arch_swin_unet_1p5_d1024_forecast_fp32"
        / "forecast.zarr"
    ),
}
# Init times read at once; one 240 x 121 init with 40 leads is ~0.6 GB.
HIRES_INIT_BLOCK = 4
# Keep metric temporaries small enough for CPU cache, without changing sums.
HIRES_METRIC_TARGET_BLOCK = 4
# Overlap one forecast read with metrics (~1.5 GB per selected init block).
HIRES_PREFETCH_FORECAST = True
# Day-of-year window of the 1.5 degree climatology reads (its zarr chunk)
# and how many windows stay in memory (~1.1 GB each for 82 targets).
CLIM_DOY_WINDOW = 30
CLIM_WINDOW_CACHE = 2
# Largest latitude/longitude difference accepted as the same point (deg).
COORD_ATOL = 1.0e-3

# These forecast sources are all deterministic at evaluation time.
# The flow ensemble mean and member0 are precomputed into standalone zarrs.
DEFAULT_ENSEMBLE_MODE = "mean"
DEFAULT_ENSEMBLE_MEMBER_INDEX = 0
ENSEMBLE_DIM_NAMES = ("ensemble", "member")
ENSEMBLE_EVALS_BY_SOURCE: dict[str, list[dict[str, object]]] = {}
FORECAST_INIT_HOUR_FILTERS_BY_SOURCE: dict[str, tuple[int, ...]] = {}
FORCE_RECOMPUTE_FORECAST_NAMES: set[str] = set()

# Performance knobs (do not change metric definition/results)
FORECAST_INIT_CHUNK = 366
PRELOAD_SELECTED_ARRAYS = True
TQDM_MININTERVAL = 5.0 if not sys.stderr.isatty() else 0.1

# Targets are discovered automatically from the packed forecast dataset.
TARGETS: list[tuple[str, float | None]] | None = None

SURFACE_VARS = {
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
}


def _output_tag() -> str:
    # Keep the output filenames stable for downstream plotting scripts.
    return "ensemble_variants"


OUTPUT_DIR = FORECAST_ROOT / "evaluation"
OUTPUT_METRICS_ZARR = OUTPUT_DIR / f"metrics_test_style_multi_source_{_output_tag()}.zarr"
OUTPUT_SUMMARY_CSV = OUTPUT_DIR / f"metrics_test_style_multi_source_{_output_tag()}_summary.csv"


def open_dataset_auto(path: Path) -> xr.Dataset:
    if path.suffix == ".nc":
        return xr.open_dataset(path, engine="netcdf4")
    try:
        return xr.open_zarr(path, consolidated=False)
    except Exception:
        return xr.open_zarr(path, consolidated=True)


def apply_forecast_init_hour_filter(
    source_name: str,
    ds_forecast: xr.Dataset,
) -> xr.Dataset:
    allowed_hours = FORECAST_INIT_HOUR_FILTERS_BY_SOURCE.get(source_name)
    if allowed_hours is None:
        return ds_forecast
    if "init_time" not in ds_forecast.coords:
        raise KeyError(f"Forecast source {source_name!r} has no init_time coordinate.")

    allowed = tuple(int(hour) for hour in allowed_hours)
    init_times = pd.DatetimeIndex(pd.to_datetime(ds_forecast["init_time"].values))
    keep = np.isin(init_times.hour, np.asarray(allowed, dtype=np.int16))
    if not np.any(keep):
        raise ValueError(
            f"Forecast source {source_name!r} has no init_time entries matching "
            f"allowed hours {allowed}."
        )

    filtered = ds_forecast.isel(init_time=np.flatnonzero(keep))
    print(
        f"Filtered {source_name} init_time hours to {allowed}: "
        f"{int(np.sum(keep))}/{len(init_times)} init times retained."
    )
    return filtered


def _torch_load(path: str, map_location: str = "cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def get_lat_weights_aligned(lat_coord: xr.DataArray) -> xr.DataArray:
    if not STATS_PATH.exists():
        raise FileNotFoundError(f"Stats file not found: {STATS_PATH}")

    stats = _torch_load(str(STATS_PATH), map_location="cpu")
    if "lat_weights" not in stats:
        raise KeyError(f"'lat_weights' not found in stats file: {STATS_PATH}")

    weights = torch.as_tensor(stats["lat_weights"], dtype=torch.float32).cpu().numpy().squeeze()
    if weights.ndim != 1:
        raise ValueError(f"lat_weights must be 1D, got shape {weights.shape}")
    if weights.shape[0] != lat_coord.size:
        lat_vals = np.asarray(lat_coord.values, dtype=np.float64)
        weights = np.cos(np.deg2rad(lat_vals))
        weights = np.clip(weights, 0.0, None)

    return xr.DataArray(
        weights.astype(np.float32),
        dims=(lat_coord.dims[0],),
        coords={lat_coord.dims[0]: lat_coord.values},
    )


def get_ensemble_dim(da: xr.DataArray) -> str | None:
    for dim_name in ENSEMBLE_DIM_NAMES:
        if dim_name in da.dims:
            return dim_name
    return None


def reduce_forecast_ensemble(
    da: xr.DataArray,
    ensemble_mode: str | None = None,
    ensemble_member_index: int = 0,
) -> xr.DataArray:
    ensemble_dim = get_ensemble_dim(da)
    if ensemble_dim is None:
        return da

    if ensemble_mode is None:
        ensemble_mode = DEFAULT_ENSEMBLE_MODE

    if ensemble_mode == "mean":
        return da.mean(dim=ensemble_dim, skipna=True)

    if ensemble_mode == "member":
        max_index = da.sizes[ensemble_dim] - 1
        member_index = min(max(0, ensemble_member_index), max_index)
        return da.isel({ensemble_dim: member_index})

    raise ValueError(
        f"Unsupported ensemble_mode={ensemble_mode!r}. "
        "Use 'mean' or 'member'."
    )


def _default_forecast_eval_spec(
    source_name: str,
    ds_forecast: xr.Dataset,
) -> list[dict[str, object]]:
    da = ds_forecast["truth"]
    ensemble_dim = get_ensemble_dim(da)
    if ensemble_dim is None:
        return [{
            "forecast_name": source_name,
            "mode": None,
            "member_index": 0,
        }]
    return [{
        "forecast_name": source_name,
        "mode": DEFAULT_ENSEMBLE_MODE,
        "member_index": int(DEFAULT_ENSEMBLE_MEMBER_INDEX),
    }]


def get_forecast_eval_specs(
    source_name: str,
    ds_forecast: xr.Dataset,
) -> list[dict[str, object]]:
    raw_specs = ENSEMBLE_EVALS_BY_SOURCE.get(source_name)
    if raw_specs is None:
        return _default_forecast_eval_spec(source_name, ds_forecast)

    specs: list[dict[str, object]] = []
    for raw_spec in raw_specs:
        specs.append(
            {
                "forecast_name": str(raw_spec["forecast_name"]),
                "mode": raw_spec.get("mode"),
                "member_index": int(raw_spec.get("member_index", 0)),
            }
        )
    return specs


def select_truth_var(
    ds_truth: xr.Dataset,
    var_name: str,
    level_value: float | None,
) -> xr.DataArray:
    da = select_truth_var_block(ds_truth, var_name)
    if "level" in da.dims:
        if level_value is None:
            raise ValueError(f"Variable '{var_name}' requires level_value, got None.")
        da = da.sel(level=level_value, method="nearest")
    return da


def select_truth_var_block(ds_truth: xr.Dataset, var_name: str) -> xr.DataArray:
    if "truth" not in ds_truth.data_vars:
        raise KeyError("Packed truth variable 'truth' not found in truth dataset.")

    da = ds_truth["truth"]
    if "var_name" in ds_truth.coords and "var_name" not in da.coords:
        da = da.assign_coords(var_name=ds_truth["var_name"])
    if "var_name" not in da.coords:
        raise KeyError("`var_name` coordinate not found in packed truth dataset.")

    da = da.sel(var_name=var_name)
    if "var_name" in da.dims:
        da = da.squeeze("var_name", drop=True)

    if "level" in da.dims and var_name in SURFACE_VARS:
        da = da.isel(level=0, drop=True)

    return da


def select_clim_var(
    ds_clim: xr.Dataset,
    var_name: str,
    level_value: float | None,
) -> xr.DataArray:
    da = select_clim_var_block(ds_clim, var_name)
    if "level" in da.dims:
        if level_value is None:
            raise ValueError(f"Variable '{var_name}' requires level_value, got None.")
        da = da.sel(level=level_value, method="nearest")
    return da


def select_clim_var_block(ds_clim: xr.Dataset, var_name: str) -> xr.DataArray:
    if "climatology" not in ds_clim.data_vars:
        raise KeyError("Packed climatology variable 'climatology' not found in climatology dataset.")

    da = ds_clim["climatology"]
    if "var_name" not in da.coords:
        raise KeyError("`var_name` coordinate not found in packed climatology dataset.")

    da = da.sel(var_name=var_name)
    if "var_name" in da.dims:
        da = da.squeeze("var_name", drop=True)

    if "level" in da.dims and var_name in SURFACE_VARS:
        da = da.isel(level=0, drop=True)

    return da


def select_forecast_var(
    ds_forecast: xr.Dataset,
    var_name: str,
    level_value: float | None,
    ensemble_mode: str | None = None,
    ensemble_member_index: int = 0,
) -> xr.DataArray:
    da = select_forecast_var_block(
        ds_forecast,
        var_name,
        ensemble_mode=ensemble_mode,
        ensemble_member_index=ensemble_member_index,
    )
    if "level" in da.dims:
        if level_value is None:
            raise ValueError(f"Variable '{var_name}' requires level_value, got None.")
        da = da.sel(level=level_value, method="nearest")
    return da


def _select_forecast_var_block_raw(
    ds_forecast: xr.Dataset,
    var_name: str,
) -> xr.DataArray:
    if "truth" not in ds_forecast.data_vars:
        raise KeyError("Packed forecast variable 'truth' not found in forecast dataset.")

    da = ds_forecast["truth"]
    if "var_name" in ds_forecast.coords and "var_name" not in da.coords:
        da = da.assign_coords(var_name=ds_forecast["var_name"])
    if "var_name" not in da.coords:
        raise KeyError("`var_name` coordinate not found in packed forecast dataset.")

    # Slice the current variable before any ensemble reduction to avoid
    # computing ensemble statistics for unrelated variables.
    da = da.sel(var_name=var_name)
    if "var_name" in da.dims:
        da = da.squeeze("var_name", drop=True)

    if "level" in da.dims and var_name in SURFACE_VARS:
        da = da.isel(level=0, drop=True)

    return da


def select_forecast_var_block(
    ds_forecast: xr.Dataset,
    var_name: str,
    ensemble_mode: str | None = None,
    ensemble_member_index: int = 0,
) -> xr.DataArray:
    da = _select_forecast_var_block_raw(ds_forecast, var_name)
    da = reduce_forecast_ensemble(
        da,
        ensemble_mode=ensemble_mode,
        ensemble_member_index=ensemble_member_index,
    )

    return da


def build_all_targets(ds_forecast: xr.Dataset) -> list[tuple[str, float | None]]:
    if "truth" not in ds_forecast.data_vars:
        raise KeyError("Packed forecast variable 'truth' not found in forecast dataset.")

    da = ds_forecast["truth"]
    if "var_name" in ds_forecast.coords and "var_name" not in da.coords:
        da = da.assign_coords(var_name=ds_forecast["var_name"])
    if "var_name" not in da.coords:
        raise KeyError("`var_name` coordinate not found in packed forecast dataset.")

    targets: list[tuple[str, float | None]] = []
    for raw_var_name in da["var_name"].values:
        var_name = str(raw_var_name)
        if var_name in SURFACE_VARS:
            targets.append((var_name, None))
            continue

        if "level" not in da.coords:
            targets.append((var_name, None))
            continue

        for level_value in da["level"].values:
            targets.append((var_name, float(level_value)))

    return targets


def _common_targets_across_sources(
    source_targets: dict[str, list[tuple[str, float | None]]]
) -> list[tuple[str, float | None]]:
    common: set[tuple[str, float | None]] | None = None
    for targets in source_targets.values():
        cur = set(targets)
        common = cur if common is None else (common & cur)
    return sorted(common or set(), key=lambda x: (x[0], -1 if x[1] is None else float(x[1])))


def _lat_lon_dim_names(da: xr.DataArray) -> tuple[str, str]:
    lat_name = "latitude" if "latitude" in da.dims else "lat"
    lon_name = "longitude" if "longitude" in da.dims else "lon"
    return lat_name, lon_name


def _prepare_truth_numpy(da_truth: xr.DataArray) -> np.ndarray:
    lat_name, lon_name = _lat_lon_dim_names(da_truth)
    dims = ["time"]
    if "level" in da_truth.dims:
        dims.append("level")
    dims.extend([lat_name, lon_name])
    da_truth = da_truth.transpose(*dims)
    if hasattr(da_truth.data, "chunks"):
        da_truth = da_truth.chunk({dim: -1 for dim in dims})
    if PRELOAD_SELECTED_ARRAYS:
        da_truth = da_truth.load()
    return np.asarray(da_truth.values, dtype=np.float32)


def _prepare_clim_numpy(da_clim: xr.DataArray) -> np.ndarray:
    lat_name, lon_name = _lat_lon_dim_names(da_clim)
    if "dayofyear" in da_clim.dims:
        dims: list[str] = []
        if "hour" in da_clim.dims:
            dims.append("hour")
        dims.append("dayofyear")
        if "level" in da_clim.dims:
            dims.append("level")
        dims.extend([lat_name, lon_name])
        da_clim = da_clim.transpose(*dims)
        if hasattr(da_clim.data, "chunks"):
            chunk_map = {dim: -1 for dim in dims}
            da_clim = da_clim.chunk(chunk_map)
    elif "time" in da_clim.dims:
        dims = ["time"]
        if "level" in da_clim.dims:
            dims.append("level")
        dims.extend([lat_name, lon_name])
        da_clim = da_clim.transpose(*dims)
        if hasattr(da_clim.data, "chunks"):
            da_clim = da_clim.chunk({dim: -1 for dim in dims})
    else:
        raise ValueError("Climatology must have ('dayofyear'[, 'hour']) or 'time' dimension.")

    if PRELOAD_SELECTED_ARRAYS:
        da_clim = da_clim.load()
    return np.asarray(da_clim.values, dtype=np.float32)


def _prepare_forecast_numpy(da_forecast: xr.DataArray) -> np.ndarray:
    da_forecast = _prepare_forecast_da(da_forecast)
    if PRELOAD_SELECTED_ARRAYS:
        da_forecast = da_forecast.load()
    return np.asarray(da_forecast.values, dtype=np.float32)


def _prepare_forecast_da(
    da_forecast: xr.DataArray,
    keep_ensemble: bool = False,
) -> xr.DataArray:
    lat_name, lon_name = _lat_lon_dim_names(da_forecast)
    dims = ["init_time", "lead_time"]
    ensemble_dim = get_ensemble_dim(da_forecast)
    if ensemble_dim is not None:
        if not keep_ensemble:
            raise ValueError(
                f"Ensemble dimension {ensemble_dim!r} is still present; reduce ensemble first or "
                "call _prepare_forecast_da(..., keep_ensemble=True)."
            )
        dims.append(ensemble_dim)
    if "level" in da_forecast.dims:
        dims.append("level")
    dims.extend([lat_name, lon_name])
    da_forecast = da_forecast.transpose(*dims)
    if hasattr(da_forecast.data, "chunks"):
        init_chunk = int(min(max(1, FORECAST_INIT_CHUNK), da_forecast.sizes["init_time"]))
        chunk_map = {dim: -1 for dim in dims}
        chunk_map["init_time"] = init_chunk
        da_forecast = da_forecast.chunk(chunk_map)
    return da_forecast


def _prepare_forecast_variants_for_var(
    ds_forecast: xr.Dataset,
    var_name: str,
    eval_specs: list[dict[str, object]],
) -> list[dict[str, object]]:
    da_forecast_base = _select_forecast_var_block_raw(ds_forecast, var_name)
    ensemble_dim = get_ensemble_dim(da_forecast_base)
    da_forecast_base = _prepare_forecast_da(
        da_forecast_base,
        keep_ensemble=ensemble_dim is not None,
    )

    # When a source emits multiple ensemble-derived evaluation variants,
    # materialize the selected variable block once and reuse it in memory.
    should_materialize_base = PRELOAD_SELECTED_ARRAYS or (
        ensemble_dim is not None and len(eval_specs) > 1
    )
    if should_materialize_base:
        da_forecast_base = da_forecast_base.load()

    prepared_variants: list[dict[str, object]] = []
    for eval_spec in eval_specs:
        forecast_name = str(eval_spec["forecast_name"])
        da_forecast_variant = reduce_forecast_ensemble(
            da_forecast_base,
            ensemble_mode=(
                None if eval_spec.get("mode") is None else str(eval_spec.get("mode"))
            ),
            ensemble_member_index=int(eval_spec.get("member_index", 0)),
        )
        prepared_variants.append(
            {
                "forecast_name": forecast_name,
                "forecast_np": np.asarray(da_forecast_variant.values, dtype=np.float32),
                "lead_values": da_forecast_variant["lead_time"].values,
                "ndim": da_forecast_variant.ndim,
                "latitude_size": da_forecast_variant.sizes.get("latitude", -1),
                "longitude_size": da_forecast_variant.sizes.get("longitude", -1),
            }
        )
    return prepared_variants


def _nanmean_over_space(arr: np.ndarray) -> np.ndarray:
    valid = np.isfinite(arr)
    count = valid.sum(axis=(1, 2))
    total = np.where(valid, arr, 0.0).sum(axis=(1, 2), dtype=np.float64)
    out = np.full((arr.shape[0],), np.nan, dtype=np.float64)
    np.divide(total, count, out=out, where=count > 0)
    return out.astype(np.float32, copy=False)


def _nanmean_1d(arr: np.ndarray) -> np.float32:
    valid = np.isfinite(arr)
    if not np.any(valid):
        return np.float32(np.nan)
    return np.float32(arr[valid].mean(dtype=np.float64))


def compute_rmse_and_acc_numpy(
    truth_np: np.ndarray,
    clim_np: np.ndarray,
    forecast_np: np.ndarray,
    lat_weights_np: np.ndarray,
) -> tuple[np.float32, np.float32]:
    weights_2d = lat_weights_np[:, None]

    diff_sq = (forecast_np - truth_np) ** 2
    rmse_per_time = np.sqrt(_nanmean_over_space(diff_sq * weights_2d)).astype(np.float32, copy=False)
    rmse = _nanmean_1d(rmse_per_time)

    truth_anom = truth_np - clim_np
    forecast_anom = forecast_np - clim_np
    shared_mask = np.isfinite(truth_anom) & np.isfinite(forecast_anom)
    truth_anom = np.where(shared_mask, truth_anom, np.nan)
    forecast_anom = np.where(shared_mask, forecast_anom, np.nan)

    num = _nanmean_over_space((truth_anom * forecast_anom) * weights_2d)
    truth_norm = np.sqrt(_nanmean_over_space((truth_anom**2) * weights_2d)).astype(np.float32, copy=False)
    forecast_norm = np.sqrt(_nanmean_over_space((forecast_anom**2) * weights_2d)).astype(
        np.float32,
        copy=False,
    )
    acc_per_time = num / (truth_norm * forecast_norm + 1e-12)
    acc = _nanmean_1d(acc_per_time)
    return rmse, acc


def build_alignment_plan(
    ds_truth: xr.Dataset,
    ds_clim: xr.Dataset,
    ds_forecast: xr.Dataset,
) -> list[dict[str, np.ndarray] | None]:
    truth_times = pd.DatetimeIndex(pd.to_datetime(ds_truth["time"].values))
    init_times = pd.DatetimeIndex(pd.to_datetime(ds_forecast["init_time"].values))
    lead_values = pd.to_timedelta(ds_forecast["lead_time"].values)

    clim_uses_day_hour = "dayofyear" in ds_clim.dims
    clim_uses_time = "time" in ds_clim.dims
    if not clim_uses_day_hour and not clim_uses_time:
        raise ValueError("Climatology must have ('dayofyear'[, 'hour']) or 'time' dimension.")

    hour_to_index: dict[int, int] | None = None
    clim_times: pd.DatetimeIndex | None = None
    if clim_uses_day_hour and "hour" in ds_clim.dims:
        hour_to_index = {int(hour): i for i, hour in enumerate(np.asarray(ds_clim["hour"].values))}
    elif clim_uses_time:
        clim_times = pd.DatetimeIndex(pd.to_datetime(ds_clim["time"].values))

    plans: list[dict[str, np.ndarray] | None] = []
    for lead_time_value in lead_values:
        valid_times = init_times + lead_time_value
        in_range = (valid_times >= truth_times[0]) & (valid_times <= truth_times[-1])
        if not np.any(in_range):
            plans.append(None)
            continue

        valid_times = valid_times[in_range]
        forecast_indices = np.flatnonzero(np.asarray(in_range))
        truth_indices = truth_times.get_indexer(valid_times)
        exact = truth_indices >= 0
        if not np.any(exact):
            plans.append(None)
            continue

        valid_times = valid_times[exact]
        forecast_indices = forecast_indices[exact].astype(np.int32, copy=False)
        truth_indices = truth_indices[exact].astype(np.int32, copy=False)

        plan: dict[str, np.ndarray] = {
            "forecast_indices": forecast_indices,
            "truth_indices": truth_indices,
        }
        if clim_uses_day_hour:
            plan["dayofyear_indices"] = np.asarray(valid_times.dayofyear, dtype=np.int16) - 1
            if hour_to_index is not None:
                plan["hour_indices"] = np.asarray(
                    [hour_to_index[int(hour)] for hour in valid_times.hour],
                    dtype=np.int16,
                )
        else:
            assert clim_times is not None
            plan["clim_time_indices"] = clim_times.get_indexer(valid_times, method="nearest").astype(
                np.int32, copy=False
            )
        plans.append(plan)
    return plans


def compute_metrics_by_lead_fast(
    truth_np: np.ndarray,
    clim_np: np.ndarray,
    forecast_np: np.ndarray,
    lead_alignments: list[dict[str, np.ndarray] | None],
    lat_weights_np: np.ndarray,
    lead_values: np.ndarray,
    progress_label: str | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    n_lead = int(forecast_np.shape[1])
    rmse_out = np.full((n_lead,), np.nan, dtype=np.float32)
    acc_out = np.full((n_lead,), np.nan, dtype=np.float32)

    lead_desc = "lead_time" if progress_label is None else f"lead_time | {progress_label}"
    for ilead, plan in tqdm(
        enumerate(lead_alignments),
        total=n_lead,
        desc=lead_desc,
        leave=False,
        position=1,
        mininterval=TQDM_MININTERVAL,
    ):
        if plan is None:
            continue

        forecast_slice = forecast_np[plan["forecast_indices"], ilead, :, :]
        truth_slice = truth_np[plan["truth_indices"], :, :]

        if "dayofyear_indices" in plan:
            if "hour_indices" in plan:
                clim_slice = clim_np[plan["hour_indices"], plan["dayofyear_indices"], :, :]
            else:
                clim_slice = clim_np[plan["dayofyear_indices"], :, :]
        else:
            clim_slice = clim_np[plan["clim_time_indices"], :, :]

        rmse, acc = compute_rmse_and_acc_numpy(
            truth_slice,
            clim_slice,
            forecast_slice,
            lat_weights_np,
        )
        rmse_out[ilead] = rmse
        acc_out[ilead] = acc

    coords = {"lead_time": lead_values}
    rmse_da = xr.DataArray(rmse_out, dims=("lead_time",), coords=coords, name="rmse")
    acc_da = xr.DataArray(acc_out, dims=("lead_time",), coords=coords, name="acc")
    return rmse_da, acc_da


def var_level_name(var_name: str, level: float | None) -> str:
    if level is None:
        return f"{var_name}@surface"
    if float(level).is_integer():
        return f"{var_name}@{int(level)}"
    return f"{var_name}@{level}"


def _group_targets_by_var(targets: list[tuple[str, float | None]]) -> list[tuple[str, list[float | None]]]:
    grouped: dict[str, list[float | None]] = {}
    for var_name, level_value in targets:
        grouped.setdefault(var_name, []).append(level_value)
    return list(grouped.items())


def _level_indices_from_block(
    da_block: xr.DataArray,
    level_values: list[float | None],
) -> list[tuple[float | None, int]]:
    if "level" not in da_block.dims:
        return [(None, 0)]

    levels = np.asarray(da_block["level"].values, dtype=np.float64)
    out: list[tuple[float | None, int]] = []
    for level_value in level_values:
        if level_value is None:
            raise ValueError(f"Level target is None for non-surface variable with levels={levels.tolist()}")
        idx = int(np.argmin(np.abs(levels - float(level_value))))
        out.append((level_value, idx))
    return out


def lead_to_hours(lead_values: np.ndarray) -> np.ndarray:
    arr = np.asarray(lead_values)
    if np.issubdtype(arr.dtype, np.timedelta64):
        return (arr / np.timedelta64(1, "h")).astype(np.int64)
    return np.asarray(pd.to_timedelta(arr) / np.timedelta64(1, "h"), dtype=np.int64)


def _load_existing_metrics() -> xr.Dataset | None:
    def _is_valid_existing_metrics(ds: xr.Dataset) -> bool:
        required_data_vars = {"rmse", "acc"}
        required_coords = {"forecast_name", "var_level", "lead_time"}
        if not required_data_vars.issubset(ds.data_vars):
            return False
        if not required_coords.issubset(ds.coords):
            return False
        forecast_names = [str(value) for value in ds["forecast_name"].values]
        if not forecast_names:
            return False
        return all(name and name.lower() not in {"none", "nan"} for name in forecast_names)

    def _load_existing_metrics_from_summary() -> xr.Dataset | None:
        if not OUTPUT_SUMMARY_CSV.exists():
            return None
        df = pd.read_csv(OUTPUT_SUMMARY_CSV)
        required = {"forecast_name", "var_level", "lead_time", "rmse", "acc"}
        missing = required - set(df.columns)
        if missing:
            print(f"Existing summary csv cannot be reused; missing columns: {sorted(missing)}")
            return None
        df = df[["forecast_name", "var_level", "lead_time", "rmse", "acc"]].copy()
        df["forecast_name"] = df["forecast_name"].astype(str)
        df["var_level"] = df["var_level"].astype(str)
        df["lead_time"] = pd.to_timedelta(df["lead_time"])
        df["rmse"] = pd.to_numeric(df["rmse"], errors="coerce")
        df["acc"] = pd.to_numeric(df["acc"], errors="coerce")
        df = (
            df.groupby(["forecast_name", "var_level", "lead_time"], as_index=False)[["rmse", "acc"]]
            .mean()
            .sort_values(["forecast_name", "var_level", "lead_time"])
            .reset_index(drop=True)
        )
        print(f"Reusing existing metrics from summary CSV: {OUTPUT_SUMMARY_CSV}")
        return df.set_index(["forecast_name", "var_level", "lead_time"]).to_xarray()

    if not OUTPUT_METRICS_ZARR.exists():
        return _load_existing_metrics_from_summary()

    try:
        ds_existing = xr.open_zarr(OUTPUT_METRICS_ZARR, consolidated=True)
    except Exception:
        try:
            ds_existing = xr.open_zarr(OUTPUT_METRICS_ZARR, consolidated=False)
        except Exception as exc:
            print(f"Existing metrics zarr cannot be opened, falling back to summary CSV: {exc}")
            return _load_existing_metrics_from_summary()
    try:
        ds_loaded = ds_existing.load()
    except Exception as exc:
        ds_existing.close()
        print(f"Existing metrics zarr cannot be loaded, falling back to summary CSV: {exc}")
        return _load_existing_metrics_from_summary()
    ds_existing.close()
    if not _is_valid_existing_metrics(ds_loaded):
        print("Existing metrics zarr is incomplete, falling back to summary CSV.")
        return _load_existing_metrics_from_summary()
    return ds_loaded


def _normalize_metrics_dataset_for_zarr(out_ds: xr.Dataset) -> xr.Dataset:
    out_ds = out_ds.copy()
    for coord_name in ("forecast_name", "var_level"):
        if coord_name in out_ds.coords:
            coord_values = np.asarray(
                [str(value) for value in out_ds[coord_name].values],
                dtype=str,
            )
            out_ds = out_ds.assign_coords({coord_name: coord_values})
    return out_ds


def _save_metrics_dataset(
    out_ds: xr.Dataset,
    *,
    write_zarr: bool = True,
) -> None:
    out_ds.attrs.update(
        {
            "summary_note": (
                "Existing forecast_name entries are reused when present; "
                "only missing configured forecast sources are recomputed."
            ),
        }
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_ds = _normalize_metrics_dataset_for_zarr(out_ds)
    if write_zarr:
        tmp_zarr = OUTPUT_METRICS_ZARR.with_name(OUTPUT_METRICS_ZARR.name + ".tmp")
        if tmp_zarr.exists():
            shutil.rmtree(tmp_zarr)
        out_ds.to_zarr(tmp_zarr, consolidated=True)
        if OUTPUT_METRICS_ZARR.exists():
            shutil.rmtree(OUTPUT_METRICS_ZARR)
        tmp_zarr.rename(OUTPUT_METRICS_ZARR)

    summary = out_ds.to_dataframe().reset_index()
    summary = summary.dropna(subset=["rmse", "acc"], how="all").reset_index(drop=True)
    summary["lead_time_hours"] = lead_to_hours(summary["lead_time"].to_numpy())
    summary = summary[["forecast_name", "var_level", "lead_time", "lead_time_hours", "acc", "rmse"]]
    summary.to_csv(OUTPUT_SUMMARY_CSV, index=False)

    print(summary)
    if write_zarr:
        print(f"\nSaved metrics zarr: {OUTPUT_METRICS_ZARR}")
    else:
        print(f"\nReused metrics zarr without rewriting: {OUTPUT_METRICS_ZARR}")
    print(f"Saved metrics summary CSV: {OUTPUT_SUMMARY_CSV}")


# =========================
# 1.5 degree (240 x 121) sources
# =========================
#
# The per-variable path above loads a whole variable of a source at once
# and reads the store once per variable.  A 1.5 degree forecast stores all
# variables of one (init_time, lead_time) in one 15 MB chunk, 450 GB for a
# year, so it is read once, a few init times at a time, and every target
# is evaluated from that block.  RMSE and ACC are the same per-time
# quantities as in ``compute_rmse_and_acc_numpy``, averaged over the valid
# init times of each lead.


def _packed_array(ds: xr.Dataset, name: str) -> xr.DataArray:
    r'''
    Packed variable of a dataset with its ``var_name`` coordinate.

    Parameters
    ----------
    ds : xr.Dataset
        Packed truth, climatology or forecast dataset.
    name : str
        Packed variable, ``truth`` or ``climatology``.

    Returns
    -------
    xr.DataArray
        The variable, ``var_name`` attached as a coordinate.

    Raises
    ------
    KeyError
        If the variable or the ``var_name`` coordinate is missing.

    Examples
    --------
    >>> da = _packed_array(ds_truth, "truth")  # doctest: +SKIP
    '''
    if name not in ds.data_vars:
        raise KeyError(f"Packed variable {name!r} not found in dataset.")
    da = ds[name]
    if "var_name" in ds.coords and "var_name" not in da.coords:
        da = da.assign_coords(var_name=ds["var_name"])
    if "var_name" not in da.coords:
        raise KeyError(f"`var_name` coordinate not found for {name!r}.")
    return da


def _align_spatial(
    da: xr.DataArray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    label: str,
) -> xr.DataArray:
    r'''
    Put an array on the latitude and longitude order of a reference.

    Parameters
    ----------
    da : xr.DataArray
        Array with ``latitude`` and ``longitude`` dimensions.
    latitude, longitude : np.ndarray
        Reference coordinates.
    label : str
        Name of the array in messages.

    Returns
    -------
    xr.DataArray
        ``da`` itself when its coordinates equal the reference,
        otherwise the matching points in reference order.

    Raises
    ------
    ValueError
        If a dimension is missing or a reference point has no match
        within ``COORD_ATOL``.

    Examples
    --------
    >>> clim = _align_spatial(clim, lat, lon, "climatology")
    ... # doctest: +SKIP
    '''
    for dim in ("latitude", "longitude"):
        if dim not in da.dims:
            raise ValueError(f"{label} has no {dim!r} dimension: {da.dims}")
    own_lat = np.asarray(da["latitude"].values, dtype=np.float64)
    own_lon = np.asarray(da["longitude"].values, dtype=np.float64)
    if (
        own_lat.shape == latitude.shape
        and own_lon.shape == longitude.shape
        and np.allclose(own_lat, latitude, atol=COORD_ATOL)
        and np.allclose(own_lon, longitude, atol=COORD_ATOL)
    ):
        return da
    try:
        aligned = da.sel(
            latitude=latitude, longitude=longitude,
            method="nearest", tolerance=COORD_ATOL,
        )
    except KeyError as exc:
        raise ValueError(
            f"{label} grid ({own_lon.size} x {own_lat.size}) does not "
            f"match the reference grid ({longitude.size} x "
            f"{latitude.size})."
        ) from exc
    print(f"Reordered {label} latitude/longitude to the reference grid.")
    return aligned


def _target_indices(
    da: xr.DataArray,
    targets: list[tuple[str, float | None]],
) -> tuple[np.ndarray, np.ndarray]:
    r'''
    ``var_name`` and ``level`` positions of every target in an array.

    Surface variables take level index 0, as
    ``select_truth_var_block`` does; other levels the nearest one.

    Parameters
    ----------
    da : xr.DataArray
        Packed array with ``var_name`` and ``level``.
    targets : list of tuple
        ``(var_name, level)`` pairs, level None for surface variables.

    Returns
    -------
    tuple of np.ndarray
        Variable and level indices, one per target.

    Raises
    ------
    KeyError
        If a target variable or the ``level`` dimension is missing.

    Examples
    --------
    >>> var_idx, lev_idx = _target_indices(
    ...     da, [("geopotential", 500.0)])  # doctest: +SKIP
    '''
    if "level" not in da.dims:
        raise KeyError(f"Packed array has no 'level' dimension: {da.dims}")
    names = [str(value) for value in da["var_name"].values]
    levels = np.asarray(da["level"].values, dtype=np.float64)
    var_idx: list[int] = []
    lev_idx: list[int] = []
    for var_name, level_value in targets:
        if var_name not in names:
            raise KeyError(f"Variable {var_name!r} not in {names}.")
        var_idx.append(names.index(var_name))
        if level_value is None:
            lev_idx.append(0)
        else:
            lev_idx.append(
                int(np.argmin(np.abs(levels - float(level_value))))
            )
    return (
        np.asarray(var_idx, dtype=np.intp),
        np.asarray(lev_idx, dtype=np.intp),
    )


def _select_target_fields(
    da: xr.DataArray,
    targets: list[tuple[str, float | None]],
) -> xr.DataArray:
    """Select paired variable/level indices while the array is still lazy."""
    var_idx, lev_idx = _target_indices(da, targets)
    selected = da.isel(
        var_name=xr.DataArray(var_idx, dims="target"),
        level=xr.DataArray(lev_idx, dims="target"),
    )
    dims = ["target" if dim == "var_name" else dim
            for dim in da.dims if dim != "level"]
    return selected.transpose(*dims)


def load_grid_lat_weights(
    stats_path: Path,
    latitude: np.ndarray,
) -> np.ndarray:
    r'''
    Training latitude weights of a grid, in its latitude order.

    Parameters
    ----------
    stats_path : Path
        Statistics file with ``lat_weights`` and, optionally,
        ``lat_values``.
    latitude : np.ndarray
        Latitudes of the evaluation grid.

    Returns
    -------
    np.ndarray
        Float32 weights, one per latitude.  With ``lat_values`` they
        are matched by value, otherwise taken in stored order.

    Raises
    ------
    KeyError
        If the file has no ``lat_weights``.
    ValueError
        If the sizes differ or a latitude has no stored match.

    Examples
    --------
    >>> weights = load_grid_lat_weights(HIRES_STATS_PATH,
    ...                                 lat)  # doctest: +SKIP
    '''
    stats = _torch_load(str(stats_path), map_location="cpu")
    if "lat_weights" not in stats:
        raise KeyError(f"'lat_weights' not found in {stats_path}")
    weights = torch.as_tensor(
        stats["lat_weights"], dtype=torch.float32,
    ).cpu().numpy().reshape(-1)
    latitude = np.asarray(latitude, dtype=np.float64)
    if weights.size != latitude.size:
        raise ValueError(
            f"{stats_path} has {weights.size} lat_weights for "
            f"{latitude.size} latitudes."
        )
    if "lat_values" in stats:
        stored = torch.as_tensor(
            stats["lat_values"], dtype=torch.float64,
        ).cpu().numpy().reshape(-1)
        if stored.size != weights.size:
            raise ValueError(
                f"{stats_path} has {stored.size} lat_values for "
                f"{weights.size} lat_weights."
            )
        order = np.abs(stored[None, :] - latitude[:, None]).argmin(axis=1)
        gap = float(np.max(np.abs(stored[order] - latitude)))
        if gap > COORD_ATOL:
            raise ValueError(
                f"Latitudes differ from the lat_values of {stats_path} "
                f"by up to {gap:.3g} deg."
            )
        weights = weights[order]
    return weights.astype(np.float32)


def _spatial_nanmean(arr: np.ndarray) -> np.ndarray:
    r'''
    Mean over the finite values of the last two axes, as float32.

    Examples
    --------
    >>> _spatial_nanmean(np.array([[[1.0, np.nan], [3.0, 5.0]]]))
    array([3.], dtype=float32)
    '''
    valid = np.isfinite(arr)
    count = valid.sum(axis=(-2, -1))
    total = np.sum(
        arr, axis=(-2, -1), dtype=np.float64, where=valid,
    )
    out = np.full(count.shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=out, where=count > 0)
    return out.astype(np.float32, copy=False)


def per_time_rmse_acc(
    forecast: np.ndarray,
    truth: np.ndarray,
    clim: np.ndarray,
    lat_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r'''
    Latitude-weighted RMSE and ACC of every field.

    The per-time quantities of ``compute_rmse_and_acc_numpy``, which
    then averages them over time.

    Parameters
    ----------
    forecast, truth, clim : np.ndarray
        Fields ``(..., n_lon, n_lat)``.
    lat_weights : np.ndarray
        Weights ``(n_lat,)``.

    Returns
    -------
    tuple of np.ndarray
        RMSE and ACC ``(...)``, float32.

    Examples
    --------
    >>> rmse, acc = per_time_rmse_acc(fc, truth, clim,
    ...                               weights)  # doctest: +SKIP
    '''
    weights = np.asarray(lat_weights, dtype=np.float32)
    diff_sq = (forecast - truth) ** 2
    rmse = np.sqrt(_spatial_nanmean(diff_sq * weights)).astype(
        np.float32, copy=False,
    )
    truth_anom = truth - clim
    forecast_anom = forecast - clim
    shared = np.isfinite(truth_anom) & np.isfinite(forecast_anom)
    truth_anom = np.where(shared, truth_anom, np.nan)
    forecast_anom = np.where(shared, forecast_anom, np.nan)
    num = _spatial_nanmean((truth_anom * forecast_anom) * weights)
    truth_norm = np.sqrt(_spatial_nanmean((truth_anom ** 2) * weights))
    forecast_norm = np.sqrt(
        _spatial_nanmean((forecast_anom ** 2) * weights)
    )
    acc = num / (
        truth_norm.astype(np.float32, copy=False)
        * forecast_norm.astype(np.float32, copy=False)
        + 1e-12
    )
    return rmse, acc


class MetricReference(NamedTuple):
    truth: np.ndarray
    clim: np.ndarray
    anomaly: np.ndarray
    norm: np.ndarray
    finite: np.ndarray


def _prepare_metric_reference(
    truth: np.ndarray,
    clim: np.ndarray,
    weights: np.ndarray,
) -> MetricReference:
    """Compute the forecast-independent part of ACC once per valid time."""
    anomaly = truth - clim
    norm = np.sqrt(np.mean(
        (anomaly ** 2) * weights, axis=(-2, -1), dtype=np.float64,
    ).astype(np.float32))
    finite = (
        np.isfinite(truth).all(axis=(-2, -1))
        & np.isfinite(clim).all(axis=(-2, -1))
        & np.isfinite(anomaly).all(axis=(-2, -1))
        & np.isfinite(norm)
        & np.isfinite(weights).all()
    )
    return MetricReference(truth, clim, anomaly, norm, finite)


def cached_rmse_acc(
    forecast: np.ndarray,
    reference: MetricReference,
    weights: np.ndarray,
    selected: slice = slice(None),
) -> tuple[np.ndarray, np.ndarray]:
    """Reuse reference anomalies for finite fields; retain the NaN-aware path."""
    truth, clim = reference.truth[selected], reference.clim[selected]
    if not (reference.finite[selected].all() and np.isfinite(forecast).all()):
        return per_time_rmse_acc(forecast, truth, clim, weights)
    anomaly = forecast - clim
    mse = np.mean(
        ((forecast - truth) ** 2) * weights,
        axis=(-2, -1), dtype=np.float64,
    ).astype(np.float32)
    numerator = np.mean(
        (reference.anomaly[selected] * anomaly) * weights,
        axis=(-2, -1), dtype=np.float64,
    ).astype(np.float32)
    norm = np.sqrt(np.mean(
        (anomaly ** 2) * weights, axis=(-2, -1), dtype=np.float64,
    ).astype(np.float32))
    if not (np.isfinite(mse).all() and np.isfinite(numerator).all()
            and np.isfinite(norm).all()):
        # Finite inputs can still overflow during squaring/multiplication.
        return per_time_rmse_acc(forecast, truth, clim, weights)
    denominator = reference.norm[selected] * norm + np.float32(1e-12)
    return np.sqrt(mse), numerator / denominator


class GridReference:
    r'''
    Truth, climatology and latitude weights of one evaluation grid.

    Fields are reduced to the evaluated targets when read, shape
    ``(n, n_targets, n_lon, n_lat)``.  Truth time steps stay in a cache
    trimmed by ``evict_before``; the climatology is read in day-of-year
    windows of ``CLIM_DOY_WINDOW`` days, ``CLIM_WINDOW_CACHE`` kept.
    Reference anomalies and norms are reused across init/lead pairs and
    evicted with the corresponding truth time steps.

    Parameters
    ----------
    name : str
        Grid label for messages.
    ds_truth : xr.Dataset
        Packed ``truth(time, var_name, level, longitude, latitude)``.
    ds_clim : xr.Dataset
        Packed ``climatology`` with ``var_name``, ``hour``,
        ``dayofyear``, ``level``, ``longitude`` and ``latitude``.
    lat_weights : np.ndarray
        Weights in the truth latitude order.
    targets : list of tuple
        ``(var_name, level)`` pairs evaluated.

    Attributes
    ----------
    latitude, longitude : np.ndarray
        Truth grid coordinates.
    times : pd.DatetimeIndex
        Truth times.
    weights : np.ndarray
        Float32 latitude weights.

    Raises
    ------
    ValueError
        If the climatology has no ``hour`` or ``dayofyear`` dimension,
        its grid differs, or the weights do not fit the latitudes.

    Examples
    --------
    >>> ref = GridReference("1.5 deg", ds_truth, ds_clim, weights,
    ...                     targets)  # doctest: +SKIP
    '''

    def __init__(
        self,
        name: str,
        ds_truth: xr.Dataset,
        ds_clim: xr.Dataset,
        lat_weights: np.ndarray,
        targets: list[tuple[str, float | None]],
    ) -> None:
        self.name = name
        truth = _packed_array(ds_truth, "truth")
        self.latitude = np.asarray(truth["latitude"].values, np.float64)
        self.longitude = np.asarray(truth["longitude"].values, np.float64)
        self.truth = truth.transpose(
            "time", "var_name", "level", "longitude", "latitude",
        )
        clim = _packed_array(ds_clim, "climatology")
        for dim in ("hour", "dayofyear"):
            if dim not in clim.dims:
                raise ValueError(
                    f"{name} climatology needs an {dim!r} dimension, "
                    f"has {clim.dims}."
                )
        clim = _align_spatial(
            clim, self.latitude, self.longitude, f"{name} climatology",
        )
        self.clim = clim.transpose(
            "hour", "dayofyear", "var_name", "level",
            "longitude", "latitude",
        )
        self.times = pd.DatetimeIndex(
            pd.to_datetime(self.truth["time"].values)
        )
        self.hour_to_index = {
            int(hour): index
            for index, hour in enumerate(np.asarray(self.clim["hour"].values))
        }
        self.weights = np.asarray(lat_weights, dtype=np.float32).reshape(-1)
        if self.weights.size != self.latitude.size:
            raise ValueError(
                f"{name}: {self.weights.size} latitude weights for "
                f"{self.latitude.size} latitudes."
            )
        self._truth_targets = _target_indices(self.truth, targets)
        self._clim_targets = _target_indices(self.clim, targets)
        self._selected_truth = _select_target_fields(self.truth, targets)
        self._selected_clim = _select_target_fields(self.clim, targets)
        self._truth_cache: dict[int, np.ndarray] = {}
        self._metric_cache: dict[tuple[int, int, int], MetricReference] = {}
        self._clim_windows: OrderedDict[int, np.ndarray] = OrderedDict()

    def _select_truth(self, block: np.ndarray) -> np.ndarray:
        r'''
        Targets of truth ``(n, var, level, lon, lat)``.
        '''
        var_idx, lev_idx = self._truth_targets
        return np.asarray(block, dtype=np.float32)[:, var_idx, lev_idx]

    def _select_clim(self, block: np.ndarray) -> np.ndarray:
        r'''
        Targets of climatology ``(hour, doy, var, level, lon, lat)``.
        '''
        var_idx, lev_idx = self._clim_targets
        return np.asarray(block, dtype=np.float32)[:, :, var_idx, lev_idx]

    def alignment(
        self,
        init_times: pd.DatetimeIndex,
        lead_values: np.ndarray,
    ) -> dict[str, np.ndarray]:
        r'''
        Truth and climatology positions of every valid time.

        As ``build_alignment_plan``: valid_time = init_time +
        lead_time, kept when it is a truth time exactly.

        Parameters
        ----------
        init_times : pd.DatetimeIndex
            Forecast init times.
        lead_values : np.ndarray
            Forecast lead times.

        Returns
        -------
        dict of np.ndarray
            ``truth`` (-1 where absent), ``hour`` and ``doy`` indices,
            each ``(n_init, n_lead)``.

        Raises
        ------
        ValueError
            If a valid hour is not a climatology hour.

        Examples
        --------
        >>> plan = ref.alignment(inits, leads)  # doctest: +SKIP
        '''
        leads = pd.to_timedelta(np.asarray(lead_values)).to_numpy()
        valid = init_times.to_numpy()[:, None] + leads[None, :]
        flat = pd.DatetimeIndex(valid.ravel())
        truth_idx = np.asarray(self.times.get_indexer(flat), dtype=np.intp)
        hour_idx = np.asarray(
            [self.hour_to_index.get(int(hour), -1) for hour in flat.hour],
            dtype=np.intp,
        )
        doy_idx = np.asarray(flat.dayofyear, dtype=np.intp) - 1
        if np.any((truth_idx >= 0) & (hour_idx < 0)):
            raise ValueError(
                f"{self.name}: valid hours {sorted(set(flat.hour))} are "
                f"not all climatology hours {sorted(self.hour_to_index)}."
            )
        return {
            "truth": truth_idx.reshape(valid.shape),
            "hour": hour_idx.reshape(valid.shape),
            "doy": doy_idx.reshape(valid.shape),
        }

    def prefetch(self, truth_indices: np.ndarray) -> None:
        r'''
        Read the uncached truth time steps among ``truth_indices``.

        Examples
        --------
        >>> ref.prefetch(np.array([10, 11]))  # doctest: +SKIP
        '''
        wanted = np.unique(np.asarray(truth_indices))
        missing = [
            int(index) for index in wanted
            if index >= 0 and int(index) not in self._truth_cache
        ]
        if not missing:
            return
        block = np.asarray(
            self._selected_truth.isel(time=missing).values, dtype=np.float32,
        )
        for index, field in zip(missing, block):
            self._truth_cache[index] = field

    def evict_before(self, index: int) -> None:
        r'''
        Drop cached truth time steps before ``index``.

        Examples
        --------
        >>> ref.evict_before(100)  # doctest: +SKIP
        '''
        for key in [key for key in self._truth_cache if key < index]:
            del self._truth_cache[key]
        for key in [key for key in self._metric_cache if key[0] < index]:
            del self._metric_cache[key]

    def metric_fields(self, truth_index: int, hour: int, doy: int) -> MetricReference:
        """Return cached reference fields and norms without stacking/copying."""
        key = (int(truth_index), int(hour), int(doy))
        if key not in self._metric_cache:
            if key[0] not in self._truth_cache:
                self.prefetch(np.asarray([key[0]]))
            window = key[2] // CLIM_DOY_WINDOW
            clim = self._clim_window(window)[key[1], key[2] - window * CLIM_DOY_WINDOW]
            self._metric_cache[key] = _prepare_metric_reference(
                self._truth_cache[key[0]], clim, self.weights,
            )
        return self._metric_cache[key]

    def truth_fields(self, truth_indices: np.ndarray) -> np.ndarray:
        r'''
        Truth targets at valid truth indices, ``(n, K, lon, lat)``.

        Examples
        --------
        >>> truth = ref.truth_fields(np.array([10, 11]))  # doctest: +SKIP
        '''
        indices = np.asarray(truth_indices, dtype=np.intp)
        self.prefetch(indices)
        return np.stack([self._truth_cache[int(i)] for i in indices])

    def _clim_window(self, window: int) -> np.ndarray:
        r'''
        Climatology targets of one day-of-year window, cached.
        '''
        if window in self._clim_windows:
            self._clim_windows.move_to_end(window)
            return self._clim_windows[window]
        start = window * CLIM_DOY_WINDOW
        block = self._selected_clim.isel(
            dayofyear=slice(start, start + CLIM_DOY_WINDOW),
        ).values
        self._clim_windows[window] = np.asarray(block, dtype=np.float32)
        while len(self._clim_windows) > CLIM_WINDOW_CACHE:
            self._clim_windows.popitem(last=False)
        return self._clim_windows[window]

    def clim_fields(
        self,
        hour_idx: np.ndarray,
        doy_idx: np.ndarray,
    ) -> np.ndarray:
        r'''
        Climatology targets at hour and day-of-year indices.

        Examples
        --------
        >>> clim = ref.clim_fields(np.array([0]),
        ...                        np.array([3]))  # doctest: +SKIP
        '''
        hour_idx = np.asarray(hour_idx, dtype=np.intp)
        doy_idx = np.asarray(doy_idx, dtype=np.intp)
        windows = doy_idx // CLIM_DOY_WINDOW
        out: np.ndarray | None = None
        for window in np.unique(windows):
            pick = windows == window
            block = self._clim_window(int(window))
            values = block[
                hour_idx[pick], doy_idx[pick] - int(window) * CLIM_DOY_WINDOW
            ]
            if out is None:
                out = np.empty(
                    (hour_idx.size, *values.shape[1:]), dtype=values.dtype,
                )
            out[pick] = values
        return out


def _prepare_hires_forecast(
    ds_forecast: xr.Dataset,
    native: GridReference,
) -> xr.DataArray:
    r'''
    Forecast ``(init_time, lead_time, var_name, level, lon, lat)``.

    A single-member ensemble is dropped, a larger one reduced as
    ``reduce_forecast_ensemble`` does; the grid is put in the order of
    the native truth and the init times sorted.

    Examples
    --------
    >>> da = _prepare_hires_forecast(ds_forecast, native)  # doctest: +SKIP
    '''
    da = _packed_array(ds_forecast, "truth")
    ensemble_dim = get_ensemble_dim(da)
    if ensemble_dim is not None:
        if da.sizes[ensemble_dim] == 1:
            da = da.isel({ensemble_dim: 0}, drop=True)
        else:
            da = reduce_forecast_ensemble(da)
    da = _align_spatial(da, native.latitude, native.longitude, "forecast")
    if not pd.Index(da["init_time"].values).is_monotonic_increasing:
        da = da.sortby("init_time")
    return da.transpose(
        "init_time", "lead_time", "var_name", "level",
        "longitude", "latitude",
    )


def _empty_sums(n_targets: int, n_leads: int) -> dict[str, np.ndarray]:
    r'''
    Running sums and counts of the per-time RMSE and ACC.
    '''
    return {
        "rmse_sum": np.zeros((n_targets, n_leads), dtype=np.float64),
        "rmse_count": np.zeros((n_targets, n_leads), dtype=np.int64),
        "acc_sum": np.zeros((n_targets, n_leads), dtype=np.float64),
        "acc_count": np.zeros((n_targets, n_leads), dtype=np.int64),
    }


def _accumulate(
    sums: dict[str, np.ndarray],
    lead_index: int,
    rmse: np.ndarray,
    acc: np.ndarray,
    target_slice: slice = slice(None),
) -> None:
    r'''
    Add per-time RMSE and ACC ``(n_time, n_targets)`` of one lead.
    '''
    for metric, values in (("rmse", rmse), ("acc", acc)):
        finite = np.isfinite(values)
        sums[f"{metric}_sum"][target_slice, lead_index] += np.where(
            finite, values, 0.0,
        ).sum(axis=0, dtype=np.float64)
        sums[f"{metric}_count"][target_slice, lead_index] += finite.sum(axis=0)


def _finalise(sums: dict[str, np.ndarray], metric: str) -> np.ndarray:
    r'''
    Time mean of a metric, NaN where no valid time, float32.
    '''
    total = sums[f"{metric}_sum"]
    count = sums[f"{metric}_count"]
    out = np.full(total.shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=out, where=count > 0)
    return out.astype(np.float32)


def _metrics_dataset(
    forecast_name: str,
    var_levels: list[str],
    lead_values: np.ndarray,
    rmse: np.ndarray,
    acc: np.ndarray,
) -> xr.Dataset:
    r'''
    Metrics ``(forecast_name, var_level, lead_time)`` of one name.
    '''
    dims = ("forecast_name", "var_level", "lead_time")
    coords = {
        "forecast_name": [forecast_name],
        "var_level": list(var_levels),
        "lead_time": lead_values,
    }
    return xr.Dataset(
        {"rmse": (dims, rmse[None]), "acc": (dims, acc[None])},
        coords=coords,
    )


def _read_hires_forecast_block(
    da: xr.DataArray, start: int, stop: int,
) -> np.ndarray:
    return np.asarray(da.isel(init_time=slice(start, stop)).values, dtype=np.float32)


def _iter_hires_forecast_blocks(
    da: xr.DataArray, block_size: int, prefetch: bool = True,
):
    """Keep at most one future forecast block queued while metrics run."""
    n_init = da.sizes["init_time"]
    step = max(1, int(block_size))
    if not prefetch:
        for start in range(0, n_init, step):
            stop = min(start + step, n_init)
            yield start, stop, _read_hires_forecast_block(da, start, stop)
        return
    if not n_init:
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hires-read") as pool:
        pending = pool.submit(_read_hires_forecast_block, da, 0, min(step, n_init))
        try:
            for start in range(0, n_init, step):
                stop = min(start + step, n_init)
                block = pending.result()
                if stop < n_init:
                    pending = pool.submit(
                        _read_hires_forecast_block, da, stop, min(stop + step, n_init),
                    )
                yield start, stop, block
        finally:
            pending.cancel()


def evaluate_hires_source(
    source_name: str,
    ds_forecast: xr.Dataset,
    targets: list[tuple[str, float | None]],
    native: GridReference,
    block_size: int = HIRES_INIT_BLOCK,
) -> xr.Dataset:
    r'''
    RMSE and ACC of a 1.5 degree forecast on its own grid, one pass.

    Parameters
    ----------
    source_name : str
        Key of ``HIRES_FORECAST_SOURCES``, the forecast name.
    ds_forecast : xr.Dataset
        Packed forecast on the grid of ``native``.
    targets : list of tuple
        ``(var_name, level)`` pairs evaluated.
    native : GridReference
        Truth, climatology and weights on the forecast grid.
    block_size : int, optional, default = HIRES_INIT_BLOCK
        Init times read at once.

    Returns
    -------
    xr.Dataset
        ``rmse`` and ``acc`` ``(forecast_name, var_level, lead_time)``.

    Examples
    --------
    >>> metrics = evaluate_hires_source("swin", ds_fc, targets,
    ...                                 native)  # doctest: +SKIP
    '''
    da = _prepare_hires_forecast(ds_forecast, native)
    selected_forecast = _select_target_fields(da, targets)
    init_times = pd.DatetimeIndex(pd.to_datetime(da["init_time"].values))
    lead_values = da["lead_time"].values
    plan = native.alignment(init_times, lead_values)
    n_init, n_lead = plan["truth"].shape
    sums = _empty_sums(len(targets), n_lead)
    step = max(1, int(block_size))

    blocks = _iter_hires_forecast_blocks(
        selected_forecast, step, prefetch=HIRES_PREFETCH_FORECAST,
    )
    try:
        for start, stop, block in tqdm(
            blocks, total=(n_init + step - 1) // step,
            desc=f"init_time | {source_name}",
            mininterval=TQDM_MININTERVAL,
        ):
            truth_block = plan["truth"][start:stop]
            used = truth_block[truth_block >= 0]
            if used.size:
                # Init times only grow, so earlier truth is never used again.
                native.evict_before(int(used.min()))
                native.prefetch(used)
            for lead_index in range(n_lead):
                truth_idx = truth_block[:, lead_index]
                ok = truth_idx >= 0
                if not np.any(ok):
                    continue
                valid_inits = np.flatnonzero(ok)
                rmse_batch = np.empty((len(valid_inits), len(targets)), dtype=np.float32)
                acc_batch = np.empty_like(rmse_batch)
                for output_index, init_index in enumerate(valid_inits):
                    reference = native.metric_fields(
                        truth_idx[init_index],
                        plan["hour"][start + init_index, lead_index],
                        plan["doy"][start + init_index, lead_index],
                    )
                    for first in range(0, len(targets), HIRES_METRIC_TARGET_BLOCK):
                        selected = slice(first, first + HIRES_METRIC_TARGET_BLOCK)
                        rmse, acc = cached_rmse_acc(
                            block[init_index, lead_index, selected], reference,
                            native.weights, selected,
                        )
                        rmse_batch[output_index, selected] = rmse
                        acc_batch[output_index, selected] = acc
                # Keep the original accumulation order over each block's init times.
                _accumulate(sums, lead_index, rmse_batch, acc_batch)
    finally:
        blocks.close()

    var_levels = [
        var_level_name(var_name, level_value)
        for var_name, level_value in targets
    ]
    return _metrics_dataset(
        source_name, var_levels, lead_values,
        _finalise(sums, "rmse"), _finalise(sums, "acc"),
    )


def _check_hires_paths() -> None:
    r'''
    Every 1.5 degree input exists when a 1.5 degree source is set.

    Raises
    ------
    FileNotFoundError
        If a truth, climatology, statistics or forecast path is
        missing.
    '''
    if not HIRES_FORECAST_SOURCES:
        return
    paths = {
        "1.5 degree truth data": HIRES_TRUTH_DATA_PATH,
        "1.5 degree climatology data": HIRES_CLIM_DATA_PATH,
        "1.5 degree stats file": HIRES_STATS_PATH,
        **{
            f"forecast data for {name}": path
            for name, path in HIRES_FORECAST_SOURCES.items()
        },
    }
    for label, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")


def evaluate_hires_sources(
    pending_names: set[str],
    targets: list[tuple[str, float | None]],
) -> list[xr.Dataset]:
    r'''
    Metrics of the 1.5 degree sources that are not computed yet.

    Parameters
    ----------
    pending_names : set of str
        Forecast names to compute.
    targets : list of tuple
        Targets of the 5.625 degree sources.

    Returns
    -------
    list of xr.Dataset
        One dataset per pending 1.5 degree source.

    Raises
    ------
    RuntimeError
        If a source has none of the targets.

    Examples
    --------
    >>> datasets = evaluate_hires_sources(pending,
    ...                                   targets)  # doctest: +SKIP
    '''
    sources = [
        source_name for source_name in HIRES_FORECAST_SOURCES
        if source_name in pending_names
    ]
    if not sources:
        return []
    ds_truth = open_dataset_auto(HIRES_TRUTH_DATA_PATH)
    ds_clim = open_dataset_auto(HIRES_CLIM_DATA_PATH)
    hires_weights = load_grid_lat_weights(
        HIRES_STATS_PATH,
        np.asarray(ds_truth["latitude"].values, dtype=np.float64),
    )
    out: list[xr.Dataset] = []
    for source_name in sources:
        ds_forecast = apply_forecast_init_hour_filter(
            source_name,
            open_dataset_auto(HIRES_FORECAST_SOURCES[source_name]),
        )
        available = set(build_all_targets(ds_forecast))
        source_targets = [target for target in targets if target in available]
        absent = [target for target in targets if target not in available]
        if not source_targets:
            raise RuntimeError(f"{source_name} has none of the targets.")
        if absent:
            print(f"{source_name} lacks targets {absent}.")
        print(
            f"Evaluating {source_name} on the 1.5 degree grid: "
            f"{len(source_targets)} targets, "
            f"{ds_forecast.sizes['init_time']} init times."
        )
        native = GridReference(
            "1.5 degree", ds_truth, ds_clim, hires_weights, source_targets,
        )
        out.append(evaluate_hires_source(
            source_name, ds_forecast, source_targets, native,
        ))
    return out


def _missing_source_eval_specs(source_name: str) -> list[dict[str, object]]:
    r'''
    Evaluation specs of a source whose forecast store no longer exists.

    Without the store its ensemble dimension cannot be read, so the
    names come from ``ENSEMBLE_EVALS_BY_SOURCE`` or default to the
    source name, as for the precomputed mean and member0 stores.

    Parameters
    ----------
    source_name : str
        Key of ``FORECAST_SOURCES``.

    Returns
    -------
    list of dict
        Specs with ``forecast_name``, ``mode`` and ``member_index``.

    Examples
    --------
    >>> _missing_source_eval_specs("det")[0]["forecast_name"]
    'det'
    '''
    raw_specs = ENSEMBLE_EVALS_BY_SOURCE.get(source_name)
    if raw_specs is None:
        return [{"forecast_name": source_name, "mode": None,
                 "member_index": 0}]
    return [
        {
            "forecast_name": str(raw_spec["forecast_name"]),
            "mode": raw_spec.get("mode"),
            "member_index": int(raw_spec.get("member_index", 0)),
        }
        for raw_spec in raw_specs
    ]


def main() -> None:
    if not TRUTH_DATA_PATH.exists():
        raise FileNotFoundError(f"Truth data not found: {TRUTH_DATA_PATH}")
    if not CLIM_DATA_PATH.exists():
        raise FileNotFoundError(f"Climatology data not found: {CLIM_DATA_PATH}")
    if not STATS_PATH.exists():
        raise FileNotFoundError(f"Stats file not found: {STATS_PATH}")
    # A source whose store is gone keeps its saved metrics; it fails below
    # only when it has none to reuse.
    missing_sources = [
        source_name
        for source_name, forecast_path in FORECAST_SOURCES.items()
        if not forecast_path.exists()
    ]
    _check_hires_paths()

    ds_truth = open_dataset_auto(TRUTH_DATA_PATH)
    ds_clim = open_dataset_auto(CLIM_DATA_PATH)
    forecast_datasets = {
        source_name: apply_forecast_init_hour_filter(
            source_name,
            open_dataset_auto(forecast_path),
        )
        for source_name, forecast_path in FORECAST_SOURCES.items()
        if source_name not in missing_sources
    }
    forecast_eval_specs = {
        source_name: (
            get_forecast_eval_specs(source_name, forecast_datasets[source_name])
            if source_name in forecast_datasets
            else _missing_source_eval_specs(source_name)
        )
        for source_name in FORECAST_SOURCES
    }
    forecast_name_order = [
        str(spec["forecast_name"])
        for source_name in FORECAST_SOURCES
        for spec in forecast_eval_specs[source_name]
    ]
    forecast_name_order += list(HIRES_FORECAST_SOURCES)
    existing_metrics = _load_existing_metrics()
    existing_forecast_names = set()
    if existing_metrics is not None and "forecast_name" in existing_metrics.coords:
        existing_forecast_names = {
            str(name) for name in existing_metrics["forecast_name"].values
        }
    if FORCE_RECOMPUTE_FORECAST_NAMES:
        forced_existing = existing_forecast_names & set(FORCE_RECOMPUTE_FORECAST_NAMES)
        if forced_existing:
            print(f"Forcing recomputation for: {sorted(forced_existing)}")
        existing_forecast_names -= set(FORCE_RECOMPUTE_FORECAST_NAMES)
    pending_forecast_names = set(forecast_name_order) - existing_forecast_names
    unavailable = {
        source_name: str(FORECAST_SOURCES[source_name])
        for source_name in missing_sources
        if any(
            str(spec["forecast_name"]) in pending_forecast_names
            for spec in forecast_eval_specs[source_name]
        )
    }
    if unavailable:
        raise FileNotFoundError(
            "Forecast data not found and no saved metrics to reuse: "
            + "; ".join(f"{name}={path}" for name, path in unavailable.items())
        )
    if missing_sources:
        print(
            "Forecast data not found; keeping the saved metrics of "
            f"{missing_sources} without recomputation."
        )
    if existing_forecast_names:
        reused_names = [
            name for name in forecast_name_order
            if name in existing_forecast_names
        ]
        print(f"Reusing existing metrics for: {reused_names}")
    if pending_forecast_names:
        print(f"Computing missing metrics for: {sorted(pending_forecast_names)}")
    else:
        print("All configured forecast sources already have metrics; no recomputation needed.")

    lat_name = "latitude" if "latitude" in ds_truth["truth"].dims else "lat"
    lat_weights = get_lat_weights_aligned(ds_truth["truth"][lat_name])

    source_targets = {
        source_name: build_all_targets(ds_forecast)
        for source_name, ds_forecast in forecast_datasets.items()
    }
    targets = _common_targets_across_sources(source_targets) if TARGETS is None else TARGETS
    if not targets:
        raise RuntimeError("No common targets found across forecast datasets.")
    grouped_targets = _group_targets_by_var(targets)
    target_var_levels = [
        var_level_name(var_name, level_value)
        for var_name, level_value in targets
    ]

    pending_forecast_eval_specs = {
        source_name: [
            spec for spec in specs
            if str(spec["forecast_name"]) in pending_forecast_names
        ]
        for source_name, specs in forecast_eval_specs.items()
    }
    pending_forecast_eval_specs = {
        source_name: specs
        for source_name, specs in pending_forecast_eval_specs.items()
        if specs
    }
    pending_forecast_datasets = {
        source_name: forecast_datasets[source_name]
        for source_name in pending_forecast_eval_specs
    }
    alignment_by_source = {
        source_name: build_alignment_plan(ds_truth, ds_clim, ds_forecast)
        for source_name, ds_forecast in pending_forecast_datasets.items()
    }

    rmse_by_forecast_name: dict[str, list[xr.DataArray]] = {}
    acc_by_forecast_name: dict[str, list[xr.DataArray]] = {}
    total_targets = len(targets)
    processed_targets = 0
    target_iter = tqdm(
        grouped_targets,
        total=len(grouped_targets),
        desc="variable",
        position=0,
        mininterval=TQDM_MININTERVAL,
        disable=not pending_forecast_datasets,
    )
    for var_name, level_values in target_iter:
        if not pending_forecast_datasets:
            break
        target_iter.set_postfix_str(var_name)

        da_truth_block = select_truth_var_block(ds_truth, var_name)
        da_clim_block = select_clim_var_block(ds_clim, var_name)
        local_lat_weights = np.asarray(
            lat_weights.sel({lat_weights.dims[0]: da_truth_block[lat_name]}).values,
            dtype=np.float32,
        )
        truth_block_np = _prepare_truth_numpy(da_truth_block)
        clim_block_np = _prepare_clim_numpy(da_clim_block)
        level_indices = _level_indices_from_block(da_truth_block, level_values)
        processed_target_indices = [
            processed_targets + idx for idx in range(1, len(level_indices) + 1)
        ]
        processed_targets += len(level_indices)

        for source_name, ds_forecast in pending_forecast_datasets.items():
            prepared_forecast_variants = _prepare_forecast_variants_for_var(
                ds_forecast,
                var_name,
                pending_forecast_eval_specs[source_name],
            )
            for prepared_forecast in prepared_forecast_variants:
                forecast_name = str(prepared_forecast["forecast_name"])

                if da_truth_block.sizes.get("latitude", -1) != int(prepared_forecast["latitude_size"]):
                    raise ValueError(
                        f"Latitude size mismatch for {var_name}: truth={da_truth_block.sizes.get('latitude')}, "
                        f"forecast={prepared_forecast['latitude_size']} | source={forecast_name}"
                    )
                if da_truth_block.sizes.get("longitude", -1) != int(prepared_forecast["longitude_size"]):
                    raise ValueError(
                        f"Longitude size mismatch for {var_name}: truth={da_truth_block.sizes.get('longitude')}, "
                        f"forecast={prepared_forecast['longitude_size']} | source={forecast_name}"
                    )

                forecast_block_np = np.asarray(prepared_forecast["forecast_np"], dtype=np.float32)
                lead_values_np = np.asarray(prepared_forecast["lead_values"])
                forecast_ndim = int(prepared_forecast["ndim"])

                for (level_value, level_idx), target_idx in zip(level_indices, processed_target_indices, strict=False):
                    var_level = var_level_name(var_name, level_value)

                    if da_truth_block.ndim == 4:
                        truth_np = truth_block_np[:, level_idx, :, :]
                        clim_np = (
                            clim_block_np[:, :, level_idx, :, :]
                            if "dayofyear" in da_clim_block.dims
                            else clim_block_np[:, level_idx, :, :]
                        )
                    else:
                        truth_np = truth_block_np
                        clim_np = clim_block_np

                    forecast_np = (
                        forecast_block_np[:, :, level_idx, :, :]
                        if forecast_ndim == 5
                        else forecast_block_np
                    )

                    rmse_da, acc_da = compute_metrics_by_lead_fast(
                        truth_np,
                        clim_np,
                        forecast_np,
                        alignment_by_source[source_name],
                        local_lat_weights,
                        lead_values_np,
                        progress_label=f"{forecast_name} {target_idx}/{total_targets} {var_level}",
                    )
                    rmse_by_forecast_name.setdefault(forecast_name, []).append(
                        rmse_da.expand_dims(var_level=[var_level])
                    )
                    acc_by_forecast_name.setdefault(forecast_name, []).append(
                        acc_da.expand_dims(var_level=[var_level])
                    )

    new_source_datasets: list[xr.Dataset] = []
    for forecast_name in forecast_name_order:
        source_rmse_list = rmse_by_forecast_name.get(forecast_name, [])
        source_acc_list = acc_by_forecast_name.get(forecast_name, [])
        if not source_rmse_list or not source_acc_list:
            continue
        source_rmse = xr.concat(source_rmse_list, dim="var_level").expand_dims(
            forecast_name=[forecast_name]
        )
        source_acc = xr.concat(source_acc_list, dim="var_level").expand_dims(
            forecast_name=[forecast_name]
        )
        new_source_datasets.append(
            xr.Dataset({"rmse": source_rmse, "acc": source_acc})
        )
    new_source_datasets.extend(
        evaluate_hires_sources(pending_forecast_names, targets)
    )

    combined_datasets: list[xr.Dataset] = []
    if existing_metrics is not None:
        keep_existing_names = [
            name for name in forecast_name_order
            if name in existing_forecast_names
        ]
        if keep_existing_names:
            existing_subset = existing_metrics.sel(
                forecast_name=keep_existing_names
            )
            existing_var_levels = {
                str(var_level)
                for var_level in existing_subset["var_level"].values
            }
            keep_var_levels = [
                var_level for var_level in target_var_levels
                if var_level in existing_var_levels
            ]
            if keep_var_levels:
                existing_subset = existing_subset.sel(
                    var_level=keep_var_levels
                )
            combined_datasets.append(existing_subset)
    combined_datasets.extend(new_source_datasets)

    if not combined_datasets:
        raise RuntimeError(
            "No metrics available. Check TARGETS, forecast sources, "
            "and existing metrics output."
        )

    out_ds = xr.concat(combined_datasets, dim="forecast_name")
    available_order = [
        name for name in forecast_name_order
        if name in {str(v) for v in out_ds["forecast_name"].values}
    ]
    out_ds = out_ds.sel(forecast_name=available_order)
    out_ds.attrs.update(
        {
            "method": "mymodel_test_style_acc_rmse_multi_source",
            "truth_data_path": str(TRUTH_DATA_PATH),
            "clim_data_path": str(CLIM_DATA_PATH),
            "forecast_sources": ",".join(forecast_name_order),
            "forecast_paths_repr": "; ".join(f"{name}={path}" for name, path in FORECAST_SOURCES.items()),
            "hires_forecast_paths_repr": "; ".join(
                f"{name}={path}"
                for name, path in HIRES_FORECAST_SOURCES.items()
            ),
            "hires_truth_data_path": str(HIRES_TRUTH_DATA_PATH),
            "hires_clim_data_path": str(HIRES_CLIM_DATA_PATH),
            "hires_stats_path": str(HIRES_STATS_PATH),
            "hires_evaluation": (
                "hires sources are scored on their own 1.5 degree grid "
                "against hires_truth_data_path and hires_clim_data_path."
            ),
            "default_ensemble_mode": DEFAULT_ENSEMBLE_MODE,
            "default_ensemble_member_index": int(DEFAULT_ENSEMBLE_MEMBER_INDEX),
            "ensemble_eval_specs_repr": "; ".join(
                f"{source_name}={forecast_eval_specs[source_name]!r}"
                for source_name in forecast_datasets
            ),
            "target_count": int(total_targets),
            "targets_source": "common_auto_from_packed_forecast_datasets" if TARGETS is None else "manual_override",
            "alignment": "valid_time = init_time + lead_time",
            "spatial_weighting": "training_stats_lat_weights",
            "rmse_definition": "sqrt(mean_time(mean_space_w((forecast-truth)^2)))",
            "acc_definition": "mean_time(weighted_spatial_anomaly_correlation)",
        }
    )

    if not new_source_datasets:
        print(f"Reused metrics zarr without rewriting: {OUTPUT_METRICS_ZARR}")
        print(f"Existing metrics summary CSV: {OUTPUT_SUMMARY_CSV}")
        return

    _save_metrics_dataset(
        out_ds,
        write_zarr=True,
    )


if __name__ == "__main__":
    main()
