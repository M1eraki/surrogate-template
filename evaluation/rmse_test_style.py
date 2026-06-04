from __future__ import annotations

import sys
import shutil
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
    # "flow_forecast_003_ens10_50nint": FORECAST_ROOT / "flow_forecast_003_ens10_50nint_mean" / "forecast.zarr",
    # "flow_forecast_003_ens10_50nint_member0": FORECAST_ROOT / "flow_forecast_003_ens10_50nint_member0" / "forecast.zarr",
    "det_forecast_001": FORECAST_ROOT / "det_forecast_001" / "forecast.zarr",
    "det_forecast_002": FORECAST_ROOT / "det_forecast_002" / "forecast.zarr",
}

# These forecast sources are all deterministic at evaluation time.
# The flow ensemble mean and member0 are precomputed into standalone zarrs.
DEFAULT_ENSEMBLE_MODE = "mean"
DEFAULT_ENSEMBLE_MEMBER_INDEX = 0
ENSEMBLE_DIM_NAMES = ("ensemble", "member")
ENSEMBLE_EVALS_BY_SOURCE: dict[str, list[dict[str, object]]] = {}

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


def main() -> None:
    if not TRUTH_DATA_PATH.exists():
        raise FileNotFoundError(f"Truth data not found: {TRUTH_DATA_PATH}")
    if not CLIM_DATA_PATH.exists():
        raise FileNotFoundError(f"Climatology data not found: {CLIM_DATA_PATH}")
    if not STATS_PATH.exists():
        raise FileNotFoundError(f"Stats file not found: {STATS_PATH}")
    for source_name, forecast_path in FORECAST_SOURCES.items():
        if not forecast_path.exists():
            raise FileNotFoundError(f"Forecast data not found for {source_name}: {forecast_path}")

    ds_truth = open_dataset_auto(TRUTH_DATA_PATH)
    ds_clim = open_dataset_auto(CLIM_DATA_PATH)
    forecast_datasets = {
        source_name: open_dataset_auto(forecast_path)
        for source_name, forecast_path in FORECAST_SOURCES.items()
    }
    forecast_eval_specs = {
        source_name: get_forecast_eval_specs(source_name, ds_forecast)
        for source_name, ds_forecast in forecast_datasets.items()
    }
    forecast_name_order = [
        str(spec["forecast_name"])
        for source_name in forecast_datasets
        for spec in forecast_eval_specs[source_name]
    ]
    existing_metrics = _load_existing_metrics()
    existing_forecast_names = set()
    if existing_metrics is not None and "forecast_name" in existing_metrics.coords:
        existing_forecast_names = {
            str(name) for name in existing_metrics["forecast_name"].values
        }
    pending_forecast_names = set(forecast_name_order) - existing_forecast_names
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
