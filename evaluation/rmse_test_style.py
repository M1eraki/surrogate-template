from __future__ import annotations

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
    # "flow_forecast_003_ens10": FORECAST_ROOT / "flow_forecast_003_ens10" / "forecast.zarr",
    "det_forecast_001": FORECAST_ROOT / "det_forecast_001" / "forecast.zarr",
}

# Ensemble handling for forecast output:
# - "mean": evaluate ensemble mean
# - "member": evaluate one specified member
ENSEMBLE_MODE = "mean"
ENSEMBLE_MEMBER_INDEX = 0
ENSEMBLE_DIM_NAMES = ("ensemble", "member")

# Performance knobs (do not change metric definition/results)
FORECAST_INIT_CHUNK = 366
PRELOAD_SELECTED_ARRAYS = True

# Targets are discovered automatically from the packed forecast dataset.
TARGETS: list[tuple[str, float | None]] | None = None

SURFACE_VARS = {
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
}


def _output_tag() -> str:
    if ENSEMBLE_MODE == "mean":
        return "ensemble_mean"
    if ENSEMBLE_MODE == "member":
        return f"member{ENSEMBLE_MEMBER_INDEX}"
    raise ValueError(
        f"Unsupported ENSEMBLE_MODE={ENSEMBLE_MODE!r}. "
        "Use 'mean' or 'member'."
    )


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


def optimize_selected_arrays_for_speed(
    da_truth: xr.DataArray,
    da_clim: xr.DataArray,
    da_forecast: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    if hasattr(da_forecast.data, "chunks") and "init_time" in da_forecast.sizes:
        init_chunk = int(min(max(1, FORECAST_INIT_CHUNK), da_forecast.sizes["init_time"]))
        da_forecast = da_forecast.chunk({"init_time": init_chunk, "lead_time": 1})

    if PRELOAD_SELECTED_ARRAYS:
        da_truth = da_truth.load()
        da_clim = da_clim.load()
        da_forecast = da_forecast.load()

    return da_truth, da_clim, da_forecast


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


def reduce_forecast_ensemble(da: xr.DataArray) -> xr.DataArray:
    ensemble_dim = get_ensemble_dim(da)
    if ensemble_dim is None:
        return da

    if ENSEMBLE_MODE == "mean":
        return da.mean(dim=ensemble_dim, skipna=True)

    if ENSEMBLE_MODE == "member":
        max_index = da.sizes[ensemble_dim] - 1
        member_index = min(max(0, ENSEMBLE_MEMBER_INDEX), max_index)
        return da.isel({ensemble_dim: member_index})

    raise ValueError(
        f"Unsupported ENSEMBLE_MODE={ENSEMBLE_MODE!r}. "
        "Use 'mean' or 'member'."
    )


def select_truth_var(
    ds_truth: xr.Dataset,
    var_name: str,
    level_value: float | None,
) -> xr.DataArray:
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

    if "level" in da.dims:
        if var_name in SURFACE_VARS:
            da = da.isel(level=0)
        else:
            if level_value is None:
                raise ValueError(f"Variable '{var_name}' requires level_value, got None.")
            da = da.sel(level=level_value, method="nearest")

    return da


def select_clim_var(
    ds_clim: xr.Dataset,
    var_name: str,
    level_value: float | None,
) -> xr.DataArray:
    if "climatology" not in ds_clim.data_vars:
        raise KeyError("Packed climatology variable 'climatology' not found in climatology dataset.")

    da = ds_clim["climatology"]
    if "var_name" not in da.coords:
        raise KeyError("`var_name` coordinate not found in packed climatology dataset.")

    da = da.sel(var_name=var_name)
    if "var_name" in da.dims:
        da = da.squeeze("var_name", drop=True)

    if "level" in da.dims:
        if var_name in SURFACE_VARS:
            da = da.isel(level=0)
        else:
            if level_value is None:
                raise ValueError(f"Variable '{var_name}' requires level_value, got None.")
            da = da.sel(level=level_value, method="nearest")

    return da


def select_forecast_var(
    ds_forecast: xr.Dataset,
    var_name: str,
    level_value: float | None,
) -> xr.DataArray:
    if "truth" not in ds_forecast.data_vars:
        raise KeyError("Packed forecast variable 'truth' not found in forecast dataset.")

    da = ds_forecast["truth"]
    if "var_name" in ds_forecast.coords and "var_name" not in da.coords:
        da = da.assign_coords(var_name=ds_forecast["var_name"])
    if "var_name" not in da.coords:
        raise KeyError("`var_name` coordinate not found in packed forecast dataset.")

    da = reduce_forecast_ensemble(da)
    da = da.sel(var_name=var_name)
    if "var_name" in da.dims:
        da = da.squeeze("var_name", drop=True)

    if "level" in da.dims:
        if var_name in SURFACE_VARS:
            da = da.isel(level=0)
        else:
            if level_value is None:
                raise ValueError(f"Variable '{var_name}' requires level_value, got None.")
            da = da.sel(level=level_value, method="nearest")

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


def compute_rmse_and_acc(
    da_truth: xr.DataArray,
    da_clim: xr.DataArray,
    da_forecast: xr.DataArray,
    lat_weights: xr.DataArray,
) -> tuple[np.float32, np.float32]:
    lat_name = "latitude" if "latitude" in da_truth.dims else "lat"
    lon_name = "longitude" if "longitude" in da_truth.dims else "lon"
    local_lat_weights = xr.DataArray(
        lat_weights.sel({lat_weights.dims[0]: da_truth[lat_name]}).values,
        dims=(lat_name,),
        coords={lat_name: da_truth[lat_name].values},
    )

    diff = da_forecast - da_truth
    weighted_mse_per_time = ((diff**2) * local_lat_weights).mean(dim=(lat_name, lon_name), skipna=True)
    rmse_per_time = np.sqrt(weighted_mse_per_time)
    rmse = np.float32(rmse_per_time.mean(dim="time", skipna=True).item())

    truth_anom = da_truth - da_clim
    forecast_anom = da_forecast - da_clim
    shared_mask = np.isfinite(truth_anom) & np.isfinite(forecast_anom)
    truth_anom = truth_anom.where(shared_mask)
    forecast_anom = forecast_anom.where(shared_mask)

    num = ((truth_anom * forecast_anom) * local_lat_weights).mean(dim=(lat_name, lon_name), skipna=True)
    truth_norm = ((((truth_anom**2) * local_lat_weights).mean(dim=(lat_name, lon_name), skipna=True)) ** 0.5)
    forecast_norm = ((((forecast_anom**2) * local_lat_weights).mean(dim=(lat_name, lon_name), skipna=True)) ** 0.5)
    acc_per_time = num / (truth_norm * forecast_norm + 1e-12)
    acc = np.float32(acc_per_time.mean(dim="time", skipna=True).item())
    return rmse, acc


def align_one_lead(
    da_truth: xr.DataArray,
    da_clim: xr.DataArray,
    da_forecast: xr.DataArray,
    ilead: int,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    da_forecast_lead = da_forecast.isel(lead_time=ilead)
    lead_time_value = pd.to_timedelta(da_forecast["lead_time"].values[ilead])
    init_times = pd.DatetimeIndex(pd.to_datetime(da_forecast_lead["init_time"].values))
    valid_times = init_times + lead_time_value

    truth_times = pd.DatetimeIndex(pd.to_datetime(da_truth["time"].values))
    in_range = (valid_times >= truth_times[0]) & (valid_times <= truth_times[-1])
    if not np.any(in_range):
        empty_t = da_truth.isel(time=slice(0, 0))
        empty_f = da_forecast_lead.isel(init_time=slice(0, 0)).rename(init_time="time")
        empty_c = empty_t.copy()
        return empty_f, empty_t, empty_c

    valid_times = valid_times[in_range]
    forecast_indices = np.nonzero(np.asarray(in_range))[0]
    truth_indices = truth_times.get_indexer(valid_times)
    exact = truth_indices >= 0
    if not np.any(exact):
        empty_t = da_truth.isel(time=slice(0, 0))
        empty_f = da_forecast_lead.isel(init_time=slice(0, 0)).rename(init_time="time")
        empty_c = empty_t.copy()
        return empty_f, empty_t, empty_c

    valid_times = valid_times[exact]
    forecast_indices = forecast_indices[exact]
    truth_indices = truth_indices[exact]

    da_truth_lead = da_truth.isel(time=truth_indices)
    da_forecast_lead = da_forecast_lead.isel(init_time=forecast_indices).rename(init_time="time")
    da_forecast_lead = da_forecast_lead.assign_coords(
        time=da_truth_lead["time"].values,
        latitude=da_truth_lead["latitude"].values,
        longitude=da_truth_lead["longitude"].values,
    )

    time_coord = xr.DataArray(valid_times.values, dims=("time",), coords={"time": da_truth_lead["time"].values})
    if "dayofyear" in da_clim.dims:
        indexers = {
            "dayofyear": xr.DataArray(
                np.asarray(valid_times.dayofyear, dtype=np.int64),
                dims=("time",),
                coords={"time": da_truth_lead["time"].values},
            )
        }
        if "hour" in da_clim.dims:
            indexers["hour"] = xr.DataArray(
                np.asarray(valid_times.hour, dtype=np.int64),
                dims=("time",),
                coords={"time": da_truth_lead["time"].values},
            )
        da_clim_lead = da_clim.sel(indexers, method="nearest")
    elif "time" in da_clim.dims:
        da_clim_lead = da_clim.sel(time=time_coord, method="nearest")
    else:
        raise ValueError("Climatology must have ('dayofyear'[, 'hour']) or 'time' dimension.")

    da_clim_lead = da_clim_lead.assign_coords(
        time=da_truth_lead["time"].values,
        latitude=da_truth_lead["latitude"].values,
        longitude=da_truth_lead["longitude"].values,
    )
    return da_forecast_lead, da_truth_lead, da_clim_lead


def compute_metrics_by_lead(
    da_truth: xr.DataArray,
    da_clim: xr.DataArray,
    da_forecast: xr.DataArray,
    lat_weights: xr.DataArray,
    progress_label: str | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    n_lead = int(da_forecast.sizes["lead_time"])
    rmse_out = np.full((n_lead,), np.nan, dtype=np.float32)
    acc_out = np.full((n_lead,), np.nan, dtype=np.float32)

    lead_desc = "lead_time" if progress_label is None else f"lead_time | {progress_label}"
    for ilead in tqdm(range(n_lead), total=n_lead, desc=lead_desc, leave=False, position=1):
        da_forecast_lead, da_truth_lead, da_clim_lead = align_one_lead(
            da_truth,
            da_clim,
            da_forecast,
            ilead,
        )
        if da_forecast_lead.sizes.get("time", 0) == 0:
            continue
        rmse, acc = compute_rmse_and_acc(
            da_truth_lead,
            da_clim_lead,
            da_forecast_lead,
            lat_weights,
        )
        rmse_out[ilead] = rmse
        acc_out[ilead] = acc

    coords = {"lead_time": da_forecast["lead_time"].values}
    rmse_da = xr.DataArray(rmse_out, dims=("lead_time",), coords=coords, name="rmse")
    acc_da = xr.DataArray(acc_out, dims=("lead_time",), coords=coords, name="acc")
    return rmse_da, acc_da


def var_level_name(var_name: str, level: float | None) -> str:
    if level is None:
        return f"{var_name}@surface"
    if float(level).is_integer():
        return f"{var_name}@{int(level)}"
    return f"{var_name}@{level}"


def lead_to_hours(lead_values: np.ndarray) -> np.ndarray:
    arr = np.asarray(lead_values)
    if np.issubdtype(arr.dtype, np.timedelta64):
        return (arr / np.timedelta64(1, "h")).astype(np.int64)
    return np.asarray(pd.to_timedelta(arr) / np.timedelta64(1, "h"), dtype=np.int64)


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
    lat_name = "latitude" if "latitude" in ds_truth["truth"].dims else "lat"
    lat_weights = get_lat_weights_aligned(ds_truth["truth"][lat_name])

    source_targets = {
        source_name: build_all_targets(ds_forecast)
        for source_name, ds_forecast in forecast_datasets.items()
    }
    targets = _common_targets_across_sources(source_targets) if TARGETS is None else TARGETS
    if not targets:
        raise RuntimeError("No common targets found across forecast datasets.")

    rmse_by_source: dict[str, list[xr.DataArray]] = {}
    acc_by_source: dict[str, list[xr.DataArray]] = {}
    forecast_source_order = list(forecast_datasets.keys())
    total_targets = len(targets)
    target_iter = tqdm(
        enumerate(targets, start=1),
        total=total_targets,
        desc="variable/level",
        position=0,
    )
    for itarget, (var_name, level_value) in target_iter:
        var_level = var_level_name(var_name, level_value)
        target_iter.set_postfix_str(var_level)

        da_truth = select_truth_var(ds_truth, var_name, level_value)
        da_clim = select_clim_var(ds_clim, var_name, level_value)
        for source_name, ds_forecast in forecast_datasets.items():
            da_forecast = select_forecast_var(ds_forecast, var_name, level_value)

            if da_truth.sizes.get("latitude", -1) != da_forecast.sizes.get("latitude", -1):
                raise ValueError(
                    f"Latitude size mismatch for {var_name}: truth={da_truth.sizes.get('latitude')}, "
                    f"forecast={da_forecast.sizes.get('latitude')} | source={source_name}"
                )
            if da_truth.sizes.get("longitude", -1) != da_forecast.sizes.get("longitude", -1):
                raise ValueError(
                    f"Longitude size mismatch for {var_name}: truth={da_truth.sizes.get('longitude')}, "
                    f"forecast={da_forecast.sizes.get('longitude')} | source={source_name}"
                )

            da_truth_opt, da_clim_opt, da_forecast_opt = optimize_selected_arrays_for_speed(
                da_truth,
                da_clim,
                da_forecast,
            )
            rmse_da, acc_da = compute_metrics_by_lead(
                da_truth_opt,
                da_clim_opt,
                da_forecast_opt,
                lat_weights,
                progress_label=f"{source_name} {itarget}/{total_targets} {var_level}",
            )
            rmse_by_source.setdefault(source_name, []).append(rmse_da.expand_dims(var_level=[var_level]))
            acc_by_source.setdefault(source_name, []).append(acc_da.expand_dims(var_level=[var_level]))

    rmse_source_arrays: list[xr.DataArray] = []
    acc_source_arrays: list[xr.DataArray] = []
    for source_name in forecast_source_order:
        source_rmse_list = rmse_by_source.get(source_name, [])
        source_acc_list = acc_by_source.get(source_name, [])
        if not source_rmse_list or not source_acc_list:
            continue
        source_rmse = xr.concat(source_rmse_list, dim="var_level").expand_dims(forecast_name=[source_name])
        source_acc = xr.concat(source_acc_list, dim="var_level").expand_dims(forecast_name=[source_name])
        rmse_source_arrays.append(source_rmse)
        acc_source_arrays.append(source_acc)

    if not rmse_source_arrays:
        raise RuntimeError("No metrics computed. Check TARGETS and forecast sources.")

    rmse_all = xr.concat(rmse_source_arrays, dim="forecast_name")
    acc_all = xr.concat(acc_source_arrays, dim="forecast_name")
    out_ds = xr.Dataset({"rmse": rmse_all, "acc": acc_all})
    out_ds.attrs.update(
        {
            "method": "mymodel_test_style_acc_rmse_multi_source",
            "truth_data_path": str(TRUTH_DATA_PATH),
            "clim_data_path": str(CLIM_DATA_PATH),
            "forecast_sources": ",".join(forecast_source_order),
            "forecast_paths_repr": "; ".join(f"{name}={path}" for name, path in FORECAST_SOURCES.items()),
            "ensemble_mode": ENSEMBLE_MODE,
            "ensemble_member_index": int(ENSEMBLE_MEMBER_INDEX),
            "target_count": int(total_targets),
            "targets_source": "common_auto_from_packed_forecast_datasets" if TARGETS is None else "manual_override",
            "alignment": "valid_time = init_time + lead_time",
            "spatial_weighting": "training_stats_lat_weights",
            "rmse_definition": "sqrt(mean_time(mean_space_w((forecast-truth)^2)))",
            "acc_definition": "mean_time(weighted_spatial_anomaly_correlation)",
        }
    )

    if OUTPUT_METRICS_ZARR.exists():
        import shutil

        shutil.rmtree(OUTPUT_METRICS_ZARR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_ds.to_zarr(OUTPUT_METRICS_ZARR, consolidated=True)

    summary = out_ds.to_dataframe().reset_index()
    summary = summary.dropna(subset=["rmse", "acc"], how="all").reset_index(drop=True)
    summary["lead_time_hours"] = lead_to_hours(summary["lead_time"].to_numpy())
    summary = summary[["forecast_name", "var_level", "lead_time", "lead_time_hours", "acc", "rmse"]]
    summary.to_csv(OUTPUT_SUMMARY_CSV, index=False)

    print(summary)
    print(f"\nSaved metrics zarr: {OUTPUT_METRICS_ZARR}")
    print(f"Saved metrics summary CSV: {OUTPUT_SUMMARY_CSV}")


if __name__ == "__main__":
    main()
