#!/usr/bin/env python
# coding: utf-8

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from tqdm.auto import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/net/libre/camelot/chaopeng.ji/data/more_level_val_data")

TRUTH_DATA_PATH = DATA_ROOT / "wb2_test_same_arch_64_32.zarr"
CLIM_DATA_PATH = DATA_ROOT / "clim_data_same_arch.zarr"
STATS_PATH = DATA_ROOT / "mean_std_all_timefirst_spatial_avg.pt"

MYMODEL_FORECAST_PATH = REPO_ROOT / "data/forecasts/det_forecast_001/forecast.zarr"
FLOW_MEAN_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_003_ens10_mean/forecast.zarr"
FLOW_MEMBER0_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_003_ens10_member0/forecast.zarr"
GEOARCHES_DET_FORECAST_PATH = REPO_ROOT / "data/forecasts/geoarches_det_001_forecast/forecast.zarr"

TARGETS = [
    {"var_name": "geopotential", "level": 500.0, "label": "Z500"},
    {"var_name": "2m_temperature", "level": None, "label": "T2m"},
    {"var_name": "specific_humidity", "level": 700.0, "label": "Q700"},
    {"var_name": "10m_u_component_of_wind", "level": None, "label": "U10m"},
]

MODEL_STYLES = {
    "mymodel": {"label": "XuanJi-Det"},
    "flow_mean": {"label": "XuanJi-EnsMean"},
    "flow_member0": {"label": "XuanJi-EnsMember0"},
    "geoarches_det": {"label": "ArchWeather (Tobias template)"},
}

SURFACE_VARS = {
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
}

EPS = 1e-12

SAVE_CACHE_PATH = Path(__file__).with_name("activity_era5_cache.npz")
SAVE_CSV_PATH = Path(__file__).with_name("activity_era5.csv")


def open_zarr(path: Path | str) -> xr.Dataset:
    path = Path(path)
    try:
        return xr.open_zarr(path, consolidated=False)
    except Exception:
        return xr.open_zarr(path, consolidated=True)


def _torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def get_lat_weights_from_stats(expected_size: int) -> np.ndarray:
    stats = _torch_load(STATS_PATH)
    lat_weights = np.asarray(stats["lat_weights"], dtype=np.float64).reshape(-1)
    if lat_weights.shape[0] != expected_size:
        raise ValueError(
            f"lat_weights size mismatch: stats has {lat_weights.shape[0]}, expected {expected_size}"
        )
    return lat_weights


def target_title(var_name: str, level_value: float | None, label: str | None = None) -> str:
    if label:
        return label
    if level_value is None:
        return f"{var_name}@surface"
    if float(level_value).is_integer():
        return f"{var_name}@{int(level_value)}"
    return f"{var_name}@{level_value}"


def lead_to_hours(lead_values: np.ndarray) -> np.ndarray:
    arr = np.asarray(lead_values)
    if np.issubdtype(arr.dtype, np.timedelta64):
        return (arr / np.timedelta64(1, "h")).astype(np.int64)
    return np.asarray(pd.to_timedelta(arr) / np.timedelta64(1, "h"), dtype=np.int64)


def _lat_lon_dim_names(da: xr.DataArray) -> tuple[str, str]:
    lat_name = None
    lon_name = None
    for candidate in ("latitude", "lat"):
        if candidate in da.dims:
            lat_name = candidate
            break
    for candidate in ("longitude", "lon"):
        if candidate in da.dims:
            lon_name = candidate
            break
    if lat_name is None or lon_name is None:
        raise ValueError(f"Cannot infer latitude/longitude dims from {da.dims}")
    return lat_name, lon_name


def _rename_lat_lon_dims(da: xr.DataArray) -> xr.DataArray:
    rename_map = {}
    if "lat" in da.dims:
        rename_map["lat"] = "latitude"
    if "lon" in da.dims:
        rename_map["lon"] = "longitude"
    if rename_map:
        da = da.rename(rename_map)
    return da


def select_truth_block(ds_truth: xr.Dataset, var_name: str, level_value: float | None) -> xr.DataArray:
    da = ds_truth["truth"]
    if "var_name" in ds_truth.coords and "var_name" not in da.coords:
        da = da.assign_coords(var_name=ds_truth["var_name"])
    da = da.sel(var_name=var_name)
    if "var_name" in da.dims:
        da = da.squeeze("var_name", drop=True)
    if "level" in da.dims:
        if var_name in SURFACE_VARS:
            da = da.isel(level=0, drop=True)
        else:
            if level_value is None:
                raise ValueError(f"Variable {var_name!r} requires a pressure level.")
            da = da.sel(level=level_value, method="nearest")
    return da


def select_clim_var(ds_clim: xr.Dataset, var_name: str, level_value: float | None) -> xr.DataArray:
    da = ds_clim["climatology"]
    da = da.sel(var_name=var_name)
    if "var_name" in da.dims:
        da = da.squeeze("var_name", drop=True)
    if "level" in da.dims:
        if var_name in SURFACE_VARS:
            da = da.isel(level=0, drop=True)
        else:
            if level_value is None:
                raise ValueError(f"Variable {var_name!r} requires a pressure level.")
            da = da.sel(level=level_value, method="nearest")
    return da


def select_packed_forecast_block(ds_forecast: xr.Dataset, var_name: str, level_value: float | None) -> xr.DataArray:
    da = ds_forecast["truth"]
    if "var_name" in ds_forecast.coords and "var_name" not in da.coords:
        da = da.assign_coords(var_name=ds_forecast["var_name"])
    if "ensemble" in da.dims:
        da = da.mean("ensemble", skipna=True)
    da = da.sel(var_name=var_name)
    if "var_name" in da.dims:
        da = da.squeeze("var_name", drop=True)
    if "level" in da.dims:
        if var_name in SURFACE_VARS:
            da = da.isel(level=0, drop=True)
        else:
            if level_value is None:
                raise ValueError(f"Variable {var_name!r} requires a pressure level.")
            da = da.sel(level=level_value, method="nearest")
    return da


def select_geoarches_block(ds_geoarches: xr.Dataset, var_name: str, level_value: float | None) -> xr.DataArray:
    da = ds_geoarches[var_name]
    if "surface_level" in da.dims:
        da = da.isel(surface_level=0, drop=True)
    if "level" in da.dims:
        if level_value is None:
            raise ValueError(f"Variable {var_name!r} requires a pressure level.")
        da = da.sel(level=level_value, method="nearest")
    return da


def prepare_truth_numpy(da_truth: xr.DataArray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    da_truth = _rename_lat_lon_dims(da_truth)
    lat_name, lon_name = _lat_lon_dim_names(da_truth)
    da_truth = da_truth.transpose("time", lat_name, lon_name).load()
    return (
        np.asarray(da_truth.values, dtype=np.float32),
        np.asarray(da_truth["time"].values),
        np.asarray(da_truth[lat_name].values, dtype=np.float64),
    )


def prepare_clim_numpy(da_clim: xr.DataArray) -> np.ndarray:
    da_clim = _rename_lat_lon_dims(da_clim)
    lat_name, lon_name = _lat_lon_dim_names(da_clim)
    dims = []
    if "hour" in da_clim.dims:
        dims.append("hour")
    dims.append("dayofyear")
    dims.extend([lat_name, lon_name])
    da_clim = da_clim.transpose(*dims).load()
    return np.asarray(da_clim.values, dtype=np.float32)


def prepare_packed_forecast_numpy(da_forecast: xr.DataArray) -> np.ndarray:
    da_forecast = _rename_lat_lon_dims(da_forecast)
    lat_name, lon_name = _lat_lon_dim_names(da_forecast)
    da_forecast = da_forecast.transpose("init_time", "lead_time", lat_name, lon_name).load()
    return np.asarray(da_forecast.values, dtype=np.float32)


def build_hour_lookup(ds_clim: xr.Dataset) -> dict[int, int]:
    return {int(hour): idx for idx, hour in enumerate(np.asarray(ds_clim["hour"].values))}


def build_packed_lead_plans(
    truth_times: pd.DatetimeIndex,
    init_times: pd.DatetimeIndex,
    lead_values: np.ndarray,
    hour_lookup: dict[int, int],
) -> list[dict[str, np.ndarray] | None]:
    plans: list[dict[str, np.ndarray] | None] = []
    for lead_value in lead_values:
        valid_times = init_times + pd.to_timedelta(lead_value)
        in_range = (valid_times >= truth_times[0]) & (valid_times <= truth_times[-1])
        if not np.any(in_range):
            plans.append(None)
            continue
        valid_times = valid_times[in_range]
        init_indices = np.flatnonzero(np.asarray(in_range))
        truth_indices = truth_times.get_indexer(valid_times)
        exact = truth_indices >= 0
        if not np.any(exact):
            plans.append(None)
            continue
        valid_times = valid_times[exact]
        plans.append(
            {
                "forecast_indices": init_indices[exact].astype(np.int32, copy=False),
                "truth_indices": truth_indices[exact].astype(np.int32, copy=False),
                "dayofyear_indices": (np.asarray(valid_times.dayofyear, dtype=np.int16) - 1),
                "hour_indices": np.asarray(
                    [hour_lookup[int(hour)] for hour in valid_times.hour],
                    dtype=np.int16,
                ),
            }
        )
    return plans


def weighted_spatial_activity(
    field_slice: np.ndarray,
    clim_slice: np.ndarray,
    lat_weights: np.ndarray,
) -> np.ndarray:
    anomaly = np.asarray(field_slice, dtype=np.float32) - np.asarray(clim_slice, dtype=np.float32)
    weights = lat_weights[None, :, None]
    spatial_mean = ((anomaly.astype(np.float64) ** 2) * weights).mean(axis=(-2, -1), dtype=np.float64)
    return np.sqrt(np.clip(spatial_mean, 0.0, None))


def compute_activity_by_lead(
    forecast_np: np.ndarray,
    clim_np: np.ndarray,
    plans: list[dict[str, np.ndarray] | None],
    lat_weights: np.ndarray,
) -> np.ndarray:
    nlead = int(forecast_np.shape[1])
    out = np.full((nlead,), np.nan, dtype=np.float64)
    for ilead, plan in enumerate(plans):
        if plan is None:
            continue
        forecast_slice = forecast_np[plan["forecast_indices"], ilead, :, :]
        clim_slice = clim_np[plan["hour_indices"], plan["dayofyear_indices"], :, :]
        out[ilead] = np.nanmean(weighted_spatial_activity(forecast_slice, clim_slice, lat_weights))
    return out


def compute_truth_activity_by_lead(
    truth_np: np.ndarray,
    clim_np: np.ndarray,
    plans: list[dict[str, np.ndarray] | None],
    lat_weights: np.ndarray,
) -> np.ndarray:
    nlead = len(plans)
    out = np.full((nlead,), np.nan, dtype=np.float64)
    for ilead, plan in enumerate(plans):
        if plan is None:
            continue
        truth_slice = truth_np[plan["truth_indices"], :, :]
        clim_slice = clim_np[plan["hour_indices"], plan["dayofyear_indices"], :, :]
        out[ilead] = np.nanmean(weighted_spatial_activity(truth_slice, clim_slice, lat_weights))
    return out


def build_csv_rows(
    target_labels: list[str],
    target_var_names: list[str],
    target_levels: list[float],
    lead_hours: np.ndarray,
    model_keys: list[str],
    model_labels: list[str],
    truth_activity: np.ndarray,
    model_activity: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    lead_days = lead_hours.astype(np.float64) / 24.0

    for itarget, (target_label, var_name, level_value) in enumerate(
        zip(target_labels, target_var_names, target_levels, strict=True)
    ):
        for ilead, lead_hour in enumerate(lead_hours):
            rows.append(
                {
                    "target_label": target_label,
                    "var_name": var_name,
                    "level": np.nan if np.isnan(level_value) else level_value,
                    "lead_time_hours": int(lead_hour),
                    "lead_time_days": float(lead_days[ilead]),
                    "source_name": "truth",
                    "source_label": "Truth",
                    "activity": float(truth_activity[itarget, ilead]),
                }
            )
            for imodel, (model_key, model_label) in enumerate(zip(model_keys, model_labels, strict=True)):
                rows.append(
                    {
                        "target_label": target_label,
                        "var_name": var_name,
                        "level": np.nan if np.isnan(level_value) else level_value,
                        "lead_time_hours": int(lead_hour),
                        "lead_time_days": float(lead_days[ilead]),
                        "source_name": model_key,
                        "source_label": model_label,
                        "activity": float(model_activity[itarget, imodel, ilead]),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    for path in [
        TRUTH_DATA_PATH,
        CLIM_DATA_PATH,
        STATS_PATH,
        MYMODEL_FORECAST_PATH,
        FLOW_MEAN_FORECAST_PATH,
        FLOW_MEMBER0_FORECAST_PATH,
        GEOARCHES_DET_FORECAST_PATH,
    ]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    ds_truth = open_zarr(TRUTH_DATA_PATH)
    ds_clim = open_zarr(CLIM_DATA_PATH)
    ds_mymodel = open_zarr(MYMODEL_FORECAST_PATH)
    ds_flow_mean = open_zarr(FLOW_MEAN_FORECAST_PATH)
    ds_flow_member0 = open_zarr(FLOW_MEMBER0_FORECAST_PATH)
    ds_geoarches_det = open_zarr(GEOARCHES_DET_FORECAST_PATH)

    truth_times = pd.DatetimeIndex(pd.to_datetime(ds_truth["time"].values))
    mymodel_init_times = pd.DatetimeIndex(pd.to_datetime(ds_mymodel["init_time"].values))
    common_init_times = mymodel_init_times

    lead_values = np.asarray(ds_mymodel["lead_time"].values)
    lead_hours = lead_to_hours(lead_values)
    model_keys = list(MODEL_STYLES.keys())
    model_labels = [MODEL_STYLES[key]["label"] for key in model_keys]
    hour_lookup = build_hour_lookup(ds_clim)

    packed_plans = build_packed_lead_plans(truth_times, common_init_times, lead_values, hour_lookup)

    target_labels: list[str] = []
    target_var_names: list[str] = []
    target_levels: list[float] = []
    truth_activity_all: list[np.ndarray] = []
    model_activity_all: list[np.ndarray] = []

    for target in tqdm(TARGETS, desc="target", leave=True):
        var_name = str(target["var_name"])
        level_value = target.get("level")
        label = target.get("label")
        print(f"Computing activity for {target_title(var_name, level_value, label)}")

        truth_block = select_truth_block(ds_truth, var_name, level_value)
        truth_np, truth_time_values, truth_lat = prepare_truth_numpy(truth_block)
        lat_weights = get_lat_weights_from_stats(truth_np.shape[-2])

        clim_block = select_clim_var(ds_clim, var_name, level_value)
        clim_np = prepare_clim_numpy(clim_block)

        truth_activity = compute_truth_activity_by_lead(
            truth_np=truth_np,
            clim_np=clim_np,
            plans=packed_plans,
            lat_weights=lat_weights,
        )

        mymodel_np = prepare_packed_forecast_numpy(select_packed_forecast_block(ds_mymodel, var_name, level_value))
        flow_mean_np = prepare_packed_forecast_numpy(select_packed_forecast_block(ds_flow_mean, var_name, level_value))
        flow_member0_np = prepare_packed_forecast_numpy(
            select_packed_forecast_block(ds_flow_member0, var_name, level_value)
        )
        geoarches_det_np = prepare_packed_forecast_numpy(
            select_packed_forecast_block(ds_geoarches_det, var_name, level_value)
        )

        model_activity = np.stack(
            [
                compute_activity_by_lead(mymodel_np, clim_np, packed_plans, lat_weights),
                compute_activity_by_lead(flow_mean_np, clim_np, packed_plans, lat_weights),
                compute_activity_by_lead(flow_member0_np, clim_np, packed_plans, lat_weights),
                compute_activity_by_lead(geoarches_det_np, clim_np, packed_plans, lat_weights),
            ],
            axis=0,
        )

        target_labels.append(target_title(var_name, level_value, label))
        target_var_names.append(var_name)
        target_levels.append(np.nan if level_value is None else float(level_value))
        truth_activity_all.append(truth_activity)
        model_activity_all.append(model_activity)

    truth_activity_arr = np.stack(truth_activity_all, axis=0)
    model_activity_arr = np.stack(model_activity_all, axis=0)

    cache = {
        "target_labels": np.asarray(target_labels, dtype="<U64"),
        "target_var_names": np.asarray(target_var_names, dtype="<U64"),
        "target_levels": np.asarray(target_levels, dtype=np.float64),
        "lead_hours": lead_hours.astype(np.int64, copy=False),
        "lead_days": (lead_hours / 24.0).astype(np.float64, copy=False),
        "model_keys": np.asarray(model_keys, dtype="<U32"),
        "model_labels": np.asarray(model_labels, dtype="<U64"),
        "truth_activity": truth_activity_arr.astype(np.float64, copy=False),
        "model_activity": model_activity_arr.astype(np.float64, copy=False),
    }
    np.savez_compressed(SAVE_CACHE_PATH, **cache)

    df = build_csv_rows(
        target_labels=target_labels,
        target_var_names=target_var_names,
        target_levels=np.asarray(target_levels, dtype=np.float64),
        lead_hours=lead_hours,
        model_keys=model_keys,
        model_labels=model_labels,
        truth_activity=truth_activity_arr,
        model_activity=model_activity_arr,
    )
    df.to_csv(SAVE_CSV_PATH, index=False)

    print(f"Saved cache to: {SAVE_CACHE_PATH}")
    print(f"Saved csv to:   {SAVE_CSV_PATH}")


if __name__ == "__main__":
    main()
