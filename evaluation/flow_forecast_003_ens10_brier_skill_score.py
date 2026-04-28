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
GEOARCHES_STATS_ROOT = Path("/net/libre/camelot/chaopeng.ji/geoarches-32-64/geoarches/geoarches/stats")

TRUTH_DATA_PATH = DATA_ROOT / "wb2_test_same_arch_64_32.zarr"
RAW_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_003_ens10" / "forecast.zarr"
FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_003_ens10_ensemble_metrics" / "forecast.zarr"
QUANTILES_PATH = GEOARCHES_STATS_ROOT / "era5-quantiles-2016_2022.nc"
STATS_PATH = DATA_ROOT / "mean_std_all_timefirst_spatial_avg.pt"

TARGETS: list[tuple[str, float | None]] | None = None

SURFACE_VARS = {
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
}

FORECAST_INIT_CHUNK = 64
EPS = 1e-12

HIGH_QUANTILES = [0.99, 0.999, 0.9999]
LOW_QUANTILES = [0.01, 0.001, 0.0001]
QUANTILE_VALUES = HIGH_QUANTILES + LOW_QUANTILES
QUANTILE_LABELS = np.asarray(["99%", "99.9%", "99.99%", "1%", "0.1%", "0.01%"], dtype="<U16")
QUANTILE_SIDES = np.asarray(["high", "high", "high", "low", "low", "low"], dtype="<U8")

SAVE_CACHE_PATH = Path(__file__).with_name("flow_forecast_003_ens10_brier_skill_score_cache.npz")
SAVE_CSV_PATH = Path(__file__).with_name("flow_forecast_003_ens10_brier_skill_score.csv")


def open_zarr(path: Path) -> xr.Dataset:
    try:
        return xr.open_zarr(path, consolidated=False)
    except Exception:
        return xr.open_zarr(path, consolidated=True)


def _torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def get_lat_weights_from_stats_aligned(lat_values: np.ndarray) -> np.ndarray:
    stats = _torch_load(STATS_PATH)
    lat_weights = np.asarray(stats["lat_weights"], dtype=np.float64).reshape(-1)
    if lat_weights.shape[0] != lat_values.shape[0]:
        raise ValueError('Latitude weights length does not match target latitude length; expected %d but got %d.' % (lat_weights.shape[0], lat_values.shape[0]))
    return lat_weights


def target_title(var_name: str, level: float | None) -> str:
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


def select_truth_block(
    ds_truth: xr.Dataset,
    var_name: str,
    level_value: float | None,
) -> xr.DataArray:
    if "truth" not in ds_truth.data_vars:
        raise KeyError("Packed truth variable 'truth' not found in truth dataset.")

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
                raise ValueError(f"Variable {var_name!r} requires a level value.")
            da = da.sel(level=level_value, method="nearest")

    return da


def select_forecast_block_raw(
    ds_forecast: xr.Dataset,
    var_name: str,
    level_value: float | None,
) -> xr.DataArray:
    if "truth" not in ds_forecast.data_vars:
        raise KeyError("Packed forecast variable 'truth' not found in forecast dataset.")

    da = ds_forecast["truth"]
    if "var_name" in ds_forecast.coords and "var_name" not in da.coords:
        da = da.assign_coords(var_name=ds_forecast["var_name"])
    da = da.sel(var_name=var_name)
    if "var_name" in da.dims:
        da = da.squeeze("var_name", drop=True)

    if "level" in da.dims:
        if var_name in SURFACE_VARS:
            da = da.isel(level=0, drop=True)
        else:
            if level_value is None:
                raise ValueError(f"Variable {var_name!r} requires a level value.")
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


def prepare_truth_numpy(da_truth: xr.DataArray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    da_truth = da_truth.transpose("time", "latitude", "longitude")
    if hasattr(da_truth.data, "chunks"):
        da_truth = da_truth.chunk({"time": -1, "latitude": -1, "longitude": -1})
    da_truth = da_truth.load()
    return (
        np.asarray(da_truth.values, dtype=np.float32),
        np.asarray(da_truth["latitude"].values, dtype=np.float64),
        np.asarray(da_truth["longitude"].values, dtype=np.float64),
    )


def prepare_forecast_numpy(da_forecast: xr.DataArray) -> np.ndarray:
    da_forecast = da_forecast.transpose("init_time", "lead_time", "ensemble", "latitude", "longitude")
    if hasattr(da_forecast.data, "chunks"):
        da_forecast = da_forecast.chunk(
            {
                "init_time": -1,
                "lead_time": -1,
                "ensemble": -1,
                "latitude": -1,
                "longitude": -1,
            }
        )
    da_forecast = da_forecast.load()
    return np.asarray(da_forecast.values, dtype=np.float32)


def build_alignment_plan(
    ds_truth: xr.Dataset,
    ds_forecast: xr.Dataset,
) -> list[dict[str, np.ndarray] | None]:
    truth_times = pd.DatetimeIndex(pd.to_datetime(ds_truth["time"].values))
    init_times = pd.DatetimeIndex(pd.to_datetime(ds_forecast["init_time"].values))
    lead_values = pd.to_timedelta(ds_forecast["lead_time"].values)

    plans: list[dict[str, np.ndarray] | None] = []
    for lead_time_value in lead_values:
        valid_times = init_times + lead_time_value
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

        plans.append(
            {
                "init_indices": init_indices[exact].astype(np.int32, copy=False),
                "truth_indices": truth_indices[exact].astype(np.int32, copy=False),
            }
        )
    return plans


def weighted_mean(arr: np.ndarray, lat_weights: np.ndarray) -> np.ndarray:
    weights = lat_weights[:, None]
    return (arr * weights).mean(axis=(-2, -1), dtype=np.float64)


def load_quantile_thresholds(
    quantiles_ds: xr.Dataset,
    var_name: str,
    level_value: float | None,
    target_latitudes: np.ndarray,
    target_longitudes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if var_name not in quantiles_ds.data_vars:
        raise KeyError(f"Variable {var_name!r} not found in quantiles dataset.")

    da = quantiles_ds[var_name]
    if "level" in da.dims:
        if level_value is None:
            raise ValueError(f"Variable {var_name!r} requires a level value.")
        da = da.sel(level=level_value, method="nearest")

    da = da.interp(
        longitude=xr.DataArray(target_longitudes, dims=("longitude",)),
        latitude=xr.DataArray(target_latitudes, dims=("latitude",)),
        method="linear",
    )

    high = da.sel(quantile=HIGH_QUANTILES, method="nearest").transpose("quantile", "latitude", "longitude")
    low = da.sel(quantile=LOW_QUANTILES, method="nearest").transpose("quantile", "latitude", "longitude")
    return (
        np.asarray(high.values, dtype=np.float32),
        np.asarray(low.values, dtype=np.float32),
    )


def compute_brier_metrics_for_target(
    truth_np: np.ndarray,
    forecast_np: np.ndarray,
    lead_values: np.ndarray,
    lead_plans: list[dict[str, np.ndarray] | None],
    lat_weights: np.ndarray,
    high_thresholds: np.ndarray,
    low_thresholds: np.ndarray,
) -> dict[str, np.ndarray]:
    nmembers = int(forecast_np.shape[2])
    if nmembers < 2:
        raise ValueError(f"Expected at least 2 ensemble members, got {nmembers}.")

    nlead = lead_values.shape[0]
    nquant = len(QUANTILE_VALUES)

    brierscore = np.full((nquant, nlead), np.nan, dtype=np.float64)
    fbrierscore = np.full((nquant, nlead), np.nan, dtype=np.float64)
    brierclimscore = np.full((nquant, nlead), np.nan, dtype=np.float64)
    brierskillscore = np.full((nquant, nlead), np.nan, dtype=np.float64)
    clim_prob = np.full((nquant, nlead), np.nan, dtype=np.float64)

    valid_mask = np.asarray([plan is not None for plan in lead_plans], dtype=bool)
    if not np.any(valid_mask):
        return {
            "lead_values": lead_values,
            "brierscore": brierscore,
            "fbrierscore": fbrierscore,
            "brierclimscore": brierclimscore,
            "brierskillscore": brierskillscore,
            "clim_prob": clim_prob,
            "nmembers": np.asarray([nmembers], dtype=np.int64),
        }

    reference_init_indices = np.asarray(lead_plans[np.flatnonzero(valid_mask)[0]]["init_indices"], dtype=np.int32)
    ninit = int(reference_init_indices.shape[0])
    truth_index_matrix = np.full((ninit, nlead), -1, dtype=np.int32)
    sample_counts = np.zeros((nlead,), dtype=np.int64)

    for ilead, plan in enumerate(lead_plans):
        if plan is None:
            continue
        init_indices = np.asarray(plan["init_indices"], dtype=np.int32)
        if init_indices.shape != reference_init_indices.shape or not np.array_equal(init_indices, reference_init_indices):
            raise ValueError(
                "Expected identical init_time coverage across leads for vectorized brier skill score "
                f"computation, but lead index {ilead} differs."
            )
        truth_indices = np.asarray(plan["truth_indices"], dtype=np.int32)
        truth_index_matrix[:, ilead] = truth_indices
        sample_counts[ilead] = truth_indices.shape[0]

    bs_sum = np.zeros((nquant, nlead), dtype=np.float64)
    fbs_sum = np.zeros((nquant, nlead), dtype=np.float64)
    clim_prob_sum = np.zeros((nquant, nlead), dtype=np.float64)

    thresholds = np.concatenate([high_thresholds, low_thresholds], axis=0)
    threshold_iter = thresholds[None, None, None, :, :, :]

    init_iter = tqdm(
        range(0, ninit, FORECAST_INIT_CHUNK),
        total=(ninit + FORECAST_INIT_CHUNK - 1) // FORECAST_INIT_CHUNK,
        desc="init_time_chunk",
        leave=False,
        mininterval=0.1,
    )
    for start in init_iter:
        stop = min(start + FORECAST_INIT_CHUNK, ninit)
        init_chunk = reference_init_indices[start:stop]
        preds = forecast_np[init_chunk, :, :, :, :]
        truth_chunk = truth_np[truth_index_matrix[start:stop, :], :, :]

        high_target = truth_chunk[:, :, None, :, :] > high_thresholds[None, None, :, :, :]
        low_target = truth_chunk[:, :, None, :, :] < low_thresholds[None, None, :, :, :]
        target_event = np.concatenate([high_target, low_target], axis=2).astype(np.float32, copy=False)

        high_pred = preds[:, :, :, None, :, :] > high_thresholds[None, None, None, :, :, :]
        low_pred = preds[:, :, :, None, :, :] < low_thresholds[None, None, None, :, :, :]
        pred_event = np.concatenate([high_pred, low_pred], axis=3).astype(np.float32, copy=False)

        pred_prob = pred_event.mean(axis=2)
        bs_chunk = weighted_mean((pred_prob - target_event) ** 2, lat_weights).sum(axis=0).T
        bs_sum += bs_chunk
        weighted_prod = weighted_mean(pred_prob * (1.0 - pred_prob), lat_weights).sum(axis=0).T
        fbs_sum += bs_chunk - (weighted_prod / (nmembers - 1))
        clim_prob_sum += weighted_mean(target_event, lat_weights).sum(axis=0).T

    valid_leads = sample_counts > 0
    brierscore[:, valid_leads] = bs_sum[:, valid_leads] / sample_counts[valid_leads]
    fbrierscore[:, valid_leads] = fbs_sum[:, valid_leads] / sample_counts[valid_leads]
    clim_prob[:, valid_leads] = clim_prob_sum[:, valid_leads] / sample_counts[valid_leads]
    brierclimscore[:, valid_leads] = clim_prob[:, valid_leads] - clim_prob[:, valid_leads] ** 2
    denom = np.maximum(brierclimscore[:, valid_leads], EPS)
    brierskillscore[:, valid_leads] = 1.0 - (brierscore[:, valid_leads] / denom)
    brierskillscore[:, valid_leads] = np.where(
        brierclimscore[:, valid_leads] > EPS,
        brierskillscore[:, valid_leads],
        np.nan,
    )

    return {
        "lead_values": lead_values,
        "brierscore": brierscore,
        "fbrierscore": fbrierscore,
        "brierclimscore": brierclimscore,
        "brierskillscore": brierskillscore,
        "clim_prob": clim_prob,
        "nmembers": np.asarray([nmembers], dtype=np.int64),
    }


def build_csv_rows(
    targets: list[tuple[str, float | None]],
    metrics_by_target: list[dict[str, np.ndarray]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target, metrics in zip(targets, metrics_by_target, strict=True):
        var_name, level_value = target
        lead_values = metrics["lead_values"]
        lead_hours = lead_to_hours(lead_values)
        for qidx, quantile_value in enumerate(QUANTILE_VALUES):
            for ilead, lead_value in enumerate(lead_values):
                rows.append(
                    {
                        "target_label": target_title(var_name, level_value),
                        "var_name": str(var_name),
                        "level": np.nan if level_value is None else float(level_value),
                        "quantile": float(quantile_value),
                        "quantile_label": str(QUANTILE_LABELS[qidx]),
                        "quantile_side": str(QUANTILE_SIDES[qidx]),
                        "lead_time": pd.to_timedelta(lead_value),
                        "lead_time_hours": int(lead_hours[ilead]),
                        "lead_time_days": float(lead_hours[ilead]) / 24.0,
                        "brierscore": float(metrics["brierscore"][qidx, ilead]),
                        "fbrierscore": float(metrics["fbrierscore"][qidx, ilead]),
                        "brierclimscore": float(metrics["brierclimscore"][qidx, ilead]),
                        "brierskillscore": float(metrics["brierskillscore"][qidx, ilead]),
                        "clim_prob": float(metrics["clim_prob"][qidx, ilead]),
                        "nmembers": int(metrics["nmembers"][0]),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    if not TRUTH_DATA_PATH.exists():
        raise FileNotFoundError(f"Truth dataset not found: {TRUTH_DATA_PATH}")
    if not FORECAST_PATH.exists():
        raise FileNotFoundError(
            f"Rechunked forecast dataset not found: {FORECAST_PATH}\n"
            "Run evaluation/prepare_flow_forecast_003_ens10_ensemble_metrics_zarr.py first "
            f"to preprocess the raw ensemble forecast at: {RAW_FORECAST_PATH}"
        )
    if not QUANTILES_PATH.exists():
        raise FileNotFoundError(f"Quantiles dataset not found: {QUANTILES_PATH}")
    if not STATS_PATH.exists():
        raise FileNotFoundError(f"Stats file not found: {STATS_PATH}")

    ds_truth = open_zarr(TRUTH_DATA_PATH)
    ds_forecast = open_zarr(FORECAST_PATH)
    ds_quantiles = xr.open_dataset(QUANTILES_PATH)
    print(f"Using rechunked forecast dataset: {FORECAST_PATH}")
    lead_plans = build_alignment_plan(ds_truth, ds_forecast)
    targets = build_all_targets(ds_forecast) if TARGETS is None else TARGETS
    if not targets:
        raise RuntimeError("No targets discovered from the flow forecast dataset.")

    metrics_by_target: list[dict[str, np.ndarray]] = []
    target_labels: list[str] = []

    for var_name, level_value in targets:
        label = target_title(var_name, level_value)
        print(f"Computing brier skill score for {label}")

        truth_block = select_truth_block(ds_truth, var_name, level_value)
        forecast_block = select_forecast_block_raw(ds_forecast, var_name, level_value)
        truth_np, truth_lat, truth_lon = prepare_truth_numpy(truth_block)
        lead_values = np.asarray(forecast_block["lead_time"].values)
        forecast_np = prepare_forecast_numpy(forecast_block)
        lat_weights = get_lat_weights_from_stats_aligned(truth_lat)
        high_thresholds, low_thresholds = load_quantile_thresholds(
            ds_quantiles,
            var_name=var_name,
            level_value=level_value,
            target_latitudes=truth_lat,
            target_longitudes=truth_lon,
        )

        metrics = compute_brier_metrics_for_target(
            truth_np=truth_np,
            forecast_np=forecast_np,
            lead_values=lead_values,
            lead_plans=lead_plans,
            lat_weights=lat_weights,
            high_thresholds=high_thresholds,
            low_thresholds=low_thresholds,
        )
        metrics_by_target.append(metrics)
        target_labels.append(label)

    lead_values = metrics_by_target[0]["lead_values"]
    lead_hours = lead_to_hours(lead_values)
    cache = {
        "target_labels": np.asarray(target_labels, dtype="<U64"),
        "target_var_names": np.asarray([str(var_name) for var_name, _ in targets], dtype="<U64"),
        "target_levels": np.asarray(
            [np.nan if level is None else float(level) for _, level in targets],
            dtype=np.float64,
        ),
        "lead_hours": lead_hours.astype(np.int64, copy=False),
        "lead_days": (lead_hours / 24.0).astype(np.float64, copy=False),
        "quantile_values": np.asarray(QUANTILE_VALUES, dtype=np.float64),
        "quantile_labels": QUANTILE_LABELS,
        "quantile_sides": QUANTILE_SIDES,
        "brierscore": np.stack([m["brierscore"] for m in metrics_by_target], axis=0),
        "fbrierscore": np.stack([m["fbrierscore"] for m in metrics_by_target], axis=0),
        "brierclimscore": np.stack([m["brierclimscore"] for m in metrics_by_target], axis=0),
        "brierskillscore": np.stack([m["brierskillscore"] for m in metrics_by_target], axis=0),
        "clim_prob": np.stack([m["clim_prob"] for m in metrics_by_target], axis=0),
        "nmembers": np.asarray([int(metrics_by_target[0]["nmembers"][0])], dtype=np.int64),
    }

    np.savez_compressed(SAVE_CACHE_PATH, **cache)
    print(f"Saved cache to: {SAVE_CACHE_PATH}")

    summary = build_csv_rows(targets, metrics_by_target)
    summary.to_csv(SAVE_CSV_PATH, index=False)
    print(f"Saved summary CSV to: {SAVE_CSV_PATH}")


if __name__ == "__main__":
    main()
