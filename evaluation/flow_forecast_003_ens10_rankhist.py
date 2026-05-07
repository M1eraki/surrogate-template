#!/usr/bin/env python
# coding: utf-8

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from tqdm.auto import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/net/libre/camelot/chaopeng.ji/data/more_level_val_data")

TRUTH_DATA_PATH = DATA_ROOT / "wb2_test_same_arch_64_32.zarr"
RAW_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_003_ens10" / "forecast.zarr"
FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_003_ens10_ensemble_metrics" / "forecast.zarr"

TARGETS: list[tuple[str, float | None]] | None = None

SURFACE_VARS = {
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
}

FORECAST_INIT_CHUNK = 64
RNG_SEED = 0
EPS = 1e-12

SAVE_CACHE_PATH = Path(__file__).with_name("flow_forecast_003_ens10_rankhist_cache.npz")
SAVE_CSV_PATH = Path(__file__).with_name("flow_forecast_003_ens10_rankhist.csv")


def open_zarr(path: Path) -> xr.Dataset:
    try:
        return xr.open_zarr(path, consolidated=False)
    except Exception:
        return xr.open_zarr(path, consolidated=True)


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


def prepare_truth_numpy(da_truth: xr.DataArray) -> np.ndarray:
    da_truth = da_truth.transpose("time", "latitude", "longitude")
    if hasattr(da_truth.data, "chunks"):
        da_truth = da_truth.chunk({"time": -1, "latitude": -1, "longitude": -1})
    da_truth = da_truth.load()
    return np.asarray(da_truth.values, dtype=np.float32)


def latitude_cosine_weights(da: xr.DataArray) -> np.ndarray:
    lat_values = np.asarray(da["latitude"].values, dtype=np.float64)
    weights = np.cos(np.deg2rad(lat_values))
    weights = np.clip(weights, 0.0, None)
    if not np.any(weights > 0.0):
        raise ValueError("Latitude cosine weights are all zero.")
    return weights.astype(np.float64, copy=False)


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


def update_rank_counts(
    counts: np.ndarray,
    truth_chunk: np.ndarray,
    preds_chunk: np.ndarray,
    lat_weights: np.ndarray,
    rng: np.random.Generator,
) -> int:
    valid = np.isfinite(truth_chunk)
    valid &= np.all(np.isfinite(preds_chunk), axis=1)
    if not np.any(valid):
        return 0

    truth_valid = truth_chunk[valid]
    preds_valid = np.moveaxis(preds_chunk, 1, -1)[valid]
    point_weights = np.broadcast_to(
        lat_weights[None, :, None],
        truth_chunk.shape,
    )[valid].astype(np.float64, copy=False)

    less = np.sum(preds_valid < truth_valid[:, None], axis=1)
    ties = np.sum(preds_valid == truth_valid[:, None], axis=1)
    tie_offsets = np.floor(rng.random(size=ties.shape[0]) * (ties + 1)).astype(np.int64)
    ranks = 1 + less + tie_offsets

    weight_sum = float(np.sum(point_weights, dtype=np.float64))
    if weight_sum <= 0.0:
        return 0
    point_weights = point_weights / weight_sum
    counts += np.bincount(
        ranks - 1,
        weights=point_weights,
        minlength=counts.shape[0],
    ).astype(np.float64, copy=False)
    return int(ranks.shape[0])


def compute_rankhist_for_target(
    truth_np: np.ndarray,
    forecast_np: np.ndarray,
    lat_weights: np.ndarray,
    lead_values: np.ndarray,
    lead_plans: list[dict[str, np.ndarray] | None],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    nmembers = int(forecast_np.shape[2])
    nbins = nmembers + 1
    nlead = lead_values.shape[0]

    rankhist = np.full((nlead, nbins), np.nan, dtype=np.float64)
    raw_counts = np.zeros((nlead, nbins), dtype=np.float64)
    total_counts = np.zeros((nlead,), dtype=np.int64)

    lead_iter = tqdm(
        range(nlead),
        total=nlead,
        desc="lead_time",
        leave=False,
        mininterval=0.1,
    )
    for ilead in lead_iter:
        plan = lead_plans[ilead]
        if plan is None:
            continue

        init_indices = np.asarray(plan["init_indices"], dtype=np.int32)
        truth_indices = np.asarray(plan["truth_indices"], dtype=np.int32)
        counts = np.zeros((nbins,), dtype=np.float64)
        nvalid_total = 0

        for start in range(0, init_indices.shape[0], FORECAST_INIT_CHUNK):
            stop = min(start + FORECAST_INIT_CHUNK, init_indices.shape[0])
            init_chunk = init_indices[start:stop]
            truth_chunk = truth_np[truth_indices[start:stop], :, :]
            preds_chunk = forecast_np[init_chunk, ilead, :, :, :]
            nvalid_total += update_rank_counts(
                counts,
                truth_chunk,
                preds_chunk,
                lat_weights,
                rng,
            )

        raw_counts[ilead] = counts
        total_counts[ilead] = nvalid_total
        if nvalid_total > 0:
            rankhist[ilead] = counts / max(counts.sum(), EPS)

    return {
        "lead_values": lead_values,
        "rankhist": rankhist,
        "raw_counts": raw_counts,
        "total_counts": total_counts,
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
        nmembers = int(metrics["nmembers"][0])
        nbins = nmembers + 1
        normalized_rank = np.arange(nbins, dtype=np.float64) / max(nmembers, 1)
        for ilead, lead_value in enumerate(lead_values):
            for irank in range(nbins):
                rows.append(
                    {
                        "target_label": target_title(var_name, level_value),
                        "var_name": str(var_name),
                        "level": np.nan if level_value is None else float(level_value),
                        "lead_time": pd.to_timedelta(lead_value),
                        "lead_time_hours": int(lead_hours[ilead]),
                        "lead_time_days": float(lead_hours[ilead]) / 24.0,
                        "rank_bin": int(irank + 1),
                        "rank_normalized": float(normalized_rank[irank]),
                        "rankhist": float(metrics["rankhist"][ilead, irank]),
                        "raw_count": float(metrics["raw_counts"][ilead, irank]),
                        "total_count": int(metrics["total_counts"][ilead]),
                        "nmembers": nmembers,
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

    ds_truth = open_zarr(TRUTH_DATA_PATH)
    ds_forecast = open_zarr(FORECAST_PATH)
    print(f"Using rechunked forecast dataset: {FORECAST_PATH}")
    lead_plans = build_alignment_plan(ds_truth, ds_forecast)
    targets = build_all_targets(ds_forecast) if TARGETS is None else TARGETS
    if not targets:
        raise RuntimeError("No targets discovered from the flow forecast dataset.")

    rng = np.random.default_rng(RNG_SEED)
    metrics_by_target: list[dict[str, np.ndarray]] = []
    target_labels: list[str] = []

    for var_name, level_value in targets:
        label = target_title(var_name, level_value)
        print(f"Computing rank histogram for {label}")

        truth_block = select_truth_block(ds_truth, var_name, level_value)
        forecast_block = select_forecast_block_raw(ds_forecast, var_name, level_value)
        lat_weights = latitude_cosine_weights(truth_block)
        truth_np = prepare_truth_numpy(truth_block)
        lead_values = np.asarray(forecast_block["lead_time"].values)
        forecast_np = prepare_forecast_numpy(forecast_block)

        metrics = compute_rankhist_for_target(
            truth_np=truth_np,
            forecast_np=forecast_np,
            lat_weights=lat_weights,
            lead_values=lead_values,
            lead_plans=lead_plans,
            rng=rng,
        )
        metrics_by_target.append(metrics)
        target_labels.append(label)

    lead_values = metrics_by_target[0]["lead_values"]
    lead_hours = lead_to_hours(lead_values)
    nmembers = int(metrics_by_target[0]["nmembers"][0])
    nbins = nmembers + 1
    cache = {
        "target_labels": np.asarray(target_labels, dtype="<U64"),
        "target_var_names": np.asarray([str(var_name) for var_name, _ in targets], dtype="<U64"),
        "target_levels": np.asarray(
            [np.nan if level is None else float(level) for _, level in targets],
            dtype=np.float64,
        ),
        "lead_hours": lead_hours.astype(np.int64, copy=False),
        "lead_days": (lead_hours / 24.0).astype(np.float64, copy=False),
        "rank_bins": np.arange(1, nbins + 1, dtype=np.int64),
        "rank_normalized": (np.arange(nbins, dtype=np.float64) / max(nmembers, 1)).astype(
            np.float64,
            copy=False,
        ),
        "rankhist": np.stack([m["rankhist"] for m in metrics_by_target], axis=0),
        "raw_counts": np.stack([m["raw_counts"] for m in metrics_by_target], axis=0),
        "total_counts": np.stack([m["total_counts"] for m in metrics_by_target], axis=0),
        "nmembers": np.asarray([nmembers], dtype=np.int64),
    }

    np.savez_compressed(SAVE_CACHE_PATH, **cache)
    print(f"Saved cache to: {SAVE_CACHE_PATH}")

    summary = build_csv_rows(targets, metrics_by_target)
    summary.to_csv(SAVE_CSV_PATH, index=False)
    print(f"Saved summary CSV to: {SAVE_CSV_PATH}")


if __name__ == "__main__":
    main()
