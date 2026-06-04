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
STATS_PATH = DATA_ROOT / "mean_std_all_timefirst_spatial_avg.pt"
RAW_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_003_ens10" / "forecast.zarr"
MEAN_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_003_ens10_mean" / "forecast.zarr"
FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_003_ens10_ensemble_metrics" / "forecast.zarr"
NEMB512_RAW_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_nemb512_ens10_seed1" / "forecast.zarr"
NEMB512_MEAN_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_nemb512_ens10_seed1_mean" / "forecast.zarr"
NEMB512_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_nemb512_ens10_seed1_ensemble_metrics" / "forecast.zarr"

FORECAST_SOURCES = (
    {
        "key": "flow_forecast_003_ens10",
        "label": "Flow 003 ens10",
        "raw_path": RAW_FORECAST_PATH,
        "mean_path": MEAN_FORECAST_PATH,
        "forecast_path": FORECAST_PATH,
        "prepare_hint": (
            "Run evaluation/prepare_flow_forecast_003_ens10_ensemble_metrics_zarr.py "
            f"first to preprocess the raw ensemble forecast at: {RAW_FORECAST_PATH}"
        ),
    },
    {
        "key": "flow_forecast_nemb512_ens10_seed1",
        "label": "nemb512 ens10 seed1",
        "raw_path": NEMB512_RAW_FORECAST_PATH,
        "mean_path": NEMB512_MEAN_FORECAST_PATH,
        "forecast_path": NEMB512_FORECAST_PATH,
        "prepare_hint": (
            "Prepare the nemb512 ensemble metrics zarr first from the raw "
            f"ensemble forecast at: {NEMB512_RAW_FORECAST_PATH}"
        ),
    },
)

TARGETS: list[tuple[str, float | None]] | None = None

SURFACE_VARS = {
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
}

FORECAST_INIT_CHUNK = 64
EPS = 1e-12

SAVE_CACHE_PATH = Path(__file__).with_name("flow_forecast_003_ens10_ensemble_metrics_cache.npz")
SAVE_CSV_PATH = Path(__file__).with_name("flow_forecast_003_ens10_ensemble_metrics.csv")


def open_zarr(path: Path) -> xr.Dataset:
    try:
        return xr.open_zarr(path, consolidated=False)
    except Exception:
        return xr.open_zarr(path, consolidated=True)


def compute_lat_weights_weatherbench(latitude_resolution: int) -> np.ndarray:
    latitudes = np.linspace(-90.0, 90.0, latitude_resolution, dtype=np.float64)
    points = np.deg2rad(latitudes)
    bounds = np.concatenate(
        [
            np.asarray([-np.pi / 2], dtype=np.float64),
            (points[:-1] + points[1:]) / 2.0,
            np.asarray([np.pi / 2], dtype=np.float64),
        ]
    )
    upper = bounds[1:]
    lower = bounds[:-1]
    weights = np.sin(upper) - np.sin(lower)
    weights = weights / np.mean(weights)
    return weights.astype(np.float64, copy=False)


def _torch_load(path: str, map_location: str = "cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def get_lat_weights_from_stats_aligned(lat_values: np.ndarray) -> np.ndarray:
    if not STATS_PATH.exists():
        raise FileNotFoundError(f"Stats file not found: {STATS_PATH}")

    stats = _torch_load(str(STATS_PATH), map_location="cpu")
    if "lat_weights" not in stats:
        raise KeyError(f"'lat_weights' not found in stats file: {STATS_PATH}")

    weights = torch.as_tensor(stats["lat_weights"], dtype=torch.float32).cpu().numpy().squeeze()
    if weights.ndim != 1:
        raise ValueError(f"lat_weights must be 1D, got shape {weights.shape}")
    if weights.shape[0] != lat_values.shape[0]:
        raise ValueError(f"Latitude weights length does not match target latitude length; expected {weights.shape[0]} but got {lat_values.shape[0]}")
    return weights.astype(np.float64, copy=False)


def target_title(var_name: str, level: float | None) -> str:
    level = level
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


def prepare_truth_numpy(da_truth: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    da_truth = da_truth.transpose("time", "latitude", "longitude")
    if hasattr(da_truth.data, "chunks"):
        da_truth = da_truth.chunk({"time": -1, "latitude": -1, "longitude": -1})
    da_truth = da_truth.load()
    return (
        np.asarray(da_truth.values, dtype=np.float32),
        np.asarray(da_truth["latitude"].values, dtype=np.float64),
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


def prepare_deterministic_forecast_numpy(da_forecast: xr.DataArray) -> np.ndarray:
    da_forecast = da_forecast.transpose("init_time", "lead_time", "latitude", "longitude")
    if hasattr(da_forecast.data, "chunks"):
        da_forecast = da_forecast.chunk(
            {
                "init_time": -1,
                "lead_time": -1,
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


def pairwise_dispersion_all_leads(preds: np.ndarray, lat_weights: np.ndarray) -> np.ndarray:
    nmembers = preds.shape[2]
    sorted_preds = np.sort(preds, axis=2)
    coeffs = (2.0 * np.arange(1, nmembers + 1, dtype=np.float64) - nmembers - 1.0).reshape(
        1, 1, nmembers, 1, 1
    )
    dispersion_field = 2.0 * np.sum(sorted_preds * coeffs, axis=2, dtype=np.float64) / float(nmembers * nmembers)
    return weighted_mean(dispersion_field, lat_weights)


def compute_metrics_for_target(
    truth_np: np.ndarray,
    mean_forecast_np: np.ndarray,
    forecast_np: np.ndarray,
    lead_values: np.ndarray,
    lead_plans: list[dict[str, np.ndarray] | None],
    lat_weights: np.ndarray,
) -> dict[str, np.ndarray]:
    nmembers = int(forecast_np.shape[2])
    if nmembers < 2:
        raise ValueError(f"Expected at least 2 ensemble members, got {nmembers}.")

    nlead = lead_values.shape[0]
    rmse = np.full((nlead,), np.nan, dtype=np.float64)
    spread = np.full((nlead,), np.nan, dtype=np.float64)
    spread_skill_ratio = np.full((nlead,), np.nan, dtype=np.float64)
    crps = np.full((nlead,), np.nan, dtype=np.float64)

    valid_mask = np.asarray([plan is not None for plan in lead_plans], dtype=bool)
    if not np.any(valid_mask):
        return {
            "lead_values": lead_values,
            "ensemble_mean_rmse": rmse,
            "ensemble_spread": spread,
            "spread_skill_ratio": spread_skill_ratio,
            "crps": crps,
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
                "Expected identical init_time coverage across leads for vectorized ensemble metrics "
                f"computation, but lead index {ilead} differs."
            )
        truth_indices = np.asarray(plan["truth_indices"], dtype=np.int32)
        truth_index_matrix[:, ilead] = truth_indices
        sample_counts[ilead] = truth_indices.shape[0]

    mse_sum = np.zeros((nlead,), dtype=np.float64)
    rmse_sum = np.zeros((nlead,), dtype=np.float64)
    var_sum = np.zeros((nlead,), dtype=np.float64)
    spread_sum = np.zeros((nlead,), dtype=np.float64)
    mae_sum = np.zeros((nlead,), dtype=np.float64)
    dispersion_sum = np.zeros((nlead,), dtype=np.float64)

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
        mean_preds = mean_forecast_np[init_chunk, :, :, :]
        preds = forecast_np[init_chunk, :, :, :, :]
        truth_chunk = truth_np[truth_index_matrix[start:stop, :], :, :]

        mse_per_sample = weighted_mean((mean_preds - truth_chunk) ** 2, lat_weights)
        mse_sum += mse_per_sample.sum(axis=0)
        # Match evaluation/rmse_test_style.py:
        # compute per-sample spatial RMSE first, then average over init samples.
        rmse_sum += np.sqrt(np.maximum(mse_per_sample, 0.0)).sum(axis=0)

        member_var = np.var(preds, axis=2, ddof=1)
        spatial_var_mean = weighted_mean(member_var, lat_weights)
        var_sum += spatial_var_mean.sum(axis=0)
        # Match the plotted spread definition:
        # average over samples of the per-sample spatially weighted ensemble std.
        spread_sum += np.sqrt(np.maximum(spatial_var_mean, 0.0)).sum(axis=0)

        mae_member = weighted_mean(np.abs(preds - truth_chunk[:, :, None, :, :]), lat_weights)
        mae_sum += mae_member.mean(axis=2).sum(axis=0)

        dispersion_sum += pairwise_dispersion_all_leads(preds, lat_weights).sum(axis=0)

    valid_leads = sample_counts > 0
    mse = np.zeros((nlead,), dtype=np.float64)
    var = np.zeros((nlead,), dtype=np.float64)
    mse[valid_leads] = mse_sum[valid_leads] / sample_counts[valid_leads]
    var[valid_leads] = var_sum[valid_leads] / sample_counts[valid_leads]

    rmse[valid_leads] = rmse_sum[valid_leads] / sample_counts[valid_leads]
    spread[valid_leads] = spread_sum[valid_leads] / sample_counts[valid_leads]
    spread_skill_ratio[valid_leads] = spread[valid_leads] / np.maximum(rmse[valid_leads], EPS)
    crps[valid_leads] = (mae_sum[valid_leads] - 0.5 * dispersion_sum[valid_leads]) / sample_counts[valid_leads]

    return {
        "lead_values": lead_values,
        "ensemble_mean_rmse": rmse,
        "ensemble_spread": spread,
        "spread_skill_ratio": spread_skill_ratio,
        "crps": crps,
        "nmembers": np.asarray([nmembers], dtype=np.int64),
    }


def build_csv_rows(
    targets: list[tuple[str, float | None]],
    metrics_by_target: list[dict[str, np.ndarray]],
    *,
    source_key: str,
    source_label: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target, metrics in zip(targets, metrics_by_target, strict=True):
        var_name, level_value = target
        lead_values = metrics["lead_values"]
        lead_hours = lead_to_hours(lead_values)
        for ilead, lead_value in enumerate(lead_values):
            rows.append(
                {
                    "source_key": source_key,
                    "source_label": source_label,
                    "target_label": target_title(var_name, level_value),
                    "var_name": str(var_name),
                    "level": np.nan if level_value is None else float(level_value),
                    "lead_time": pd.to_timedelta(lead_value),
                    "lead_time_hours": int(lead_hours[ilead]),
                    "lead_time_days": float(lead_hours[ilead]) / 24.0,
                    "ensemble_mean_rmse": float(metrics["ensemble_mean_rmse"][ilead]),
                    "ensemble_spread": float(metrics["ensemble_spread"][ilead]),
                    "spread_skill_ratio": float(metrics["spread_skill_ratio"][ilead]),
                    "crps": float(metrics["crps"][ilead]),
                    "nmembers": int(metrics["nmembers"][0]),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    if not TRUTH_DATA_PATH.exists():
        raise FileNotFoundError(f"Truth dataset not found: {TRUTH_DATA_PATH}")
    if not STATS_PATH.exists():
        raise FileNotFoundError(f"Stats file not found: {STATS_PATH}")
    for source in FORECAST_SOURCES:
        mean_path = Path(source["mean_path"])
        forecast_path = Path(source["forecast_path"])
        if not mean_path.exists():
            raise FileNotFoundError(
                "Deterministic ensemble-mean forecast dataset not found: "
                f"{mean_path}"
            )
        if not forecast_path.exists():
            raise FileNotFoundError(
                f"Rechunked forecast dataset not found: {forecast_path}\n"
                f"{source['prepare_hint']}"
            )

    ds_truth = open_zarr(TRUTH_DATA_PATH)
    targets: list[tuple[str, float | None]] | None = TARGETS
    source_metrics: list[list[dict[str, np.ndarray]]] = []
    source_keys: list[str] = []
    source_labels: list[str] = []
    csv_frames: list[pd.DataFrame] = []
    lead_hours_reference: np.ndarray | None = None
    target_labels: list[str] | None = None

    for source in FORECAST_SOURCES:
        source_key = str(source["key"])
        source_label = str(source["label"])
        mean_path = Path(source["mean_path"])
        forecast_path = Path(source["forecast_path"])
        print(f"Using rechunked forecast dataset for {source_label}: {forecast_path}")

        ds_forecast_mean = open_zarr(mean_path)
        ds_forecast = open_zarr(forecast_path)
        lead_plans = build_alignment_plan(ds_truth, ds_forecast_mean)
        if targets is None:
            targets = build_all_targets(ds_forecast)
        if not targets:
            raise RuntimeError("No targets discovered from the flow forecast dataset.")

        metrics_by_target: list[dict[str, np.ndarray]] = []
        curr_target_labels: list[str] = []

        for var_name, level_value in targets:
            label = target_title(var_name, level_value)
            print(f"Computing ensemble metrics for {source_label} | {label}")

            truth_block = select_truth_block(ds_truth, var_name, level_value)
            forecast_mean_block = select_forecast_block_raw(
                ds_forecast_mean,
                var_name,
                level_value,
            )
            forecast_block = select_forecast_block_raw(
                ds_forecast,
                var_name,
                level_value,
            )
            truth_np, truth_lat = prepare_truth_numpy(truth_block)
            lead_values = np.asarray(forecast_block["lead_time"].values)
            mean_forecast_np = prepare_deterministic_forecast_numpy(
                forecast_mean_block
            )
            forecast_np = prepare_forecast_numpy(forecast_block)
            lat_weights = get_lat_weights_from_stats_aligned(truth_lat)

            metrics = compute_metrics_for_target(
                truth_np=truth_np,
                mean_forecast_np=mean_forecast_np,
                forecast_np=forecast_np,
                lead_values=lead_values,
                lead_plans=lead_plans,
                lat_weights=lat_weights,
            )
            metrics_by_target.append(metrics)
            curr_target_labels.append(label)

        source_lead_hours = lead_to_hours(metrics_by_target[0]["lead_values"])
        if lead_hours_reference is None:
            lead_hours_reference = source_lead_hours
            target_labels = curr_target_labels
        elif not np.array_equal(lead_hours_reference, source_lead_hours):
            raise ValueError(
                f"Lead times for {source_label} differ from the first source."
            )

        source_metrics.append(metrics_by_target)
        source_keys.append(source_key)
        source_labels.append(source_label)
        csv_frames.append(
            build_csv_rows(
                targets,
                metrics_by_target,
                source_key=source_key,
                source_label=source_label,
            )
        )

    assert targets is not None
    assert target_labels is not None
    assert lead_hours_reference is not None
    lead_hours = lead_hours_reference
    cache = {
        "target_labels": np.asarray(target_labels, dtype="<U64"),
        "target_var_names": np.asarray([str(var_name) for var_name, _ in targets], dtype="<U64"),
        "target_levels": np.asarray(
            [np.nan if level is None else float(level) for _, level in targets],
            dtype=np.float64,
        ),
        "lead_hours": lead_hours.astype(np.int64, copy=False),
        "lead_days": (lead_hours / 24.0).astype(np.float64, copy=False),
        "source_keys": np.asarray(source_keys, dtype="<U64"),
        "source_labels": np.asarray(source_labels, dtype="<U64"),
        "ensemble_mean_rmse": np.stack(
            [
                np.stack([m["ensemble_mean_rmse"] for m in metrics_by_target], axis=0)
                for metrics_by_target in source_metrics
            ],
            axis=0,
        ),
        "ensemble_spread": np.stack(
            [
                np.stack([m["ensemble_spread"] for m in metrics_by_target], axis=0)
                for metrics_by_target in source_metrics
            ],
            axis=0,
        ),
        "spread_skill_ratio": np.stack(
            [
                np.stack([m["spread_skill_ratio"] for m in metrics_by_target], axis=0)
                for metrics_by_target in source_metrics
            ],
            axis=0,
        ),
        "crps": np.stack(
            [
                np.stack([m["crps"] for m in metrics_by_target], axis=0)
                for metrics_by_target in source_metrics
            ],
            axis=0,
        ),
        "nmembers": np.asarray(
            [
                int(metrics_by_target[0]["nmembers"][0])
                for metrics_by_target in source_metrics
            ],
            dtype=np.int64,
        ),
    }

    np.savez_compressed(SAVE_CACHE_PATH, **cache)
    print(f"Saved cache to: {SAVE_CACHE_PATH}")

    summary = pd.concat(csv_frames, ignore_index=True)
    summary.to_csv(SAVE_CSV_PATH, index=False)
    print(f"Saved summary CSV to: {SAVE_CSV_PATH}")


if __name__ == "__main__":
    main()
