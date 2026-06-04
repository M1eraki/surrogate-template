#!/usr/bin/env python
# coding: utf-8

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg", force=True)

from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
import numpy as np
try:
    import pyshtools as pysh
except Exception as exc:  # pragma: no cover - environment dependent
    pysh = None
    PYSH_IMPORT_ERROR = exc
else:
    PYSH_IMPORT_ERROR = None

from spatial_power_spectrum import (
    LEAD_HOURS,
    TARGETS,
    _load_forecast_numpy,
    _load_truth_numpy,
    assert_matching_coord,
    ds_flow_mean,
    ds_flow_member0,
    ds_geoarches_det,
    ds_geoarches,
    ds_mymodel,
    ds_truth,
    geoarches_local_lead_indices,
    lead_plans,
    mymodel_local_lead_indices,
    select_geoarches_block,
    select_mymodel_block,
    select_packed_forecast_block,
    select_truth_block,
    target_title,
    lead_title,
    open_zarr,
    selected_geoarches_leads,
    selected_mymodel_leads,
)


SAVE_PATH = Path(__file__).with_name("spectral_fidelity_era5.png")
SAVE_RAW_POWER_PATH = Path(__file__).with_name("spectral_fidelity_era5_raw_power.png")
SAVE_CACHE_PATH = Path(__file__).with_name("spectral_fidelity_era5_cache.npz")
FLOW_NEMB512_SEED1_MEAN_FORECAST_PATH = (
    Path(__file__).resolve().parents[1]
    / "data/forecasts/flow_forecast_nemb512_ens10_seed1_mean/forecast.zarr"
)
FLOW_NEMB512_SEED1_MEMBER0_FORECAST_PATH = (
    Path(__file__).resolve().parents[1]
    / "data/forecasts/flow_forecast_nemb512_ens10_seed1_member0/forecast.zarr"
)
EPS = 1e-12
EARTH_RADIUS_KM = 6371.0
RATIO_Y_LIM = (0.2, 2.0)
RATIO_Y_TICKS = [0.2, 0.6, 1.0, 1.4, 1.8]

plt.rcParams.update(
    {
        "font.size": 28,
        "axes.labelsize": 28,
        "axes.titlesize": 28,
        "xtick.labelsize": 26,
        "ytick.labelsize": 26,
        "legend.fontsize": 26,
        "axes.linewidth": 1.0,
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
)


MODEL_STYLES = {
    "mymodel": {"label": "XuanJi-Det", "color": "#B64342", "lw": 4.0, "linestyle": "-"},
    "flow_mean": {"label": "XuanJi-EnsMean", "color": "#4E9550", "lw": 4.0, "linestyle": "-"},
    "flow_member0": {"label": "XuanJi-EnsMember0", "color": "#4E9550", "lw": 4.0, "linestyle": "-."},
    # "flow_nemb512_seed1": {"label": "XuanJi-nemb512-EnsMean", "color": "#193E8F", "lw": 4.0, "linestyle": "-"},
    # "flow_nemb512_seed1_member0": {"label": "XuanJi-nemb512-Member0", "color": "#55B7E6", "lw": 4.0, "linestyle": "--"},
    "geoarches_det": {"label": "ArchWeather-Det", "color": "#0F4D92", "lw": 4.0, "linestyle": "-"},
}


ds_flow_nemb512_seed1_mean = open_zarr(FLOW_NEMB512_SEED1_MEAN_FORECAST_PATH)
ds_flow_nemb512_seed1_member0 = open_zarr(
    FLOW_NEMB512_SEED1_MEMBER0_FORECAST_PATH
)
assert_matching_coord(
    ds_mymodel,
    ds_flow_nemb512_seed1_mean,
    "init_time",
    ref_label="det_forecast_001",
    other_label="flow_forecast_nemb512_ens10_seed1_mean",
)
assert_matching_coord(
    ds_mymodel,
    ds_flow_nemb512_seed1_member0,
    "init_time",
    ref_label="det_forecast_001",
    other_label="flow_forecast_nemb512_ens10_seed1_member0",
)
assert_matching_coord(
    ds_mymodel,
    ds_flow_nemb512_seed1_mean,
    "lead_time",
    ref_label="det_forecast_001",
    other_label="flow_forecast_nemb512_ens10_seed1_mean",
)
assert_matching_coord(
    ds_mymodel,
    ds_flow_nemb512_seed1_member0,
    "lead_time",
    ref_label="det_forecast_001",
    other_label="flow_forecast_nemb512_ens10_seed1_member0",
)


def _prepare_grid_for_pysh(
    grid: np.ndarray,
    lat_values: np.ndarray,
) -> np.ndarray:
    grid = np.asarray(grid, dtype=np.float64)
    lat_values = np.asarray(lat_values, dtype=np.float64)
    if grid.ndim != 2:
        raise ValueError(f"Expected 2D lat/lon grid, got shape={grid.shape}")

    # pyshtools DH grids expect latitude to run from north to south.
    if lat_values[0] < lat_values[-1]:
        grid = grid[::-1, :]
        lat_values = lat_values[::-1]

    nlat, nlon = grid.shape
    valid_shape = nlon in {nlat, 2 * nlat, 2 * nlat - 1}
    if not valid_shape and nlon == 2 * (nlat - 1):
        # Match geoarches' "remove south pole latitude" preprocessing when a
        # grid includes the repeated pole row.
        grid = grid[:-1, :]
        nlat, nlon = grid.shape
        valid_shape = nlon in {nlat, 2 * nlat, 2 * nlat - 1}

    if not valid_shape:
        raise ValueError(
            f"Input grid has shape (nlat={nlat}, nlon={nlon}), but pyshtools DH "
            "requires nlon=nlat, nlon=2*nlat, or nlon=2*nlat-1."
        )
    return grid


def _rename_lat_lon_dims_local(da):
    rename_map = {}
    if "lat" in da.dims:
        rename_map["lat"] = "latitude"
    if "lon" in da.dims:
        rename_map["lon"] = "longitude"
    if rename_map:
        da = da.rename(rename_map)
    return da


def _load_geoarches_raw_numpy(
    da,
    *,
    time_dim: str = "start_time",
    lead_dim: str = "lead_time",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Raw-spectrum special path for GeoArches:

    - no longitude roll
    - no conversion into the packed truth/det/flow lon*lat semantics
    - only the minimal axis ordering needed for downstream spectrum code
    """
    da = _rename_lat_lon_dims_local(da)
    if "latitude" not in da.dims or "longitude" not in da.dims:
        raise ValueError(f"GeoArches array must expose latitude/longitude dims, got {da.dims}")

    da = da.transpose(time_dim, lead_dim, "latitude", "longitude")
    if hasattr(da.data, "chunks"):
        da = da.chunk({time_dim: -1, lead_dim: -1, "latitude": -1, "longitude": -1})
    da = da.load()
    return np.asarray(da.values, dtype=np.float32), np.asarray(da["latitude"].values, dtype=np.float64)


def spherical_power_spectra_per_sample_numpy(
    arr: np.ndarray,
    *,
    lat_values: np.ndarray,
    layout: str = "lon_lat",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the spherical harmonic power spectrum for each sample independently,
    following geoarches.metrics.spherical_power_spectrum.PowerSpectrum.

    Returns
    -------
    degree : np.ndarray, shape (L,)
    spectra_per_sample : np.ndarray, shape (T, L)
        The spherical power at each harmonic degree for every sample/time.
    """
    if pysh is None:
        raise RuntimeError(
            "pyshtools is required to compute the spherical power spectrum. "
            f"Import failed with: {PYSH_IMPORT_ERROR!r}"
        )

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape={arr.shape}")

    if layout == "lon_lat":
        # Packed truth/det/flow data are stored internally as (time, lon, lat).
        arr = np.transpose(arr, (0, 2, 1))
    elif layout == "lat_lon":
        # Raw GeoArches spectrum path keeps the native lat*lon layout.
        pass
    else:
        raise ValueError(f"Unsupported layout={layout!r}. Use 'lon_lat' or 'lat_lon'.")

    spectra: list[np.ndarray] = []
    degree = None
    for grid in arr:
        grid = _prepare_grid_for_pysh(grid, lat_values)
        spectrum = np.asarray(
            pysh.SHGrid.from_array(grid).expand().spectrum(),
            dtype=np.float64,
        )
        if degree is None:
            degree = np.arange(spectrum.shape[-1], dtype=np.int64)
        spectra.append(spectrum)

    assert degree is not None
    return degree, np.stack(spectra, axis=0)


def averaged_spectrum_ratio_against_era5(
    truth_slice: np.ndarray,
    truth_lat: np.ndarray,
    model_slice: np.ndarray,
    model_lat: np.ndarray,
    *,
    truth_layout: str = "lon_lat",
    model_layout: str = "lon_lat",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fidelity definition used here:

        ratio(k) = mean_t P_model(t, k) / mean_t P_ERA5(t, k)

    where P(t, k) is the power at wavelength/wavenumber k for one sample.
    This is a ratio of averaged spectra, not an average of per-sample ratios.
    """
    degree_truth, truth_spectra = spherical_power_spectra_per_sample_numpy(
        truth_slice,
        lat_values=truth_lat,
        layout=truth_layout,
    )
    degree_model, model_spectra = spherical_power_spectra_per_sample_numpy(
        model_slice,
        lat_values=model_lat,
        layout=model_layout,
    )
    if not np.array_equal(degree_truth, degree_model):
        raise ValueError("Spherical harmonic degree grids differ across datasets; cannot compare directly.")

    truth_mean = np.nanmean(truth_spectra, axis=0)
    model_mean = np.nanmean(model_spectra, axis=0)
    ratio = model_mean / np.clip(truth_mean, EPS, None)
    return (
        degree_truth,
        truth_mean.astype(np.float64, copy=False),
        model_mean.astype(np.float64, copy=False),
        ratio.astype(np.float64, copy=False),
    )


def degree_to_wavelength_thousand_km(degree: np.ndarray) -> np.ndarray:
    degree = np.asarray(degree, dtype=np.float64)
    wavelength_km = np.full_like(degree, np.nan, dtype=np.float64)
    valid = degree > 0
    wavelength_km[valid] = (2.0 * np.pi * EARTH_RADIUS_KM) / degree[valid]
    return wavelength_km / 1000.0


def wavelength_tick_candidates(
    wavelength_thousand_km: np.ndarray,
) -> list[float]:
    w = np.asarray(wavelength_thousand_km, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0)]
    if w.size == 0:
        return []

    wmin = float(np.nanmin(w))
    wmax = float(np.nanmax(w))
    base_ticks = np.asarray([100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1], dtype=np.float64)
    ticks = [float(t) for t in base_ticks if wmin <= t <= wmax]
    if len(ticks) >= 2:
        return ticks

    # Fallback for narrow wavelength ranges such as low-resolution grids.
    mid = float(np.sqrt(wmin * wmax))
    ticks = sorted({wmin, mid, wmax})
    return ticks


def wavelength_tick_label(val: float, _pos: int) -> str:
    if not np.isfinite(val) or val <= 0:
        return ""
    return f"{val:.1f}"


def ratio_tick_label(val: float, _pos: int) -> str:
    if not np.isfinite(val):
        return ""
    return f"{val:.1f}"


def lead_row_label(lead_hours: int) -> str:
    if lead_hours % 24 == 0:
        days = lead_hours // 24
        return f"{days} day" if days == 1 else f"{days} days"
    return f"{lead_hours} h"


def build_geoarches_truth_plan(
    truth_time_size: int,
    geoarches_start_size: int,
    geoarches_raw_lead_idx: int,
) -> dict[str, np.ndarray]:
    """
    Match the original geoarches rmse_test_style.py alignment:

        time_index = np.arange(ilead + 1, n_start + ilead + 1)

    where ``ilead`` is the raw zero-based lead_time index in the GeoArches
    forecast zarr. This keeps the ArchWeather path aligned the same way as the
    original geoarches evaluation, while other models continue to use the
    datetime-based alignment in spatial_power_spectrum.py.
    """
    truth_indices = np.arange(
        geoarches_raw_lead_idx + 1,
        geoarches_start_size + geoarches_raw_lead_idx + 1,
        dtype=np.int32,
    )
    valid = truth_indices < int(truth_time_size)
    start_indices = np.flatnonzero(valid).astype(np.int32, copy=False)
    return {
        "start_indices": start_indices,
        "truth_indices": truth_indices[valid].astype(np.int32, copy=False),
    }


def compute_spectral_cache() -> dict[str, np.ndarray]:
    model_keys = list(MODEL_STYLES.keys())

    target_labels: list[str] = []
    target_var_names: list[str] = []
    target_levels: list[float] = []

    truth_power_by_model_all: list[np.ndarray] = []
    model_power_all: list[np.ndarray] = []
    ratio_all: list[np.ndarray] = []

    degree_grid = None
    wavelength_grid = None

    for target in TARGETS:
        var_name = str(target["var_name"])
        level_value = target.get("level")
        label = target.get("label")

        target_labels.append(target_title(var_name, level_value, label))
        target_var_names.append(var_name)
        target_levels.append(np.nan if level_value is None else float(level_value))

        print(f"Preparing variable: {target_title(var_name, level_value, label)}")
        truth_block = select_truth_block(ds_truth, var_name, level_value)
        mymodel_block = select_mymodel_block(ds_mymodel, var_name, level_value).isel(lead_time=selected_mymodel_leads)
        flow_mean_block = select_packed_forecast_block(
            ds_flow_mean,
            var_name,
            level_value,
            dataset_label="flow_forecast_003_ens10_mean",
        ).isel(lead_time=selected_mymodel_leads)
        flow_member0_block = select_packed_forecast_block(
            ds_flow_member0,
            var_name,
            level_value,
            dataset_label="flow_forecast_003_ens10_member0",
        ).isel(lead_time=selected_mymodel_leads)
        flow_nemb512_seed1_block = select_packed_forecast_block(
            ds_flow_nemb512_seed1_mean,
            var_name,
            level_value,
            dataset_label="flow_forecast_nemb512_ens10_seed1_mean",
        ).isel(lead_time=selected_mymodel_leads)
        flow_nemb512_seed1_member0_block = select_packed_forecast_block(
            ds_flow_nemb512_seed1_member0,
            var_name,
            level_value,
            dataset_label="flow_forecast_nemb512_ens10_seed1_member0",
        ).isel(lead_time=selected_mymodel_leads)
        geoarches_det_block = select_packed_forecast_block(
            ds_geoarches_det,
            var_name,
            level_value,
            dataset_label="geoarches_det_001_forecast",
        ).isel(lead_time=selected_mymodel_leads)
        if "geoarches" in model_keys:
            geoarches_block = select_geoarches_block(ds_geoarches, var_name, level_value).isel(lead_time=selected_geoarches_leads)
        else:
            geoarches_block = None

        truth_np, truth_lat = _load_truth_numpy(truth_block)
        mymodel_np, mymodel_lat = _load_forecast_numpy(mymodel_block, time_dim="init_time")
        flow_mean_np, flow_mean_lat = _load_forecast_numpy(flow_mean_block, time_dim="init_time")
        flow_member0_np, flow_member0_lat = _load_forecast_numpy(flow_member0_block, time_dim="init_time")
        flow_nemb512_seed1_np, flow_nemb512_seed1_lat = _load_forecast_numpy(
            flow_nemb512_seed1_block,
            time_dim="init_time",
        )
        (
            flow_nemb512_seed1_member0_np,
            flow_nemb512_seed1_member0_lat,
        ) = _load_forecast_numpy(
            flow_nemb512_seed1_member0_block,
            time_dim="init_time",
        )
        geoarches_det_np, geoarches_det_lat = _load_forecast_numpy(geoarches_det_block, time_dim="init_time")
        if geoarches_block is not None:
            geoarches_np, geoarches_lat = _load_geoarches_raw_numpy(geoarches_block, time_dim="start_time")
        else:
            geoarches_np = None
            geoarches_lat = None

        target_truth_power_by_model: list[np.ndarray] = []
        target_model_power: list[np.ndarray] = []
        target_ratio: list[np.ndarray] = []

        for lead_hours in LEAD_HOURS:
            plan = lead_plans[lead_hours]
            packed_lead_idx = mymodel_local_lead_indices[lead_hours]
            if geoarches_np is not None:
                geoarches_lead_idx = geoarches_local_lead_indices[lead_hours]
                geoarches_raw_lead_idx = selected_geoarches_leads[geoarches_lead_idx]
                geoarches_plan = build_geoarches_truth_plan(
                    truth_np.shape[0],
                    geoarches_np.shape[0],
                    geoarches_raw_lead_idx,
                )
            else:
                geoarches_lead_idx = None
                geoarches_plan = None

            truth_slice = truth_np[plan["truth_indices"], :, :]
            model_slices = {
                "mymodel": (mymodel_np[plan["init_indices"], packed_lead_idx, :, :], mymodel_lat),
                "flow_mean": (flow_mean_np[plan["init_indices"], packed_lead_idx, :, :], flow_mean_lat),
                "flow_member0": (flow_member0_np[plan["init_indices"], packed_lead_idx, :, :], flow_member0_lat),
                "flow_nemb512_seed1": (
                    flow_nemb512_seed1_np[
                        plan["init_indices"],
                        packed_lead_idx,
                        :,
                        :,
                    ],
                    flow_nemb512_seed1_lat,
                ),
                "flow_nemb512_seed1_member0": (
                    flow_nemb512_seed1_member0_np[
                        plan["init_indices"],
                        packed_lead_idx,
                        :,
                        :,
                    ],
                    flow_nemb512_seed1_member0_lat,
                ),
                "geoarches_det": (geoarches_det_np[plan["init_indices"], packed_lead_idx, :, :], geoarches_det_lat),
            }
            if geoarches_np is not None and geoarches_plan is not None:
                model_slices["geoarches"] = (
                    geoarches_np[geoarches_plan["start_indices"], geoarches_lead_idx, :, :],
                    geoarches_lat,
                )

            lead_truth_power = []
            lead_model_power = []
            lead_ratio = []
            for key in model_keys:
                model_slice, model_lat = model_slices[key]
                truth_slice_current = (
                    truth_np[geoarches_plan["truth_indices"], :, :]
                    if key == "geoarches" and geoarches_plan is not None
                    else truth_slice
                )
                degree, truth_mean, model_mean, ratio = averaged_spectrum_ratio_against_era5(
                    truth_slice_current,
                    truth_lat,
                    model_slice,
                    model_lat,
                    model_layout=("lat_lon" if key == "geoarches" else "lon_lat"),
                )
                valid = degree > 0
                degree_plot = degree[valid]
                truth_mean_plot = truth_mean[valid]
                model_mean_plot = model_mean[valid]
                ratio_plot = ratio[valid]
                wavelength = degree_to_wavelength_thousand_km(degree_plot)

                if degree_grid is None:
                    degree_grid = degree_plot.astype(np.int64, copy=False)
                    wavelength_grid = wavelength.astype(np.float64, copy=False)
                else:
                    if not np.array_equal(degree_grid, degree_plot):
                        raise ValueError("Degree grids differ across targets/leads; cache format assumes a common degree grid.")

                lead_truth_power.append(truth_mean_plot.astype(np.float64, copy=False))
                lead_model_power.append(model_mean_plot.astype(np.float64, copy=False))
                lead_ratio.append(ratio_plot.astype(np.float64, copy=False))

            target_truth_power_by_model.append(np.stack(lead_truth_power, axis=0))
            target_model_power.append(np.stack(lead_model_power, axis=0))
            target_ratio.append(np.stack(lead_ratio, axis=0))

        truth_power_by_model_all.append(np.stack(target_truth_power_by_model, axis=0))
        model_power_all.append(np.stack(target_model_power, axis=0))
        ratio_all.append(np.stack(target_ratio, axis=0))

    assert degree_grid is not None
    assert wavelength_grid is not None

    return {
        "degree": degree_grid,
        "wavelength_1e3_km": wavelength_grid,
        "lead_hours": np.asarray(LEAD_HOURS, dtype=np.int64),
        "target_labels": np.asarray(target_labels, dtype="<U64"),
        "target_var_names": np.asarray(target_var_names, dtype="<U64"),
        "target_levels": np.asarray(target_levels, dtype=np.float64),
        "model_keys": np.asarray(model_keys, dtype="<U32"),
        "model_labels": np.asarray([MODEL_STYLES[key]["label"] for key in model_keys], dtype="<U64"),
        "truth_power_by_model": np.stack(truth_power_by_model_all, axis=0),
        "model_power": np.stack(model_power_all, axis=0),
        "ratio": np.stack(ratio_all, axis=0),
    }


def save_spectral_cache(cache: dict[str, np.ndarray], path: Path = SAVE_CACHE_PATH) -> None:
    np.savez_compressed(path, **cache)


def main() -> None:
    cache = compute_spectral_cache()
    save_spectral_cache(cache, SAVE_CACHE_PATH)
    print(f"Saved spectral cache to: {SAVE_CACHE_PATH}")
    print("Use plot_spectral_fidelity_era5.py to render figures from the cached results.")


if __name__ == "__main__":
    main()
