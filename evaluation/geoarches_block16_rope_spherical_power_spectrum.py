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
import pandas as pd
import xarray as xr

try:
    import pyshtools as pysh
except Exception as exc:  # pragma: no cover - environment dependent
    pysh = None
    PYSH_IMPORT_ERROR = exc
else:
    PYSH_IMPORT_ERROR = None


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/net/libre/camelot/chaopeng.ji/data/more_level_val_data")

TRUTH_DATA_PATH = DATA_ROOT / "wb2_test_same_arch_64_32.zarr"
GEOARCHES_FORECAST_PATH = Path(
    "/net/libre/camelot/chaopeng.ji/geoarches-32-64/geoarches/forecast_output_det_block16_Rope.zarr"
)

TARGETS = [
    {"var_name": "geopotential", "level": 500.0, "label": "Z500"},
    {"var_name": "2m_temperature", "level": None, "label": "T2m"},
    {"var_name": "specific_humidity", "level": 700.0, "label": "Q700"},
    {"var_name": "10m_u_component_of_wind", "level": None, "label": "U10m"},
]

LEAD_HOURS = [24, 72, 120, 168]
GEOARCHES_FIRST_LEAD_HOURS = 6
GEOARCHES_STEP_HOURS = 6
LEAD_TO_TRUTH_BASE_SHIFT_STEPS = 1
EARTH_RADIUS_KM = 6371.0
EPS = 1e-12

SURFACE_VARS = {
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
}

SAVE_FIG = True
SAVE_PATH = Path(__file__).with_name("geoarches_block16_rope_spherical_power_spectrum.png")
SAVE_RATIO_PATH = Path(__file__).with_name("geoarches_block16_rope_spherical_power_spectrum_ratio.png")
SAVE_CSV = Path(__file__).with_name("geoarches_block16_rope_spherical_power_spectrum.csv")

plt.rcParams.update(
    {
        "font.size": 24,
        "axes.labelsize": 24,
        "axes.titlesize": 24,
        "xtick.labelsize": 22,
        "ytick.labelsize": 22,
        "legend.fontsize": 22,
        "axes.linewidth": 1.0,
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
)


def open_zarr(path: Path | str) -> xr.Dataset:
    path = Path(path)
    try:
        return xr.open_zarr(path, consolidated=False)
    except Exception:
        return xr.open_zarr(path, consolidated=True)


def _rename_lat_lon_dims(da: xr.DataArray) -> xr.DataArray:
    rename_map = {}
    if "lat" in da.dims:
        rename_map["lat"] = "latitude"
    if "lon" in da.dims:
        rename_map["lon"] = "longitude"
    if rename_map:
        da = da.rename(rename_map)
    return da


def apply_era5_like_spatial_transform(da: xr.DataArray) -> xr.DataArray:
    """
    Match the original geoarches rmse_test_style.py truth preprocessing:
    - rename lat/lon dims
    - reorder to (..., latitude, longitude)
    - flip to north->south
    - half-roll longitude
    """
    da = _rename_lat_lon_dims(da)
    if "latitude" not in da.dims or "longitude" not in da.dims:
        return da

    if "level" in da.dims:
        da = da.transpose(..., "level", "latitude", "longitude")
    else:
        da = da.transpose(..., "latitude", "longitude")

    if float(da["latitude"].values[0]) < float(da["latitude"].values[-1]):
        da = da.isel(latitude=slice(None, None, -1))

    halflon = da.sizes["longitude"] // 2
    da = da.roll(longitude=halflon, roll_coords=False)
    return da


def select_truth_block(ds_truth: xr.Dataset, var_name: str, level_value: float | None) -> xr.DataArray:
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
                raise ValueError(f"Variable '{var_name}' requires level_value.")
            da = da.sel(level=level_value, method="nearest")

    return apply_era5_like_spatial_transform(da)


def select_geoarches_block(ds_geoarches: xr.Dataset, var_name: str, level_value: float | None) -> xr.DataArray:
    if var_name not in ds_geoarches.data_vars:
        raise KeyError(f"Variable '{var_name}' not found in GeoArches forecast dataset.")

    da = ds_geoarches[var_name]
    da = _rename_lat_lon_dims(da)
    if "surface_level" in da.dims:
        da = da.isel(surface_level=0, drop=True)
    if "level" in da.dims:
        if level_value is None:
            raise ValueError(f"Variable '{var_name}' requires level_value.")
        da = da.sel(level=level_value, method="nearest")
    return da


def geoarches_lead_index(lead_hours: int) -> int:
    offset = lead_hours - GEOARCHES_FIRST_LEAD_HOURS
    if offset < 0 or offset % GEOARCHES_STEP_HOURS != 0:
        raise ValueError(
            f"Lead {lead_hours}h is incompatible with GeoArches lead definition "
            f"(first={GEOARCHES_FIRST_LEAD_HOURS}h, step={GEOARCHES_STEP_HOURS}h)."
        )
    return offset // GEOARCHES_STEP_HOURS


def build_geoarches_truth_plan(
    truth_time_size: int,
    geoarches_start_size: int,
    geoarches_raw_lead_idx: int,
) -> dict[str, np.ndarray]:
    truth_indices = np.arange(
        (geoarches_raw_lead_idx + 1) * LEAD_TO_TRUTH_BASE_SHIFT_STEPS,
        geoarches_start_size + (geoarches_raw_lead_idx + 1) * LEAD_TO_TRUTH_BASE_SHIFT_STEPS,
        dtype=np.int32,
    )
    valid = truth_indices < int(truth_time_size)
    return {
        "start_indices": np.flatnonzero(valid).astype(np.int32, copy=False),
        "truth_indices": truth_indices[valid].astype(np.int32, copy=False),
    }


def _load_truth_latlon_numpy(da: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    da = _rename_lat_lon_dims(da)
    da = da.transpose("time", "latitude", "longitude").load()
    return np.asarray(da.values, dtype=np.float32), np.asarray(da["latitude"].values, dtype=np.float64)


def _load_geoarches_latlon_numpy(da: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    da = _rename_lat_lon_dims(da)
    da = da.transpose("start_time", "lead_time", "latitude", "longitude")
    if hasattr(da.data, "chunks"):
        da = da.chunk({"start_time": -1, "lead_time": -1, "latitude": -1, "longitude": -1})
    da = da.load()
    return np.asarray(da.values, dtype=np.float32), np.asarray(da["latitude"].values, dtype=np.float64)


def _prepare_grid_for_pysh_like_geoarches(
    grid: np.ndarray,
    lat_values: np.ndarray,
) -> np.ndarray:
    """
    Follow the original geoarches metric intent:
    - inputs are lat*lon grids
    - ensure north->south ordering for pyshtools
    - drop the final south-pole latitude only when the grid shape indicates
      that this duplicate pole row is present (nlon == 2 * (nlat - 1))
    """
    grid = np.asarray(grid, dtype=np.float64)
    lat_values = np.asarray(lat_values, dtype=np.float64)
    if grid.ndim != 2:
        raise ValueError(f"Expected 2D lat/lon grid, got shape={grid.shape}")

    if lat_values[0] < lat_values[-1]:
        grid = grid[::-1, :]
        lat_values = lat_values[::-1]

    nlat, nlon = grid.shape
    if nlon == 2 * (nlat - 1):
        grid = grid[:-1, :]
        nlat, nlon = grid.shape

    valid_shape = nlon in {nlat, 2 * nlat, 2 * nlat - 1}
    if not valid_shape:
        raise ValueError(
            f"Input grid has shape (nlat={nlat}, nlon={nlon}), but pyshtools expects "
            "nlon=nlat, nlon=2*nlat, or nlon=2*nlat-1."
        )
    return grid


def spherical_power_spectra_per_sample_latlon(
    arr: np.ndarray,
    *,
    lat_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if pysh is None:
        raise RuntimeError(
            "pyshtools is required to compute the spherical power spectrum. "
            f"Import failed with: {PYSH_IMPORT_ERROR!r}"
        )

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (time, lat, lon), got shape={arr.shape}")

    spectra: list[np.ndarray] = []
    degree = None
    for grid in arr:
        grid = _prepare_grid_for_pysh_like_geoarches(grid, lat_values)
        spectrum = np.asarray(
            pysh.SHGrid.from_array(grid).expand().spectrum(),
            dtype=np.float64,
        )
        if degree is None:
            degree = np.arange(spectrum.shape[-1], dtype=np.int64)
        spectra.append(spectrum)

    assert degree is not None
    return degree, np.stack(spectra, axis=0)


def average_power_spectrum(
    arr: np.ndarray,
    *,
    lat_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    degree, spectra = spherical_power_spectra_per_sample_latlon(arr, lat_values=lat_values)
    return degree, np.nanmean(spectra, axis=0).astype(np.float64, copy=False)


def degree_to_wavelength_thousand_km(degree: np.ndarray) -> np.ndarray:
    degree = np.asarray(degree, dtype=np.float64)
    wavelength_km = np.full_like(degree, np.nan, dtype=np.float64)
    valid = degree > 0
    wavelength_km[valid] = (2.0 * np.pi * EARTH_RADIUS_KM) / degree[valid]
    return wavelength_km / 1000.0


def wavelength_tick_candidates(wavelength_thousand_km: np.ndarray) -> list[float]:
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
    mid = float(np.sqrt(wmin * wmax))
    return sorted({wmin, mid, wmax})


def wavelength_tick_label(val: float, _pos: int) -> str:
    if not np.isfinite(val) or val <= 0:
        return ""
    return f"{val:.1f}"


def target_title(var_name: str, level_value: float | None, label: str | None = None) -> str:
    if label:
        return label
    if level_value is None:
        return var_name
    if float(level_value).is_integer():
        return f"{var_name}@{int(level_value)}"
    return f"{var_name}@{level_value:g}"


def lead_title(lead_hours: int) -> str:
    if lead_hours % 24 == 0:
        days = lead_hours // 24
        return f"Lead = {days} day" if days == 1 else f"Lead = {days} days"
    return f"Lead = {lead_hours} h"


def main() -> None:
    ds_truth = open_zarr(TRUTH_DATA_PATH)
    ds_geoarches = open_zarr(GEOARCHES_FORECAST_PATH)

    nrows = len(LEAD_HOURS)
    ncols = len(TARGETS)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(6.0 * ncols, 4.4 * nrows),
        dpi=250,
        sharex=True,
        sharey=False,
    )
    axes = np.atleast_2d(axes)
    ratio_fig, ratio_axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(6.0 * ncols, 4.4 * nrows),
        dpi=250,
        sharex=True,
        sharey=True,
    )
    ratio_axes = np.atleast_2d(ratio_axes)

    csv_rows: list[dict[str, float | str | int | None]] = []

    for icol, target in enumerate(TARGETS):
        var_name = str(target["var_name"])
        level_value = target.get("level")
        label = target.get("label")

        print(f"Preparing variable: {target_title(var_name, level_value, label)}")
        truth_block = select_truth_block(ds_truth, var_name, level_value)
        geoarches_block = select_geoarches_block(ds_geoarches, var_name, level_value)

        truth_np, truth_lat = _load_truth_latlon_numpy(truth_block)
        geoarches_np, geoarches_lat = _load_geoarches_latlon_numpy(geoarches_block)

        for irow, lead_hours in enumerate(LEAD_HOURS):
            ax = axes[irow, icol]
            ratio_ax = ratio_axes[irow, icol]

            raw_lead_idx = geoarches_lead_index(lead_hours)
            plan = build_geoarches_truth_plan(
                truth_np.shape[0],
                geoarches_np.shape[0],
                raw_lead_idx,
            )

            truth_slice = truth_np[plan["truth_indices"], :, :]
            geoarches_slice = geoarches_np[plan["start_indices"], raw_lead_idx, :, :]

            degree_truth, truth_spec = average_power_spectrum(truth_slice, lat_values=truth_lat)
            degree_geoarches, geoarches_spec = average_power_spectrum(
                geoarches_slice,
                lat_values=geoarches_lat,
            )
            if not np.array_equal(degree_truth, degree_geoarches):
                raise ValueError("Degree grids differ between truth and GeoArches spectra.")

            valid = degree_truth > 0
            degree_plot = degree_truth[valid]
            truth_spec_plot = truth_spec[valid]
            geoarches_spec_plot = geoarches_spec[valid]
            ratio_plot = geoarches_spec_plot / np.clip(truth_spec_plot, EPS, None)
            wavelength = degree_to_wavelength_thousand_km(degree_plot)

            ax.plot(wavelength, truth_spec_plot, color="black", lw=3.0, label="Truth")
            ax.plot(wavelength, geoarches_spec_plot, color="#18B7BC", lw=3.0, label="ArchWeather")
            ratio_ax.plot(wavelength, ratio_plot, color="#18B7BC", lw=3.0, label="ArchWeather / Truth")

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="both", ls="--", alpha=0.25)
            ax.set_xlim(float(np.nanmax(wavelength)), float(np.nanmin(wavelength)))
            ax.set_xticks(wavelength_tick_candidates(wavelength))
            ax.get_xaxis().set_major_formatter(FuncFormatter(wavelength_tick_label))

            ratio_ax.set_xscale("log")
            ratio_ax.grid(True, which="both", ls="--", alpha=0.25)
            ratio_ax.set_xlim(float(np.nanmax(wavelength)), float(np.nanmin(wavelength)))
            ratio_ax.set_xticks(wavelength_tick_candidates(wavelength))
            ratio_ax.get_xaxis().set_major_formatter(FuncFormatter(wavelength_tick_label))
            ratio_ax.axhline(1.0, color="black", lw=1.2, alpha=0.45)
            ratio_ax.set_ylim(0.2, 2.0)

            if irow == 0:
                ax.set_title(target_title(var_name, level_value, label), pad=10)
                ratio_ax.set_title(target_title(var_name, level_value, label), pad=10)
            if icol == 0:
                ax.set_ylabel(lead_title(lead_hours))
                ratio_ax.set_ylabel(lead_title(lead_hours))

            for degree_value, wavelength_value, truth_power, geo_power, ratio_value in zip(
                degree_plot,
                wavelength,
                truth_spec_plot,
                geoarches_spec_plot,
                ratio_plot,
            ):
                csv_rows.append(
                    {
                        "label": target_title(var_name, level_value, label),
                        "var_name": var_name,
                        "level": level_value,
                        "lead_hours": int(lead_hours),
                        "degree": int(degree_value),
                        "wavelength_1e3_km": float(wavelength_value),
                        "truth_power": float(truth_power),
                        "geoarches_power": float(geo_power),
                        "power_ratio": float(ratio_value),
                    }
                )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, 0.035, "Wavelength ($10^3$ km)", ha="center", va="center")
    fig.text(0.015, 0.5, "Power", rotation=90, va="center", ha="center")
    plt.tight_layout(rect=(0.03, 0.06, 1.0, 0.95))

    ratio_handles, ratio_labels = ratio_axes[0, 0].get_legend_handles_labels()
    ratio_fig.legend(
        ratio_handles,
        ratio_labels,
        loc="upper center",
        ncol=1,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    ratio_fig.text(0.5, 0.035, "Wavelength ($10^3$ km)", ha="center", va="center")
    ratio_fig.text(0.015, 0.5, "Power ratio", rotation=90, va="center", ha="center")
    ratio_fig.tight_layout(rect=(0.03, 0.06, 1.0, 0.95))

    if SAVE_FIG:
        fig.savefig(SAVE_PATH, dpi=200, bbox_inches="tight")
        print(f"Saved figure to: {SAVE_PATH}")
        ratio_fig.savefig(SAVE_RATIO_PATH, dpi=200, bbox_inches="tight")
        print(f"Saved ratio figure to: {SAVE_RATIO_PATH}")
    pd.DataFrame(csv_rows).to_csv(SAVE_CSV, index=False)
    print(f"Saved spectra table to: {SAVE_CSV}")


if __name__ == "__main__":
    main()
