#!/usr/bin/env python
# coding: utf-8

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


# ============================================================
# User settings
# ============================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/net/libre/camelot/chaopeng.ji/data/more_level_val_data")

TRUTH_DATA_PATH = DATA_ROOT / "wb2_test_same_arch_64_32.zarr"
MYMODEL_FORECAST_PATH = REPO_ROOT / "data/forecasts/det_forecast_001/forecast.zarr"
FLOW_MEAN_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_003_ens10_mean/forecast.zarr"
FLOW_MEMBER0_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_003_ens10_member0/forecast.zarr"
FLOW_NEMB512_SEED1_MEAN_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_nemb512_ens10_seed1_mean/forecast.zarr"
FLOW_NEMB512_SEED1_MEMBER0_FORECAST_PATH = REPO_ROOT / "data/forecasts/flow_forecast_nemb512_ens10_seed1_member0/forecast.zarr"
GEOARCHES_DET_FORECAST_PATH = REPO_ROOT / "data/forecasts/geoarches_det_001_forecast/forecast.zarr"
GEOARCHES_FORECAST_PATH = Path("/net/libre/camelot/chaopeng.ji/geoarches-32-64/geoarches/forecast_output_det_block16_Rope.zarr")

TARGETS = [
    {"var_name": "geopotential", "level": 500.0, "label": "Z500"},
    {"var_name": "2m_temperature", "level": None, "label": "T2m"},
    {"var_name": "specific_humidity", "level": 700.0, "label": "Q700"},
    {"var_name": "10m_u_component_of_wind", "level": None, "label": "U10m"},
]

LEAD_HOURS = [24, 72, 120, 168]
REMOVE_TIME_MEAN = False
WEIGHT_LAT = True
NORMALIZE_BY_TRUTH = False

GEOARCHES_FIRST_LEAD_HOURS = 6
GEOARCHES_STEP_HOURS = 6

SAVE_FIG = True
SAVE_PATH = Path(__file__).with_name("spatial_power_spectrum_truth_det_flow_geoarches_geoarchesdet.png")

SURFACE_VARS = {
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
}


# ============================================================
# Plot style
# ============================================================
plt.rcParams.update(
    {
        "font.size": 30,
        "axes.labelsize": 30,
        "axes.titlesize": 30,
        "xtick.labelsize": 30,
        "ytick.labelsize": 30,
        "legend.fontsize": 30,
        "axes.linewidth": 1.0,
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
)


# ============================================================
# Dataset helpers
# ============================================================
def open_zarr(path: Path | str) -> xr.Dataset:
    path = Path(path)
    if (not path.exists()) and Path(f"{path}.zarr").exists():
        path = Path(f"{path}.zarr")
    try:
        return xr.open_zarr(path, consolidated=False)
    except Exception:
        return xr.open_zarr(path, consolidated=True)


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


def align_geoarches_to_packed_spatial_structure(
    da: xr.DataArray,
) -> xr.DataArray:
    da = _rename_lat_lon_dims(da)
    if "latitude" not in da.dims or "longitude" not in da.dims:
        return da

    trailing_dims = [dim for dim in ("level", "surface_level", "latitude", "longitude") if dim in da.dims]
    leading_dims = [dim for dim in da.dims if dim not in trailing_dims]
    da = da.transpose(*leading_dims, *trailing_dims)

    # Restore the ArchWeather evaluation layout to north-to-south latitude
    # ordering before converting into the shared numpy structure.
    if float(da["latitude"].values[0]) < float(da["latitude"].values[-1]):
        da = da.isel(latitude=slice(None, None, -1))

    # GeoArches predictions are shifted by half a longitude cycle relative to
    # the packed truth/det/flow forecasts because of the training-time roll.
    halflon = da.sizes["longitude"] // 2
    da = da.roll(longitude=halflon, roll_coords=False)

    return da


def _load_packed_truth_numpy(da: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    da = _rename_lat_lon_dims(da)
    lat_name, lon_name = _lat_lon_dim_names(da)
    da = da.transpose("time", lon_name, lat_name).load()
    return np.asarray(da.values, dtype=np.float32), np.asarray(da[lat_name].values, dtype=np.float64)


def _load_packed_forecast_numpy(
    da: xr.DataArray,
    time_dim: str,
    lead_dim: str = "lead_time",
) -> tuple[np.ndarray, np.ndarray]:
    da = _rename_lat_lon_dims(da)
    lat_name, lon_name = _lat_lon_dim_names(da)
    da = da.transpose(time_dim, lead_dim, lon_name, lat_name).load()
    return np.asarray(da.values, dtype=np.float32), np.asarray(da[lat_name].values, dtype=np.float64)


def _load_geoarches_forecast_numpy(
    da: xr.DataArray,
    time_dim: str,
    lead_dim: str = "lead_time",
) -> tuple[np.ndarray, np.ndarray]:
    da = align_geoarches_to_packed_spatial_structure(da)
    lat_name, lon_name = _lat_lon_dim_names(da)
    da = da.transpose(time_dim, lead_dim, lon_name, lat_name)
    if hasattr(da.data, "chunks"):
        da = da.chunk({time_dim: -1, lead_dim: -1, lon_name: -1, lat_name: -1})
    da = da.load()
    return np.asarray(da.values, dtype=np.float32), np.asarray(da[lat_name].values, dtype=np.float64)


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
                raise ValueError(f"Variable '{var_name}' requires a pressure level.")
            da = da.sel(level=level_value, method="nearest")
    return da


def select_packed_forecast_block(
    ds_forecast: xr.Dataset,
    var_name: str,
    level_value: float | None,
    *,
    dataset_label: str,
) -> xr.DataArray:
    if "truth" not in ds_forecast.data_vars:
        raise KeyError(f"Packed forecast variable 'truth' not found in {dataset_label}.")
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
                raise ValueError(f"Variable '{var_name}' requires a pressure level.")
            da = da.sel(level=level_value, method="nearest")
    return da


def select_mymodel_block(ds_forecast: xr.Dataset, var_name: str, level_value: float | None) -> xr.DataArray:
    return select_packed_forecast_block(
        ds_forecast,
        var_name,
        level_value,
        dataset_label="MyModel forecast dataset",
    )


def select_geoarches_block(ds_geoarches: xr.Dataset, var_name: str, level_value: float | None) -> xr.DataArray:
    if var_name not in ds_geoarches.data_vars:
        raise KeyError(f"Variable '{var_name}' not found in GeoArches forecast dataset.")
    da = ds_geoarches[var_name]
    if "surface_level" in da.dims:
        da = da.isel(surface_level=0, drop=True)
    if "level" in da.dims:
        if level_value is None:
            raise ValueError(f"Variable '{var_name}' requires a pressure level.")
        da = da.sel(level=level_value, method="nearest")
    return da


# ============================================================
# Time alignment
# ============================================================
def build_common_init_alignment(
    ds_truth: xr.Dataset,
    ds_mymodel: xr.Dataset,
    ds_geoarches: xr.Dataset,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    truth_times = pd.DatetimeIndex(pd.to_datetime(ds_truth["time"].values))
    mymodel_init_times = pd.DatetimeIndex(pd.to_datetime(ds_mymodel["init_time"].values))
    geoarches_n_start = int(ds_geoarches.sizes["start_time"])
    n_common = min(len(mymodel_init_times), geoarches_n_start)
    if n_common <= 0:
        raise RuntimeError("No common forecast initializations between MyModel and GeoArches.")
    return truth_times, mymodel_init_times[:n_common]


def build_single_lead_plan(
    truth_times: pd.DatetimeIndex,
    init_times: pd.DatetimeIndex,
    lead_hours: int,
) -> dict[str, np.ndarray]:
    valid_times = init_times + pd.to_timedelta(lead_hours, unit="h")
    in_range = (valid_times >= truth_times[0]) & (valid_times <= truth_times[-1])
    if not np.any(in_range):
        raise ValueError(f"No valid times remain within truth coverage for lead={lead_hours}h.")

    init_indices = np.flatnonzero(np.asarray(in_range))
    valid_times = valid_times[in_range]
    truth_indices = truth_times.get_indexer(valid_times)
    exact = truth_indices >= 0
    if not np.any(exact):
        raise ValueError(f"No exact truth matches found for lead={lead_hours}h.")

    init_indices = init_indices[exact].astype(np.int32, copy=False)
    truth_indices = truth_indices[exact].astype(np.int32, copy=False)
    return {
        "init_indices": init_indices,
        "truth_indices": truth_indices,
        "valid_times": valid_times[exact].values,
    }


def mymodel_lead_index(ds_mymodel: xr.Dataset, lead_hours: int) -> int:
    lead_hours_all = pd.to_timedelta(ds_mymodel["lead_time"].values) / pd.Timedelta(hours=1)
    matches = np.flatnonzero(np.isclose(np.asarray(lead_hours_all, dtype=np.float64), float(lead_hours)))
    if matches.size == 0:
        raise ValueError(f"Lead {lead_hours}h not found in MyModel forecast lead_time.")
    return int(matches[0])


def geoarches_lead_index(lead_hours: int) -> int:
    offset = lead_hours - GEOARCHES_FIRST_LEAD_HOURS
    if offset < 0 or offset % GEOARCHES_STEP_HOURS != 0:
        raise ValueError(
            f"Lead {lead_hours}h is incompatible with GeoArches lead definition "
            f"(first={GEOARCHES_FIRST_LEAD_HOURS}h, step={GEOARCHES_STEP_HOURS}h)."
        )
    return offset // GEOARCHES_STEP_HOURS


def assert_matching_coord(
    ds_ref: xr.Dataset,
    ds_other: xr.Dataset,
    coord_name: str,
    *,
    ref_label: str,
    other_label: str,
) -> None:
    if coord_name not in ds_ref.coords or coord_name not in ds_other.coords:
        raise KeyError(f"Coordinate {coord_name!r} must exist in both {ref_label} and {other_label}.")
    ref_values = np.asarray(ds_ref[coord_name].values)
    other_values = np.asarray(ds_other[coord_name].values)
    if ref_values.shape != other_values.shape or not np.array_equal(ref_values, other_values):
        raise ValueError(
            f"{coord_name!r} mismatch between {ref_label} and {other_label}; "
            "the packed deterministic forecasts must share identical coordinates."
        )


# ============================================================
# Spectrum
# ============================================================
def zonal_power_spectrum(
    da: xr.DataArray,
    *,
    lat_name: str = "latitude",
    lon_name: str = "longitude",
    remove_time_mean: bool = False,
    weight_lat: bool = True,
) -> xr.DataArray:
    if lon_name not in da.dims:
        raise ValueError(f"Missing longitude dim `{lon_name}` in {da.dims}")

    da = da - da.mean(lon_name)
    if remove_time_mean and "time" in da.dims:
        da = da - da.mean("time")

    nlon = int(da.sizes[lon_name])

    try:
        if getattr(da, "chunks", None) is not None:
            lon_axis = da.get_axis_num(lon_name)
            lon_chunks = da.chunks[lon_axis]
            if lon_chunks is not None and len(lon_chunks) > 1:
                da = da.chunk({lon_name: -1})
    except Exception:
        pass

    def _rfft_one_sided_power(x: np.ndarray) -> np.ndarray:
        fft = np.fft.rfft(x, axis=-1)
        power = (np.abs(fft) ** 2) / (nlon**2)
        if nlon % 2 == 0:
            power[..., 1:-1] *= 2.0
        else:
            power[..., 1:] *= 2.0
        return power

    power = xr.apply_ufunc(
        _rfft_one_sided_power,
        da,
        input_core_dims=[[lon_name]],
        output_core_dims=[["wavenumber"]],
        vectorize=True,
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {"wavenumber": nlon // 2 + 1}},
        output_dtypes=[np.float64],
    )

    freq = np.fft.rfftfreq(nlon, d=1.0)
    k = 2.0 * np.pi * freq
    power = power.assign_coords(wavenumber=k).isel(wavenumber=slice(1, None))

    if lat_name in power.dims:
        if weight_lat:
            weights = np.cos(np.deg2rad(power[lat_name]))
            power = power.weighted(weights).mean(lat_name)
        else:
            power = power.mean(lat_name)

    return power


def zonal_power_spectrum_numpy(
    arr: np.ndarray,
    *,
    lat_values: np.ndarray,
    remove_time_mean: bool,
    weight_lat: bool,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (time, lon, lat), got shape={arr.shape}")

    # Packed truth/det/flow data are stored as (time, lon, lat). GeoArches is
    # aligned to the same structure in its dedicated loader.
    arr = np.transpose(arr, (0, 2, 1))

    arr = arr - np.nanmean(arr, axis=-1, keepdims=True)
    if remove_time_mean:
        arr = arr - np.nanmean(arr, axis=0, keepdims=True)

    nlon = int(arr.shape[-1])
    fft = np.fft.rfft(arr, axis=-1)
    power = (np.abs(fft) ** 2) / (nlon**2)
    if nlon % 2 == 0:
        power[..., 1:-1] *= 2.0
    else:
        power[..., 1:] *= 2.0

    power = power[..., 1:]
    freq = np.fft.rfftfreq(nlon, d=1.0)[1:]
    wavenumber = 2.0 * np.pi * freq

    if weight_lat:
        weights = np.cos(np.deg2rad(np.asarray(lat_values, dtype=np.float64)))
        weights = np.clip(weights, 0.0, None)
        valid = np.isfinite(power)
        weighted_power = np.where(valid, power, 0.0) * weights[None, :, None]
        denom = (valid * weights[None, :, None]).sum(axis=1, dtype=np.float64)
        lat_mean = np.full((power.shape[0], power.shape[-1]), np.nan, dtype=np.float64)
        np.divide(
            weighted_power.sum(axis=1, dtype=np.float64),
            denom,
            out=lat_mean,
            where=denom > 0,
        )
    else:
        lat_mean = np.nanmean(power, axis=1)

    spectrum = np.nanmean(lat_mean, axis=0).astype(np.float64, copy=False)
    return wavenumber, spectrum


def _load_truth_numpy(da: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    return _load_packed_truth_numpy(da)


def _load_forecast_numpy(
    da: xr.DataArray,
    time_dim: str,
    *,
    geoarches: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if geoarches:
        return _load_geoarches_forecast_numpy(da, time_dim=time_dim)
    return _load_packed_forecast_numpy(da, time_dim=time_dim)


def compute_target_lead_spectra(
    truth_np: np.ndarray,
    truth_lat: np.ndarray,
    mymodel_np: np.ndarray,
    mymodel_lat: np.ndarray,
    geoarches_np: np.ndarray,
    geoarches_lat: np.ndarray,
    plan: dict[str, np.ndarray],
    mymodel_lead_idx: int,
    geoarches_lead_idx: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    truth_slice = truth_np[plan["truth_indices"], :, :]
    mymodel_slice = mymodel_np[plan["init_indices"], mymodel_lead_idx, :, :]
    geoarches_slice = geoarches_np[plan["init_indices"], geoarches_lead_idx, :, :]

    truth_k, truth_spec = zonal_power_spectrum_numpy(
        truth_slice,
        lat_values=truth_lat,
        remove_time_mean=REMOVE_TIME_MEAN,
        weight_lat=WEIGHT_LAT,
    )
    mymodel_k, mymodel_spec = zonal_power_spectrum_numpy(
        mymodel_slice,
        lat_values=mymodel_lat,
        remove_time_mean=REMOVE_TIME_MEAN,
        weight_lat=WEIGHT_LAT,
    )
    geoarches_k, geoarches_spec = zonal_power_spectrum_numpy(
        geoarches_slice,
        lat_values=geoarches_lat,
        remove_time_mean=REMOVE_TIME_MEAN,
        weight_lat=WEIGHT_LAT,
    )
    if not (np.allclose(truth_k, mymodel_k) and np.allclose(truth_k, geoarches_k)):
        raise ValueError("Wavenumber grids differ across datasets; cannot compare directly.")

    spectra = {
        "truth": truth_spec,
        "mymodel": mymodel_spec,
        "geoarches": geoarches_spec,
    }
    if NORMALIZE_BY_TRUTH:
        spectra["mymodel"] = spectra["mymodel"] / spectra["truth"]
        spectra["geoarches"] = spectra["geoarches"] / spectra["truth"]
        spectra["truth"] = spectra["truth"] / spectra["truth"]
    return truth_k, spectra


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


def wavelength_xticks(wavelength: np.ndarray) -> list[float]:
    xmin = float(np.nanmin(wavelength))
    xmax = float(np.nanmax(wavelength))
    xmid = float(np.sqrt(xmin * xmax))
    ticks = sorted({xmin, xmid, xmax})
    return ticks


def log10_tick_label(val: float, _pos: int) -> str:
    if not np.isfinite(val) or val <= 0:
        return ""
    exponent = np.log10(val)
    if np.isclose(exponent, round(exponent), atol=1e-6):
        exp_text = f"{int(round(exponent))}"
    else:
        exp_text = f"{exponent:.1f}"
    return rf"$10^{{{exp_text}}}$"


# ============================================================
# Main
# ============================================================
print("Loading datasets...")
ds_truth = open_zarr(TRUTH_DATA_PATH)
ds_mymodel = open_zarr(MYMODEL_FORECAST_PATH)
ds_flow_mean = open_zarr(FLOW_MEAN_FORECAST_PATH)
ds_flow_member0 = open_zarr(FLOW_MEMBER0_FORECAST_PATH)
ds_flow_nemb512_seed1_mean = open_zarr(FLOW_NEMB512_SEED1_MEAN_FORECAST_PATH)
ds_flow_nemb512_seed1_member0 = open_zarr(FLOW_NEMB512_SEED1_MEMBER0_FORECAST_PATH)
ds_geoarches_det = open_zarr(GEOARCHES_DET_FORECAST_PATH)
ds_geoarches = open_zarr(GEOARCHES_FORECAST_PATH)
print("Loaded:")
print("  Truth    :", TRUTH_DATA_PATH)
print("  MyModel  :", MYMODEL_FORECAST_PATH)
print("  Flow mean:", FLOW_MEAN_FORECAST_PATH)
print("  Flow m0  :", FLOW_MEMBER0_FORECAST_PATH)
print("  Flow nemb512 mean:", FLOW_NEMB512_SEED1_MEAN_FORECAST_PATH)
print("  Flow nemb512 m0  :", FLOW_NEMB512_SEED1_MEMBER0_FORECAST_PATH)
print("  GeoDet   :", GEOARCHES_DET_FORECAST_PATH)
print("  GeoArches:", GEOARCHES_FORECAST_PATH)

assert_matching_coord(
    ds_mymodel,
    ds_flow_mean,
    "init_time",
    ref_label="det_forecast_001",
    other_label="flow_forecast_003_ens10_mean",
)
assert_matching_coord(
    ds_mymodel,
    ds_flow_member0,
    "init_time",
    ref_label="det_forecast_001",
    other_label="flow_forecast_003_ens10_member0",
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
    ds_geoarches_det,
    "init_time",
    ref_label="det_forecast_001",
    other_label="geoarches_det_001_forecast",
)
assert_matching_coord(
    ds_mymodel,
    ds_flow_mean,
    "lead_time",
    ref_label="det_forecast_001",
    other_label="flow_forecast_003_ens10_mean",
)
assert_matching_coord(
    ds_mymodel,
    ds_flow_member0,
    "lead_time",
    ref_label="det_forecast_001",
    other_label="flow_forecast_003_ens10_member0",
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
assert_matching_coord(
    ds_mymodel,
    ds_geoarches_det,
    "lead_time",
    ref_label="det_forecast_001",
    other_label="geoarches_det_001_forecast",
)

truth_times, common_init_times = build_common_init_alignment(ds_truth, ds_mymodel, ds_geoarches)
lead_plans = {lead_hours: build_single_lead_plan(truth_times, common_init_times, lead_hours) for lead_hours in LEAD_HOURS}
mymodel_lead_indices = {lead_hours: mymodel_lead_index(ds_mymodel, lead_hours) for lead_hours in LEAD_HOURS}
geoarches_lead_indices = {lead_hours: geoarches_lead_index(lead_hours) for lead_hours in LEAD_HOURS}
selected_mymodel_leads = sorted(set(mymodel_lead_indices.values()))
selected_geoarches_leads = sorted(set(geoarches_lead_indices.values()))
mymodel_local_lead_indices = {
    lead_hours: selected_mymodel_leads.index(global_idx)
    for lead_hours, global_idx in mymodel_lead_indices.items()
}
geoarches_local_lead_indices = {
    lead_hours: selected_geoarches_leads.index(global_idx)
    for lead_hours, global_idx in geoarches_lead_indices.items()
}

def main() -> None:
    nrows = len(TARGETS)
    ncols = len(LEAD_HOURS)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(8.6 * ncols, 6.4 * nrows),
        dpi=300,
        sharex=True,
        sharey="row",
    )
    axes = np.atleast_2d(axes)

    line_styles = {
        "truth": {"label": "Truth", "color": "black", "lw": 3.5},
        "mymodel": {"label": "XuanJi-Det", "color": "#1B9E77", "lw": 3.0, "linestyle": "-."},
        "flow_mean": {"label": "XuanJi-EnsMean", "color": "#6A3D9A", "lw": 2.8, "linestyle": "--"},
        "flow_member0": {"label": "XuanJi-EnsMember0", "color": "#E7298A", "lw": 2.8, "linestyle": ":"},
        "flow_nemb512_seed1": {"label": "XuanJi-nemb512-EnsMean", "color": "#193E8F", "lw": 2.8, "linestyle": "-"},
        "flow_nemb512_seed1_member0": {"label": "XuanJi-nemb512-Member0", "color": "#55B7E6", "lw": 2.8, "linestyle": "--"},
        "geoarches_det": {"label": "XuanJi-GeoArchesDet", "color": "#D95F02", "lw": 2.8, "linestyle": "-"},
        "geoarches": {"label": "ArchWeather block16 Rope", "color": "#18B7BC", "lw": 3.0, "linestyle": "-"},
    }

    for i, target in enumerate(TARGETS):
        var_name = str(target["var_name"])
        level_value = target.get("level")
        label = target.get("label")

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
        geoarches_block = select_geoarches_block(ds_geoarches, var_name, level_value).isel(lead_time=selected_geoarches_leads)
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
        geoarches_np, geoarches_lat = _load_forecast_numpy(
            geoarches_block,
            time_dim="start_time",
            geoarches=True,
        )

        for j, lead_hours in enumerate(LEAD_HOURS):
            ax = axes[i, j]
            plan = lead_plans[lead_hours]
            packed_lead_idx = mymodel_local_lead_indices[lead_hours]
            geoarches_lead_idx = geoarches_local_lead_indices[lead_hours]

            truth_slice = truth_np[plan["truth_indices"], :, :]
            mymodel_slice = mymodel_np[plan["init_indices"], packed_lead_idx, :, :]
            flow_mean_slice = flow_mean_np[plan["init_indices"], packed_lead_idx, :, :]
            flow_member0_slice = flow_member0_np[plan["init_indices"], packed_lead_idx, :, :]
            flow_nemb512_seed1_slice = flow_nemb512_seed1_np[
                plan["init_indices"],
                packed_lead_idx,
                :,
                :,
            ]
            flow_nemb512_seed1_member0_slice = flow_nemb512_seed1_member0_np[
                plan["init_indices"],
                packed_lead_idx,
                :,
                :,
            ]
            geoarches_det_slice = geoarches_det_np[plan["init_indices"], packed_lead_idx, :, :]
            geoarches_slice = geoarches_np[plan["init_indices"], geoarches_lead_idx, :, :]

            truth_k, truth_spec = zonal_power_spectrum_numpy(
                truth_slice,
                lat_values=truth_lat,
                remove_time_mean=REMOVE_TIME_MEAN,
                weight_lat=WEIGHT_LAT,
            )
            mymodel_k, mymodel_spec = zonal_power_spectrum_numpy(
                mymodel_slice,
                lat_values=mymodel_lat,
                remove_time_mean=REMOVE_TIME_MEAN,
                weight_lat=WEIGHT_LAT,
            )
            flow_mean_k, flow_mean_spec = zonal_power_spectrum_numpy(
                flow_mean_slice,
                lat_values=flow_mean_lat,
                remove_time_mean=REMOVE_TIME_MEAN,
                weight_lat=WEIGHT_LAT,
            )
            flow_member0_k, flow_member0_spec = zonal_power_spectrum_numpy(
                flow_member0_slice,
                lat_values=flow_member0_lat,
                remove_time_mean=REMOVE_TIME_MEAN,
                weight_lat=WEIGHT_LAT,
            )
            flow_nemb512_seed1_k, flow_nemb512_seed1_spec = zonal_power_spectrum_numpy(
                flow_nemb512_seed1_slice,
                lat_values=flow_nemb512_seed1_lat,
                remove_time_mean=REMOVE_TIME_MEAN,
                weight_lat=WEIGHT_LAT,
            )
            (
                flow_nemb512_seed1_member0_k,
                flow_nemb512_seed1_member0_spec,
            ) = zonal_power_spectrum_numpy(
                flow_nemb512_seed1_member0_slice,
                lat_values=flow_nemb512_seed1_member0_lat,
                remove_time_mean=REMOVE_TIME_MEAN,
                weight_lat=WEIGHT_LAT,
            )
            geoarches_det_k, geoarches_det_spec = zonal_power_spectrum_numpy(
                geoarches_det_slice,
                lat_values=geoarches_det_lat,
                remove_time_mean=REMOVE_TIME_MEAN,
                weight_lat=WEIGHT_LAT,
            )
            geoarches_k, geoarches_spec = zonal_power_spectrum_numpy(
                geoarches_slice,
                lat_values=geoarches_lat,
                remove_time_mean=REMOVE_TIME_MEAN,
                weight_lat=WEIGHT_LAT,
            )
            if not (
                np.allclose(truth_k, mymodel_k)
                and np.allclose(truth_k, flow_mean_k)
                and np.allclose(truth_k, flow_member0_k)
                and np.allclose(truth_k, flow_nemb512_seed1_k)
                and np.allclose(truth_k, flow_nemb512_seed1_member0_k)
                and np.allclose(truth_k, geoarches_det_k)
                and np.allclose(truth_k, geoarches_k)
            ):
                raise ValueError("Wavenumber grids differ across datasets; cannot compare directly.")

            spectra = {
                "truth": truth_spec,
                "mymodel": mymodel_spec,
                "flow_mean": flow_mean_spec,
                "flow_member0": flow_member0_spec,
                "flow_nemb512_seed1": flow_nemb512_seed1_spec,
                "flow_nemb512_seed1_member0": flow_nemb512_seed1_member0_spec,
                "geoarches_det": geoarches_det_spec,
                "geoarches": geoarches_spec,
            }
            if NORMALIZE_BY_TRUTH:
                for key in (
                    "mymodel",
                    "flow_mean",
                    "flow_member0",
                    "flow_nemb512_seed1",
                    "flow_nemb512_seed1_member0",
                    "geoarches_det",
                    "geoarches",
                ):
                    spectra[key] = spectra[key] / spectra["truth"]
                spectra["truth"] = spectra["truth"] / spectra["truth"]

            wavelength = (2.0 * np.pi / truth_k)[::-1]
            for key, style in line_styles.items():
                values = spectra[key][::-1]
                ax.plot(wavelength, values, **style)

            if NORMALIZE_BY_TRUTH:
                ax.axhline(1.0, color="black", lw=1.0, alpha=0.4)

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="both", ls="--", alpha=0.25)
            xmin = float(np.nanmin(wavelength))
            xmax = float(np.nanmax(wavelength))
            ax.set_xlim(xmax, xmin)
            ax.set_xticks(wavelength_xticks(wavelength))
            ax.tick_params(axis="both", which="major", labelsize=18)

            if i == 0:
                panel = chr(ord("a") + j)
                ax.set_title(f"({panel}) {lead_title(lead_hours)}", fontweight="bold", loc="left", pad=10)
            if j == 0:
                ylabel = "Power / Truth Power" if NORMALIZE_BY_TRUTH else "Power"
                ax.set_ylabel(f"{target_title(var_name, level_value, label)}\n{ylabel}")
            if i == nrows - 1:
                ax.set_xlabel("Zonal Wavelength")

            ax.get_xaxis().set_major_formatter(
                FuncFormatter(log10_tick_label)
            )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=8, frameon=False, bbox_to_anchor=(0.5, 1.02))
    plt.suptitle("Spatial Power Spectrum: Truth vs det / flow / GeoArchesDet / ArchWeather", y=1.06, fontweight="bold")
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    if SAVE_FIG:
        plt.savefig(SAVE_PATH, dpi=200, bbox_inches="tight")
        print(f"Saved figure to: {SAVE_PATH}")


if __name__ == "__main__":
    main()
