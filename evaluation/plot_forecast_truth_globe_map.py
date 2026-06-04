#!/usr/bin/env python
# coding: utf-8

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.gridspec import GridSpec

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER

from rmse_test_style import open_dataset_auto, select_forecast_var, select_truth_var


TRUTH_DATA_PATH = Path("/net/libre/camelot/chaopeng.ji/data/more_level_val_data/wb2_test_same_arch_64_32.zarr")
MYMODEL_FORECAST_PATH = Path(
    "/cerea_raid/users/chaopeng.ji/workspace/GenWeaModel/MyModel/data/forecasts/det_forecast_001/forecast.zarr"
)
FLOW_MEAN_FORECAST_PATH = Path(
    "/cerea_raid/users/chaopeng.ji/workspace/GenWeaModel/MyModel/data/forecasts/crps_flow_forecast_ens10_seed1_fp32_mean/forecast.zarr"
)
FLOW_MEMBER0_FORECAST_PATH = Path(
    "/cerea_raid/users/chaopeng.ji/workspace/GenWeaModel/MyModel/data/forecasts/crps_flow_forecast_ens10_seed1_fp32_member0/forecast.zarr"
)
GEOARCHES_FORECAST_PATH = Path("/net/libre/camelot/chaopeng.ji/geoarches-32-64/geoarches/forecast_output_det.zarr")

LEAD_STEP_HOURS = 6
GEOARCHES_FIRST_LEAD_HOURS = 6
ROW_LABELS = ["Truth", "XuanJi-Det", "CRPS-XuanJi-EnsMean", "CRPS-XuanJi-EnsMember0", "ArchWeather"]

PRESET_STYLE = {
    ("geopotential", 500.0): {
        "title": "GH500",
        "cmap": "coolwarm",
        "vmin": 50000.0,
        "vmax": 60000.0,
        "unit": "m$^2$ s$^{-2}$",
    },
    ("2m_temperature", None): {
        "title": "T2m",
        "cmap": "coolwarm",
        "vmin": -25.0,
        "vmax": 25.0,
        "unit": "°C",
        "convert": lambda x: x - 273.15,
    },
    ("u_component_of_wind", 250.0): {
        "title": "U250",
        "cmap": "coolwarm",
        "vmin": -60.0,
        "vmax": 60.0,
        "unit": "m s$^{-1}$",
    },
    ("specific_humidity", 700.0): {
        "title": "Q700",
        "cmap": "YlGnBu",
        "vmin": 0.0,
        "vmax": 0.02,
        "unit": "kg kg$^{-1}$",
    },
}

# ============================================================
# User settings
# ============================================================
VAR_NAME = os.environ.get("PLOT_VAR_NAME", "geopotential")
LEVEL_TEXT = os.environ.get("PLOT_LEVEL_VALUE", "500")
LEVEL_VALUE = None if LEVEL_TEXT.strip().lower() in {"", "none", "surface"} else float(LEVEL_TEXT)
START_TIME_INDEX = int(os.environ.get("PLOT_START_TIME_INDEX", "0"))
LEAD_HOURS = [int(x) for x in os.environ.get("PLOT_LEAD_HOURS", "6,24,72,120").split(",") if x.strip()]
SAVE_DIR = os.environ.get("PLOT_SAVE_DIR", ".")

TITLE_OVERRIDE = os.environ.get("PLOT_TITLE")
CMAP_OVERRIDE = os.environ.get("PLOT_CMAP")
UNIT_OVERRIDE = os.environ.get("PLOT_UNIT")
CONVERT_MODE = os.environ.get("PLOT_CONVERT", "auto").strip().lower()

_vmin_text = os.environ.get("PLOT_VMIN")
_vmax_text = os.environ.get("PLOT_VMAX")
VMIN_OVERRIDE = None if _vmin_text is None or _vmin_text.strip() == "" else float(_vmin_text)
VMAX_OVERRIDE = None if _vmax_text is None or _vmax_text.strip() == "" else float(_vmax_text)


def _safe_name(text: str) -> str:
    return (
        str(text)
        .replace(" ", "_")
        .replace("/", "_")
        .replace("+", "plus")
        .replace("(", "")
        .replace(")", "")
    )


def _level_suffix(level_value: float | None) -> str:
    if level_value is None:
        return "surface"
    if float(level_value).is_integer():
        return str(int(level_value))
    return str(level_value)


def _to_lat_lon(field: xr.DataArray) -> xr.DataArray:
    lat_name = "latitude" if "latitude" in field.dims else "lat"
    lon_name = "longitude" if "longitude" in field.dims else "lon"
    return field.transpose(lat_name, lon_name)


def _convert_factory(name: str):
    if name == "none":
        return None
    if name == "kelvin_to_celsius":
        return lambda x: x - 273.15
    raise ValueError(f"Unsupported convert option: {name}")


def _get_plot_style(var_name: str, level_value: float | None) -> dict:
    style = dict(PRESET_STYLE.get((var_name, level_value), {}))
    style.setdefault("title", f"{var_name}@{_level_suffix(level_value)}")
    style.setdefault("cmap", "coolwarm")
    style.setdefault("unit", "")

    if TITLE_OVERRIDE is not None:
        style["title"] = TITLE_OVERRIDE
    if CMAP_OVERRIDE is not None:
        style["cmap"] = CMAP_OVERRIDE
    if VMIN_OVERRIDE is not None:
        style["vmin"] = VMIN_OVERRIDE
    if VMAX_OVERRIDE is not None:
        style["vmax"] = VMAX_OVERRIDE
    if UNIT_OVERRIDE is not None:
        style["unit"] = UNIT_OVERRIDE

    if CONVERT_MODE != "auto":
        convert_fn = _convert_factory(CONVERT_MODE)
        if convert_fn is None:
            style.pop("convert", None)
        else:
            style["convert"] = convert_fn
    return style


def _apply_convert(values: np.ndarray, style: dict) -> np.ndarray:
    convert = style.get("convert")
    if convert is None:
        return values
    return convert(values)


def _truth_field(
    ds_truth: xr.Dataset,
    *,
    var_name: str,
    level_value: float | None,
    valid_time: np.datetime64,
) -> xr.DataArray:
    da_truth = select_truth_var(ds_truth, var_name, level_value)
    truth_times = pd.DatetimeIndex(pd.to_datetime(da_truth["time"].values))
    truth_idx = truth_times.get_indexer([pd.to_datetime(valid_time)])
    if truth_idx[0] < 0:
        raise IndexError(f"Valid time {valid_time} not found in truth dataset for {var_name}.")
    return _to_lat_lon(da_truth.isel(time=int(truth_idx[0])))


def _packed_forecast_field(
    ds_forecast: xr.Dataset,
    *,
    var_name: str,
    level_value: float | None,
    start_index: int,
    lead_hours: int,
    dataset_label: str,
) -> tuple[xr.DataArray, np.datetime64, np.datetime64]:
    da = select_forecast_var(ds_forecast, var_name, level_value)
    if start_index < 0 or start_index >= da.sizes["init_time"]:
        raise IndexError(f"start_index={start_index} out of range for {dataset_label}.")

    lead_coord_hours = (
        pd.to_timedelta(da["lead_time"].values) / np.timedelta64(1, "h")
    ).astype(np.int64)
    matches = np.where(lead_coord_hours == int(lead_hours))[0]
    if len(matches) != 1:
        raise ValueError(
            f"{dataset_label} does not contain lead_hours={lead_hours}. "
            f"Available={lead_coord_hours.tolist()}"
        )
    lead_idx = int(matches[0])
    init_time = pd.to_datetime(da["init_time"].values[start_index]).to_datetime64()
    valid_time = (pd.to_datetime(init_time) + pd.Timedelta(hours=lead_hours)).to_datetime64()
    field = _to_lat_lon(da.isel(init_time=start_index, lead_time=lead_idx))
    return field, init_time, valid_time


def _mymodel_field(
    ds_forecast: xr.Dataset,
    *,
    var_name: str,
    level_value: float | None,
    start_index: int,
    lead_hours: int,
) -> tuple[xr.DataArray, np.datetime64, np.datetime64]:
    return _packed_forecast_field(
        ds_forecast,
        var_name=var_name,
        level_value=level_value,
        start_index=start_index,
        lead_hours=lead_hours,
        dataset_label="XuanJi-Det forecast",
    )


def _geoarches_field(
    ds_forecast: xr.Dataset,
    *,
    var_name: str,
    level_value: float | None,
    start_index: int,
    lead_hours: int,
) -> xr.DataArray:
    if var_name not in ds_forecast.data_vars:
        raise KeyError(f"{var_name!r} not found in GeoArches forecast.")

    da = ds_forecast[var_name]
    if start_index < 0 or start_index >= da.sizes["start_time"]:
        raise IndexError(f"start_index={start_index} out of range for GeoArches forecast.")

    lead_idx = int(lead_hours // LEAD_STEP_HOURS) - int(GEOARCHES_FIRST_LEAD_HOURS // LEAD_STEP_HOURS)
    if lead_idx < 0 or lead_idx >= da.sizes["lead_time"]:
        raise IndexError(
            f"lead_hours={lead_hours} maps to GeoArches lead_idx={lead_idx}, "
            f"but valid range is [0, {da.sizes['lead_time'] - 1}]"
        )

    if "surface_level" in da.dims:
        da = da.isel(surface_level=0, drop=True)
    elif "level" in da.dims:
        if level_value is None:
            raise ValueError(f"GeoArches variable {var_name!r} requires --level.")
        da = da.sel(level=level_value, method="nearest")

    field = da.isel(start_time=start_index, lead_time=lead_idx)
    if "latitude" in field.dims:
        lat_values = field["latitude"].values
        field = field.isel(latitude=slice(None, None, -1)).assign_coords(latitude=lat_values)
    if "longitude" in field.dims:
        field = field.roll(longitude=-(field.sizes["longitude"] // 2), roll_coords=False)
    return _to_lat_lon(field)


def _plot_panel(ax, field: xr.DataArray, style: dict, *, left_labels: bool, bottom_labels: bool):
    lat_name = "latitude" if "latitude" in field.coords else "lat"
    lon_name = "longitude" if "longitude" in field.coords else "lon"
    values = _apply_convert(field.values, style)
    pcm = ax.pcolormesh(
        field[lon_name].values,
        field[lat_name].values,
        values,
        transform=ccrs.PlateCarree(),
        shading="nearest",
        cmap=style["cmap"],
        vmin=style.get("vmin"),
        vmax=style.get("vmax"),
    )
    ax.add_feature(cfeature.COASTLINE, lw=0.25, zorder=10)
    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.25,
        color="gray",
        alpha=0.45,
        linestyle="--",
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = left_labels
    gl.bottom_labels = bottom_labels
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {"size": 10}
    gl.ylabel_style = {"size": 10}
    return pcm


def main() -> None:
    if not LEAD_HOURS:
        raise ValueError("LEAD_HOURS cannot be empty.")
    lead_hours_list = LEAD_HOURS
    style = _get_plot_style(VAR_NAME, LEVEL_VALUE)

    for path in (
        TRUTH_DATA_PATH,
        MYMODEL_FORECAST_PATH,
        FLOW_MEAN_FORECAST_PATH,
        FLOW_MEMBER0_FORECAST_PATH,
        GEOARCHES_FORECAST_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Required dataset not found: {path}")

    print("Loading datasets...")
    ds_truth = open_dataset_auto(TRUTH_DATA_PATH)
    ds_mymodel = open_dataset_auto(MYMODEL_FORECAST_PATH)
    ds_flow_mean = open_dataset_auto(FLOW_MEAN_FORECAST_PATH)
    ds_flow_member0 = open_dataset_auto(FLOW_MEMBER0_FORECAST_PATH)
    ds_geoarches = open_dataset_auto(GEOARCHES_FORECAST_PATH)

    nrows = len(ROW_LABELS)
    ncols = len(lead_hours_list)
    fig = plt.figure(figsize=(7.5 * ncols + 2.4, 5.4 * nrows + 1.4), dpi=250)
    gs = GridSpec(
        nrows=nrows,
        ncols=ncols + 1,
        figure=fig,
        width_ratios=[0.35] + [1] * ncols,
        hspace=0.18,
        wspace=0.04,
    )

    label_axes = []
    map_axes = [[None] * ncols for _ in range(nrows)]
    for irow, label in enumerate(ROW_LABELS):
        ax_lab = fig.add_subplot(gs[irow, 0])
        ax_lab.axis("off")
        ax_lab.text(0.5, 0.5, label, rotation=90, ha="center", va="center", fontsize=18)
        label_axes.append(ax_lab)
        for icol in range(ncols):
            ax = fig.add_subplot(gs[irow, icol + 1], projection=ccrs.PlateCarree())
            map_axes[irow][icol] = ax

    mappable = None
    init_time_any = None
    valid_times = []

    for icol, lead_hours in enumerate(lead_hours_list):
        mymodel_field, init_time, valid_time = _mymodel_field(
            ds_mymodel,
            var_name=VAR_NAME,
            level_value=LEVEL_VALUE,
            start_index=START_TIME_INDEX,
            lead_hours=lead_hours,
        )
        flow_mean_field, _, _ = _packed_forecast_field(
            ds_flow_mean,
            var_name=VAR_NAME,
            level_value=LEVEL_VALUE,
            start_index=START_TIME_INDEX,
            lead_hours=lead_hours,
            dataset_label="XuanJi-EnsMean forecast",
        )
        flow_member0_field, _, _ = _packed_forecast_field(
            ds_flow_member0,
            var_name=VAR_NAME,
            level_value=LEVEL_VALUE,
            start_index=START_TIME_INDEX,
            lead_hours=lead_hours,
            dataset_label="XuanJi-EnsMember0 forecast",
        )
        truth_field = _truth_field(
            ds_truth,
            var_name=VAR_NAME,
            level_value=LEVEL_VALUE,
            valid_time=valid_time,
        )
        geoarches_field = _geoarches_field(
            ds_geoarches,
            var_name=VAR_NAME,
            level_value=LEVEL_VALUE,
            start_index=START_TIME_INDEX,
            lead_hours=lead_hours,
        )
        init_time_any = init_time
        valid_times.append(valid_time)

        map_axes[0][icol].set_title(f"+{lead_hours} h", fontsize=18, pad=8)
        pcm = _plot_panel(
            map_axes[0][icol],
            truth_field,
            style,
            left_labels=icol == 0,
            bottom_labels=False,
        )
        _plot_panel(
            map_axes[1][icol],
            mymodel_field,
            style,
            left_labels=icol == 0,
            bottom_labels=False,
        )
        _plot_panel(
            map_axes[2][icol],
            flow_mean_field,
            style,
            left_labels=icol == 0,
            bottom_labels=False,
        )
        _plot_panel(
            map_axes[3][icol],
            flow_member0_field,
            style,
            left_labels=icol == 0,
            bottom_labels=False,
        )
        _plot_panel(
            map_axes[4][icol],
            geoarches_field,
            style,
            left_labels=icol == 0,
            bottom_labels=True,
        )
        if mappable is None:
            mappable = pcm

    cax = fig.add_axes([0.20, 0.05, 0.66, 0.028])
    cb = fig.colorbar(mappable, ax=[ax for row in map_axes for ax in row] + label_axes, cax=cax, orientation="horizontal")
    cb.set_label(style.get("unit", ""), fontsize=16)
    cb.ax.tick_params(labelsize=14)

    level_suffix = _level_suffix(LEVEL_VALUE)
    fig.suptitle(
        f"{style['title']} | init={pd.to_datetime(init_time_any):%Y-%m-%d %H:%M} | "
        f"start_idx={START_TIME_INDEX} | level={level_suffix}",
        fontsize=21,
        y=0.985,
    )

    save_dir = Path(SAVE_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_name = (
        f"forecast_truth_globe_map_{_safe_name(VAR_NAME)}_{_safe_name(level_suffix)}"
        f"_start{START_TIME_INDEX}_lead{'-'.join(str(x) for x in lead_hours_list)}.png"
    )
    out_path = save_dir / out_name
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    print("Valid times:", [str(pd.to_datetime(t)) for t in valid_times])


if __name__ == "__main__":
    main()
