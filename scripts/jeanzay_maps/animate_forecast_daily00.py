"""Render one packed XuanJi forecast at daily 00 UTC, without Cartopy or network access.

The adjacent ne_110m_coastline.npz contains Natural Earth 1:110m coastline
coordinates (public domain, https://www.naturalearthdata.com/).
"""
import argparse
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import xarray as xr

WORK = Path(os.environ.get("WORK", Path.cwd()))
DATA = Path(os.environ.get("DATA_DIR", WORK / "data/more_level_data"))
ROOT = Path(os.environ.get("OUT_DIR", WORK / "XuanJi/data"))
DEFAULT_RUN = "XuanJi_det_swin_1p5_001_365days_v3"
# title, units, colormap, lower bound, upper bound, additive conversion
STYLES = {
    ("geopotential", 500): ("GH500", "m² s⁻²", "coolwarm", 50000, 60000, 0),
    ("2m_temperature", None): ("T2m", "°C", "coolwarm", -25, 25, -273.15),
    ("u_component_of_wind", 250): ("U250", "m s⁻¹", "coolwarm", -60, 60, 0),
    ("specific_humidity", 700): ("Q700", "kg kg⁻¹", "YlGnBu", 0, .02, 0),
}
SURFACE = {"2m_temperature", "10m_u_component_of_wind",
           "10m_v_component_of_wind", "mean_sea_level_pressure"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--forecast-path", type=Path, default=ROOT / "forecasts" /
                   os.environ.get("FORECAST_NAME", DEFAULT_RUN) / "forecast.zarr")
    p.add_argument("--era5-path", type=Path, default=DATA / "wb2_test_same_arch_240_121_t1.zarr")
    p.add_argument("--forecast-only", action="store_true", help="Omit the ERA5 panel.")
    p.add_argument("--clim-path", type=Path, help="Add a day-of-year/hour climatology panel.")
    p.add_argument("--label", default="XuanJi")
    p.add_argument("--init-time", default="2020-01-01 00:00:00")
    p.add_argument("--var-name", default="geopotential")
    p.add_argument("--height", action="store_true", help="Convert geopotential to height in metres.")
    p.add_argument("--require-days", type=int, help="Require every daily lead from day 1 through N.")
    p.add_argument("--level", type=int, help="Exact pressure level in hPa, default 500 for geopotential.")
    p.add_argument("--vmin", type=float)
    p.add_argument("--vmax", type=float)
    p.add_argument("--unit")
    p.add_argument("--cmap")
    p.add_argument("--fps", type=float, default=6)
    p.add_argument("--max-frames", type=int, help="Limit to the first N daily frames for testing.")
    p.add_argument("--ffmpeg-path")
    p.add_argument("--output", type=Path, help="MP4 path. A first-frame PNG is also written.")
    a = p.parse_args()
    if a.forecast_path.suffix != ".zarr":
        a.forecast_path /= "forecast.zarr"
    if a.var_name == "geopotential" and a.level is None:
        a.level = 500
    if a.height and a.var_name != "geopotential":
        p.error("--height requires geopotential")
    if (a.var_name in SURFACE) != (a.level is None):
        p.error("Use --level only for pressure-level fields. It is required for those fields.")
    if a.fps <= 0 or (a.max_frames is not None and a.max_frames < 1):
        p.error("--fps and --max-frames must be positive.")
    if (a.var_name, a.level) not in STYLES and None in (a.vmin, a.vmax):
        p.error("For other fields provide --vmin and --vmax in plotted units.")
    if a.output and a.output.suffix.lower() != ".mp4":
        p.error("--output must end in .mp4")
    return a


def field(path, key, a):
    if not path.is_dir():
        raise FileNotFoundError(f"{path} missing. Check --forecast-path, --era5-path or --clim-path.")
    print(f"Reading {key} from {path}", flush=True)
    ds = xr.open_zarr(path, chunks=None, consolidated=None)
    arr = ds[key].sel(var_name=a.var_name)
    return arr.isel(level=0) if a.level is None else arr.sel(level=a.level)


def get_frame(arr, index, offset):
    # Sort after loading just this frame, including grids with descending latitude.
    frame = arr.isel(index).transpose("latitude", "longitude").load()
    lon = (frame.longitude.values + 180) % 360 - 180
    lat = frame.latitude.values
    ix, iy = np.argsort(lon), np.argsort(lat)
    grid = (lat[iy], lon[ix])
    values = np.asarray(frame.values, dtype=np.float32)[np.ix_(iy, ix)] + offset
    return grid, np.ma.masked_invalid(values)


def render(a):
    init = pd.Timestamp(a.init_time)
    forecast = field(a.forecast_path, "truth", a).sel(init_time=init)
    if "ensemble" in forecast.dims:
        forecast = forecast.isel(ensemble=0)
    leads = pd.TimedeltaIndex(forecast.lead_time.values)
    valid = init + leads
    daily = np.flatnonzero((valid == valid.normalize()) & (leads > pd.Timedelta(0)))
    if not len(daily) or not leads.is_monotonic_increasing or not leads.is_unique:
        raise ValueError("Expected increasing unique lead times with at least one 00 UTC forecast.")
    if len(daily) > 1 and not (valid[daily].diff()[1:] == pd.Timedelta(days=1)).all():
        raise ValueError("Missing daily lead times in forecast.")
    if a.require_days is not None and not leads[daily].equals(
            pd.timedelta_range("1D", periods=a.require_days, freq="1D")):
        raise ValueError(f"Expected daily forecasts from day 1 through {a.require_days}.")
    daily = daily[:a.max_frames]
    dates = valid[daily]
    print(f"{init} UTC | {len(dates)} frames | {dates[0]} through {dates[-1]} UTC", flush=True)
    panels = [(a.label, forecast, {"lead_time": daily})]
    if not a.forecast_only:
        era = field(a.era5_path, "truth", a)
        panels.append(("ERA5", era, {"time": era.get_index("time").get_indexer(dates)}))
    if a.clim_path:
        clim = field(a.clim_path, "climatology", a)
        if "hour" in clim.dims:
            clim = clim.sel(hour=0)
        panels.append(("Climatology", clim, {
            "dayofyear": clim.get_index("dayofyear").get_indexer(dates.dayofyear)}))
    for label, _, indices in panels:
        for dim, idx in indices.items():
            if (idx < 0).any():
                raise ValueError(f"{label} lacks {dim} for {dates[idx < 0][0]} UTC")

    key = (a.var_name, a.level)
    title, unit, cmap, low, high, offset = STYLES.get(
        key, (a.var_name + (f" {a.level} hPa" if a.level else ""), "", "coolwarm", None, None, 0))
    if a.height:
        title, unit, low, high = f"Z{a.level}", "m", 4900, 6000
    low = a.vmin if a.vmin is not None else low
    high = a.vmax if a.vmax is not None else high
    if not low < high:
        raise ValueError("Expected vmin < vmax.")
    suffix = f"_{len(dates)}frames" if a.max_frames else ""
    suffix += "_era5" if not a.forecast_only else "_forecast"
    if a.clim_path:
        suffix += "_clim"
    target = a.output or a.forecast_path.parent / "animations" / (
        f"{title.replace(' ', '_')}_{init:%Y%m%d%H}_daily00{suffix}.mp4")
    target.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(target.parent / ".mplconfig"))
    os.environ.setdefault("XDG_CACHE_HOME", str(target.parent / ".cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    encoder = a.ffmpeg_path or shutil.which("ffmpeg")
    if not encoder:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
        except ImportError as exc:
            raise RuntimeError("Load ffmpeg, pass --ffmpeg-path or install imageio-ffmpeg.") from exc
        encoder = get_ffmpeg_exe()
    matplotlib.rcParams["animation.ffmpeg_path"] = encoder
    with np.load(Path(__file__).with_name("ne_110m_coastline.npz")) as data:
        coast = data["lonlat"]
    n = len(panels)
    width = {1: 14, 2: 19.2, 3: 24}[n]
    height = {1: 8.6, 2: 6.6, 3: 5.9}[n]
    fig, axes = plt.subplots(1, n, figsize=(width, height), dpi=100, squeeze=False)
    fig.subplots_adjust(left=.052, right=.985, bottom=.205, top=.828, wspace=.045)
    fig.suptitle(f"{title}     |     Init  {init:%Y-%m-%d %H} UTC", fontsize=20, y=.98)
    stamp = fig.text(.5, .902, "", ha="center", va="center", fontsize=16, color="#234663")
    palette = plt.get_cmap(a.cmap or cmap).copy()
    palette.set_bad("#858585")
    meshes = []
    reference_grid = None
    writer = FFMpegWriter(fps=a.fps, codec="libx264",
                          extra_args=["-crf", "17", "-pix_fmt", "yuv420p", "-threads", "4"])
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        movie = Path(tmp) / "movie.mp4"
        preview = Path(tmp) / "first.png"
        with writer.saving(fig, str(movie), 100):
            for i, date in enumerate(dates):
                stamp.set_text(f"Lead  +{leads[daily[i]] / pd.Timedelta(days=1):g} d"
                               f"      •      Valid  {date:%Y-%m-%d %H} UTC")
                for j, (label, arr, idx) in enumerate(panels):
                    grid, z = get_frame(arr, {k: v[i] for k, v in idx.items()}, offset)
                    if a.height:
                        z = z / 9.80665
                    if z.count() == 0:
                        raise ValueError(f"{label}: all values invalid at {date}. Check the store.")
                    if z.count() < z.size:
                        print(f"{label} {date}: {z.size-z.count()} invalid cells shown in grey.")
                    if i:
                        meshes[j].set_array(np.ma.column_stack((z, z[:, 0])).ravel())
                        continue
                    lat, lon = grid
                    if reference_grid is None:
                        reference_grid = grid
                    if not all(np.array_equal(x, y) for x, y in zip(grid, reference_grid)):
                        raise ValueError(f"{label} grid differs from forecast.")
                    ax = axes[0, j]
                    mesh = ax.pcolormesh(np.r_[lon, lon[0]+360], lat,
                                         np.ma.column_stack((z, z[:, 0])), shading="nearest",
                                         cmap=palette, vmin=low, vmax=high)
                    meshes.append(mesh)
                    ax.plot(*coast.T, color="#18293b", lw=.44)
                    ax.set_xticks([-120, -60, 0, 60, 120], ["120°W","60°W","0°","60°E","120°E"])
                    ax.set_yticks([-60,-30,0,30,60], ["60°S","30°S","0°","30°N","60°N"])
                    ax.tick_params(labelsize=12, labelleft=j == 0, length=0, pad=6)
                    ax.set(xlim=(-180,180), ylim=(-90,90))
                    ax.grid(ls=":", lw=.55, color="#243449", alpha=.55)
                    ax.text(.015,.965,label, transform=ax.transAxes, va="top", fontsize=16,
                            weight="bold", color="#152b42", bbox=dict(fc="white", ec="none", alpha=.9))
                if i == 0:
                    bar = fig.colorbar(meshes[0], cax=fig.add_axes([.225,.094,.55,.028]),
                                       orientation="horizontal", extend="both")
                    bar.set_label(a.unit or unit, fontsize=14)
                    bar.ax.tick_params(labelsize=12)
                    fig.savefig(preview, dpi=100)
                writer.grab_frame()
                if i % 10 == 0 or i == len(dates)-1:
                    print(f"{i+1}/{len(dates)}   {date}", flush=True)
        movie.replace(target)
        preview.replace(target.with_suffix(".png"))
    plt.close(fig)
    print(f"Saved {target} and {target.with_suffix('.png')}")


if __name__ == "__main__":
    render(parse_args())
