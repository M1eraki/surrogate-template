from __future__ import annotations

import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[0]
MPLCONFIGDIR = SCRIPT_DIR / ".mplconfig"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from matplotlib.transforms import Bbox


DEFAULT_LOSS_TYPE = "lat_mse_simple"
LOSS_TYPE = os.environ.get("LOSS_TYPE", DEFAULT_LOSS_TYPE).strip().lower()
LOSS_TYPE_SUFFIX = LOSS_TYPE.replace("-", "_").replace(" ", "_")

# Plot settings
BASE_FONT_SIZE = 50
AXIS_LABEL_FONT_SIZE = 60
TARGET_TICK_FONT_SIZE = 60
TARGET_AXIS_LABEL_FONT_SIZE = 64
TARGET_TITLE_FONT_SIZE = 68
SUMMARY_TITLE_FONT_SIZE = 58
LEGEND_FONT_SIZE_TARGET = 64
LEGEND_FONT_SIZE_SUMMARY = 60
LINE_WIDTH = 6.5
MARKER_SIZE = 3.0
TARGET_FIGSIZE = (44.0, 22.0)
SUMMARY_FIGSIZE = (42.0, 22.0)
# Split ACC (A) and RMSE (B) target figures, 2 x 4 panels each, laid
# out in inches with the fonts of the split SAE response figures. Both
# share the width and panel columns, so they stack without offset; only
# RMSE (below when stacked) carries the lead-time axis labels and legend.
SPLIT_COLUMNS = 4
SPLIT_FONTS = {"heading": 210.0, "title": 182.0, "label": 200.0,
               "tick": 160.0, "legend": 192.0}
SPLIT_SIZES = {
    "width": 137.0, "left": 11.5, "right": 1.5, "col_gap": 12.0,
    "panel_height": 17.0, "row_gap": 4.8, "top": 8.2, "heading_y": 1.1,
    "axis_below": 6.2, "tick_below": 0.8, "legend_gap": 1.0,
    "legend_height": 4.6, "bottom": 1.0,
}
SPLIT_LINES = {"line": 24.0, "axis": 5.2, "tick_length": 32.0,
               "grid": 2.5}
# Metric, panel letter index, heading and whether the figure is the
# lower one of the stack (lead-time tick labels, axis label and legend).
SPLIT_GROUPS = (("acc", 0, "ACC", False), ("rmse", 1, "RMSE", True))
PLOT_DPI = 200
GRID_ALPHA = 0.18
LEGEND_COLUMNS = 4
LEAD_TIME_LABEL = "Lead Time (days)"
LEAD_TIME_TICKS_DAYS = np.arange(0.0, 10.0 + 1e-9, 2.0)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.6,
        "legend.frameon": False,
        "font.size": BASE_FONT_SIZE,
        "axes.labelsize": AXIS_LABEL_FONT_SIZE,
        "xtick.labelsize": BASE_FONT_SIZE,
        "ytick.labelsize": BASE_FONT_SIZE,
        "legend.fontsize": LEGEND_FONT_SIZE_TARGET,
    }
)

SUMMARY_CSV = Path(
    os.environ.get(
        "SUMMARY_CSV",
        str(
            REPO_ROOT
            / "data/forecasts/evaluation"
            / "metrics_test_style_multi_source_ensemble_variants_summary.csv"
        ),
    )
)
OUTPUT_RMSE_FIG_PATH = SCRIPT_DIR / f"rmse_test_style_multi_source_targets_{LOSS_TYPE_SUFFIX}.png"
OUTPUT_ACC_FIG_PATH = SCRIPT_DIR / f"acc_test_style_multi_source_targets_{LOSS_TYPE_SUFFIX}.png"
OUTPUT_COMBINED_TARGET_FIG_PATH = Path(
    SCRIPT_DIR
    / f"acc_rmse_test_style_multi_source_targets_{LOSS_TYPE_SUFFIX}.png"
)
OUTPUT_SPLIT_FIG_PATHS = {
    metric: OUTPUT_COMBINED_TARGET_FIG_PATH.with_name(
        f"{OUTPUT_COMBINED_TARGET_FIG_PATH.stem}_{chr(ord('A') + part)}"
        f"_{metric}.png"
    )
    for metric, part, *_ in SPLIT_GROUPS
}
OUTPUT_COMMON_AVG_FIG_PATH = SCRIPT_DIR / f"acc_rmse_test_style_multi_source_common_average_{LOSS_TYPE_SUFFIX}.png"
OUTPUT_DELTA_VS_ARCHWEATHER_FIG_PATH = Path(
    SCRIPT_DIR
    / f"acc_rmse_test_style_multi_source_common_average_delta_vs_archweather_{LOSS_TYPE_SUFFIX}.png"
)


def _science_panel_title(
    index: int,
    title: str,
    subpart: int | None = None,
) -> str:
    """Science-style bold panel label followed by the original title.

    Main panels are ``(A)``, ``(B)``, ... .  When ``subpart`` is given,
    zero-based lowercase suffixes produce ``(Aa)``, ``(Ab)``, ... .
    """
    if not 0 <= index < 26:
        raise ValueError("Panel index must be between 0 and 25.")
    label = chr(ord("A") + index)
    if subpart is not None:
        if not 0 <= subpart < 26:
            raise ValueError("Panel subpart must be between 0 and 25.")
        label += chr(ord("a") + subpart)
    return rf"$\mathbf{{({label})}}$ {title}"

TARGET_SPECS = [
    ("2m_temperature@surface", "T2m"),
    ("10m_u_component_of_wind@surface", "U10"),
    ("10m_v_component_of_wind@surface", "V10"),
    ("mean_sea_level_pressure@surface", "MSLP"),
    ("specific_humidity@700", "Q700"),
    ("temperature@500", "T500"),
    ("u_component_of_wind@250", "U250"),
    ("geopotential@500", "Z500"),
]

# Units of the physical fields used by the evaluator; no plot-time rescaling.
VARIABLE_UNITS = {
    "2m_temperature": "K",
    "temperature": "K",
    "10m_u_component_of_wind": r"m s$^{-1}$",
    "10m_v_component_of_wind": r"m s$^{-1}$",
    "u_component_of_wind": r"m s$^{-1}$",
    "mean_sea_level_pressure": "Pa",
    "specific_humidity": r"kg kg$^{-1}$",
    "geopotential": r"m$^2$ s$^{-2}$",
}

MODEL_ORDER = [
    "geoarches_det_rope_002_forecast",
    "det_forecast_001",
    # 1.5 degree Swin U-Net, scored on its own 1.5 degree grid.
    # "swin_unet_1p5_d1024_fp32",
]
EXCLUDED_MODELS = {
    "det_factorised_rope_forecast_001_fp32",
    "det_forecast_lonrope_fp32",
    "det_forecast_lon_circular_001_fp32",
    "swin_unet_1p5_d768_fp32",
    "flow_forecast_003_ens10",
    "flow_forecast_003_ens10_member0",
    "branch_det_forecast_001",
    "branch_det_forecast_001_bf256_fh1024",
    "geoarches_det_001_forecast",
    "same_arch_det_32b_forecast",
    "det_forecast_002",
    "crps_flow",
    "crps_flow_member0",
    "flow_forecast_003_ens10_noise05",
    "flow_forecast_003_ens10_noise05_member0",
    "flow_forecast_003_ens10_seed1",
    "flow_forecast_003_ens10_seed1_member0",
    "flow_forecast_003_ens10_seed1_fp32",
    "flow_forecast_003_ens10_seed1_fp32_member0",
    "crps_flow_forecast_ens10_seed1_fp32",
    "crps_flow_forecast_ens10_seed1_fp32_member0",
    "flow_forecast_nemb512_ens10_seed1",
    "flow_forecast_nemb512_ens10_seed1_member0",
    "det_crps_forecast_10ens_mean",
    "det_crps_forecast_10ens_member0",
    "det_crps_ens4_forecast_10ens_mean",
    "det_crps_ens4_forecast_10ens_member0",
}
BASELINE_MODEL = "geoarches_det_001_forecast"
MODEL_STYLES = {
    "det_factorised_rope_forecast_001_fp32": {
        "color": "#CC79A7",
        "label": "XuanJi-Det-FactorisedRoPE",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "det_forecast_lonrope_fp32": {
        "color": "#009E73",
        "label": "XuanJi-Det-LonRoPE",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "det_forecast_lon_circular_001_fp32": {
        "color": "#0072B2",
        "label": "XuanJi-Det-LonCircular",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "det_forecast_001": {
        "color": "#B64342",
        "label": "XuanJi",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "swin_unet_1p5_d768_fp32": {
        "color": "#E69F00",
        "label": "XuanJi-Det-1.5° d768",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "swin_unet_1p5_d1024_fp32": {
        "color": "#009E73",
        "label": "XuanJi-Det-1.5° d1024",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    # "det_forecast_002": {
    #     "color": "#377EB8",
    #     "label": "XuanJi-Det-002",
    #     "linestyle": "-.",
    #     "marker": "o",
    #     "linewidth": LINE_WIDTH,
    #     "markersize": MARKER_SIZE,
    # },
    "geoarches_det_001_forecast": {
        "color": "#0F4D92",
        "label": "ArchesWeather-Det",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "geoarches_det_rope_002_forecast": {
        "color": "#0F4D92",
        "label": "ArchesWeather",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "flow_forecast_003_ens10": {
        "color": "#4E9550",
        "label": "XuanJi-EnsMean",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "flow_forecast_003_ens10_member0": {
        "color": "#4E9550",
        "label": "XuanJi-EnsMember0",
        "linestyle": "-.",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "det_crps_forecast_10ens_mean": {
        "color": "#D95F02",
        "label": "XuanJi-DetCRPS-EnsMean",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "det_crps_forecast_10ens_member0": {
        "color": "#D95F02",
        "label": "XuanJi-DetCRPS-Member0",
        "linestyle": ":",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "det_crps_ens4_forecast_10ens_mean": {
        "color": "#5E15DC8F",
        "label": "XuanJi-DetCRPS-EnsMean-ens4",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "det_crps_ens4_forecast_10ens_member0": {
        "color": "#5E15DC8F",
        "label": "XuanJi-DetCRPS-Member0-ens4",
        "linestyle": ":",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "crps_flow": {
        "color": "#A6761D",
        "label": "XuanJi-CRPS-EnsMean",
        "linestyle": "--",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "crps_flow_member0": {
        "color": "#666666",
        "label": "XuanJi-CRPS-EnsMember0",
        "linestyle": ":",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "crps_flow_forecast_ens10_seed1_fp32": {
        "color": "#7570B3",
        "label": "XuanJi-CRPS-EnsMean-seed1-fp32",
        "linestyle": "--",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "crps_flow_forecast_ens10_seed1_fp32_member0": {
        "color": "#66A61E",
        "label": "XuanJi-CRPS-EnsMember0-seed1-fp32",
        "linestyle": ":",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "flow_forecast_003_ens10_noise05": {
        "color": "#A6761D",
        "label": "XuanJi-EnsMean-noise1.05",
        "linestyle": "--",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "flow_forecast_003_ens10_noise05_member0": {
        "color": "#666666",
        "label": "XuanJi-EnsMember0-noise1.05",
        "linestyle": ":",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "flow_forecast_003_ens10_seed1": {
        "color": "#B15928",
        "label": "XuanJi-EnsMean-seed1",
        "linestyle": "--",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "flow_forecast_003_ens10_seed1_member0": {
        "color": "#33A02C",
        "label": "XuanJi-EnsMember0-seed1",
        "linestyle": ":",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "flow_forecast_003_ens10_seed1_fp32": {
        "color": "#1F78B4",
        "label": "XuanJi-EnsMean-seed1-fp32",
        "linestyle": "--",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "flow_forecast_003_ens10_seed1_fp32_member0": {
        "color": "#E6AB02",
        "label": "XuanJi-EnsMember0-seed1-fp32",
        "linestyle": ":",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "flow_forecast_nemb512_ens10_seed1": {
        "color": "#E6AB02",
        "label": "XuanJi-EnsMean-nemb512",
        "linestyle": "--",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "flow_forecast_nemb512_ens10_seed1_member0": {
        "color": "#1F78B4",
        "label": "XuanJi-EnsMember0-nemb512",
        "linestyle": ":",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
}


def _legend_bottom(base: float, per_row: float, n_labels: int) -> float:
    r'''
    Figure fraction kept below the axes for a bottom legend.

    Parameters
    ----------
    base : float
        Fraction for a one-row legend.
    per_row : float
        Extra fraction for every further row.
    n_labels : int
        Legend entries, ``LEGEND_COLUMNS`` per row.

    Returns
    -------
    float
        ``base`` for up to one row, more for longer legends.

    Examples
    --------
    >>> _legend_bottom(0.06, 0.05, 4), _legend_bottom(0.06, 0.05, 6)
    (0.06, 0.11)
    '''
    rows = max(1, -(-int(n_labels) // LEGEND_COLUMNS))
    return round(base + per_row * (rows - 1), 4)


def _load_multi_source_summary(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Summary csv not found: {path}")
    df = pd.read_csv(path)
    required = {"forecast_name", "var_level", "lead_time_hours", "acc", "rmse"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Multi-source summary csv missing required columns: {sorted(missing)}")
    df = df[["forecast_name", "var_level", "lead_time_hours", "acc", "rmse"]].copy()
    df["forecast_name"] = df["forecast_name"].astype(str)
    df["var_level"] = df["var_level"].astype(str)
    df["lead_time_hours"] = pd.to_numeric(df["lead_time_hours"], errors="coerce")
    df["acc"] = pd.to_numeric(df["acc"], errors="coerce")
    df["rmse"] = pd.to_numeric(df["rmse"], errors="coerce")
    return df


def _ordered_sources_from_summary(
    df: pd.DataFrame,
    requested_sources: str | None = None,
) -> list[str]:
    all_available = set(
        df["forecast_name"].dropna().astype(str).unique().tolist()
    )
    requested = []
    if requested_sources:
        requested = list(dict.fromkeys(
            name.strip() for name in requested_sources.split(",")
            if name.strip()
        ))
    if requested:
        missing = [name for name in requested if name not in all_available]
        if missing:
            raise ValueError(
                "FORECAST_NAMES contains sources absent from the summary CSV: "
                f"{missing}"
            )
        return requested
    available = all_available - EXCLUDED_MODELS
    return [src for src in MODEL_ORDER if src in available]


def _load_mymodel_summary(
    path: Path,
    source_name: str = "det_forecast_001",
    plot_name: str = "MyModel",
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"MyModel summary csv not found: {path}")
    df = _load_multi_source_summary(path)
    df = df[df["forecast_name"] == source_name].copy()
    if df.empty:
        raise RuntimeError(
            f"No rows found for MyModel source '{source_name}' in summary csv: {path}"
        )
    df["forecast_name"] = plot_name
    df = _add_lead0_rows(df, forecast_name=plot_name)
    return df


def _add_lead0_rows(df_in: pd.DataFrame, forecast_name: str) -> pd.DataFrame:
    rows = []
    for var_level in sorted(df_in["var_level"].unique().tolist()):
        sub = df_in[df_in["var_level"] == var_level]
        if sub.empty:
            continue
        if np.isclose(sub["lead_time_hours"].to_numpy(dtype=np.float64), 0.0).any():
            continue
        rows.append(
            {
                "forecast_name": forecast_name,
                "var_level": var_level,
                "lead_time_hours": 0.0,
                "acc": 1.0,
                "rmse": 0.0,
            }
        )
    if not rows:
        return df_in
    return pd.concat([df_in, pd.DataFrame(rows)], ignore_index=True)


def _load_geoarches_summary(path: Path, forecast_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"GeoArches summary csv not found: {path}")
    df = pd.read_csv(path)
    required = {"var_level", "lead_time_hours", "acc", "rmse"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"GeoArches summary csv missing required columns: {sorted(missing)}")
    df = df[["var_level", "lead_time_hours", "acc", "rmse"]].copy()
    df["forecast_name"] = forecast_name
    df["var_level"] = df["var_level"].astype(str)
    df["lead_time_hours"] = pd.to_numeric(df["lead_time_hours"], errors="coerce")
    df["acc"] = pd.to_numeric(df["acc"], errors="coerce")
    df["rmse"] = pd.to_numeric(df["rmse"], errors="coerce")
    df = _add_lead0_rows(df, forecast_name=forecast_name)
    return df


def _build_plot_dataframe(*frames: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["forecast_name", "var_level", "lead_time_hours"]).reset_index(drop=True)
    return df


def _aggregate_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["rmse", "acc"]
    grouped = (
        df.groupby(["forecast_name", "var_level", "lead_time_hours"], as_index=False)[metric_cols]
        .mean()
        .sort_values(["forecast_name", "var_level", "lead_time_hours"])
        .reset_index(drop=True)
    )
    return grouped


def _force_lead0_acc_to_one_when_rmse_zero(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    mask = (
        ~df["forecast_name"].astype(str).str.startswith("ArchWeather")
        & np.isclose(df["lead_time_hours"].to_numpy(dtype=np.float64), 0.0)
        & np.isclose(df["rmse"].to_numpy(dtype=np.float64), 0.0)
    )
    df.loc[mask, "acc"] = 1.0
    return df


def _common_var_levels(df: pd.DataFrame, sources: list[str]) -> list[str]:
    common = None
    for src in sources:
        src_vars = set(df.loc[df["forecast_name"] == src, "var_level"].dropna().astype(str).unique().tolist())
        common = src_vars if common is None else (common & src_vars)
    return sorted(common) if common is not None else []


def _plot_one_series(ax, sub: pd.DataFrame, src: str, metric: str) -> None:
    style = MODEL_STYLES.get(src, {})
    kwargs = {
        "color": style.get("color"),
        "label": style.get("label", src),
        "linestyle": style.get("linestyle", "-"),
        "linewidth": style.get("linewidth", LINE_WIDTH),
    }
    if "zorder" in style:
        kwargs["zorder"] = style["zorder"]
    ax.plot(sub["lead_time_hours"].to_numpy(dtype=np.float64) / 24.0, sub[metric].to_numpy(), **kwargs)


def _format_metric_axis(ax, metric: str, *, acc_ticks: tuple[float, ...] = (0.50, 0.75, 1.00)) -> None:
    """Use consistent ACC tick labels without clipping lower skill values."""
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.5", linewidth=0.8, alpha=GRID_ALPHA)
    ax.tick_params(direction="out", length=8, width=1.6, pad=9)
    if metric == "acc":
        ax.set_yticks(acc_ticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))


def _legend_cropped_bbox(fig) -> Bbox:
    """Trim only the canvas below the legend, keeping a small bottom margin."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bottom = 0.0
    if fig.legends:
        bottom = min(
            legend.get_window_extent(renderer).transformed(
                fig.dpi_scale_trans.inverted()
            ).y0
            for legend in fig.legends
        ) - 0.04
    return Bbox.from_extents(
        0.0, bottom, fig.get_figwidth(), fig.get_figheight(),
    )


def _plot_targets_2x2(df: pd.DataFrame, metric: str, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=TARGET_FIGSIZE, squeeze=False)
    axes_flat = axes.ravel()
    for i, (var_level, title) in enumerate(TARGET_SPECS):
        ax = axes_flat[i]
        row_idx = i // 4
        sub_var = df[df["var_level"] == var_level].copy()
        for src in MODEL_ORDER:
            sub = sub_var[sub_var["forecast_name"] == src].sort_values("lead_time_hours")
            if sub.empty:
                continue
            _plot_one_series(ax, sub, src, metric)
        ax.set_title(
            _science_panel_title(0 if metric == "acc" else 1, title, subpart=i), loc="left",
            fontsize=TARGET_TITLE_FONT_SIZE, fontweight="bold",
        )
        if row_idx == 1:
            ax.set_xlabel(LEAD_TIME_LABEL,
                          fontsize=TARGET_AXIS_LABEL_FONT_SIZE)
        else:
            ax.set_xlabel("")
            ax.tick_params(axis="x", which="both", labelbottom=False)
        ax.set_xticks(LEAD_TIME_TICKS_DAYS)
        ax.set_ylabel(
            VARIABLE_UNITS[var_level.split("@", 1)[0]] if metric == "rmse" else "",
            fontsize=TARGET_AXIS_LABEL_FONT_SIZE,
        )
        ax.tick_params(axis="both", labelsize=TARGET_TICK_FONT_SIZE)
        _format_metric_axis(ax, metric)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=min(len(labels), LEGEND_COLUMNS),
            frameon=False,
            fontsize=LEGEND_FONT_SIZE_TARGET,
        )
        bottom = _legend_bottom(0.085, 0.05, len(labels))
        fig.tight_layout(rect=[0, bottom, 1, 1], w_pad=1.0, h_pad=1.0)
    else:
        fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path, dpi=PLOT_DPI, bbox_inches=_legend_cropped_bbox(fig),
    )
    plt.close(fig)


def _split_layout(n_panels: int, stack_bottom: bool) -> dict:
    r'''
    Inch boxes of the panels of one split ACC or RMSE figure.

    Parameters
    ----------
    n_panels : int
        Panels, ``SPLIT_COLUMNS`` per row, filled row by row.
    stack_bottom : bool
        Keep room below the panels for the lead-time tick labels, the
        axis label and the legend; otherwise only for the tick marks.

    Returns
    -------
    dict
        ``size`` (width, height), ``panels`` (left, bottom, width,
        height per panel) and ``legend_top``, the top of the legend.
        The panels sit at the same x in both cases.

    Examples
    --------
    >>> plain, keyed = _split_layout(8, False), _split_layout(8, True)
    >>> len(plain["panels"]), plain["size"][0] == keyed["size"][0]
    (8, True)
    >>> [box[0] for box in plain["panels"]] == [
    ...     box[0] for box in keyed["panels"]]
    True
    '''
    sizes = SPLIT_SIZES
    rows = -(-int(n_panels) // SPLIT_COLUMNS)
    width = (
        sizes["width"] - sizes["left"] - sizes["right"]
        - (SPLIT_COLUMNS - 1) * sizes["col_gap"]
    ) / SPLIT_COLUMNS
    legend_top = sizes["bottom"] + sizes["legend_height"]
    low = sizes["bottom"] + (
        sizes["axis_below"] + sizes["legend_gap"] + sizes["legend_height"]
        if stack_bottom else sizes["tick_below"]
    )
    height = (
        low + rows * sizes["panel_height"]
        + (rows - 1) * sizes["row_gap"] + sizes["top"]
    )
    panels = []
    for index in range(n_panels):
        row, column = divmod(index, SPLIT_COLUMNS)
        panels.append((
            sizes["left"] + column * (width + sizes["col_gap"]),
            low + (rows - 1 - row) * (sizes["panel_height"] + sizes["row_gap"]),
            width,
            sizes["panel_height"],
        ))
    return {
        "size": (sizes["width"], height),
        "panels": panels,
        "legend_top": legend_top,
    }


def _plot_split_target(
    df: pd.DataFrame,
    metric: str,
    part: int,
    heading: str,
    output_path: Path,
    stack_bottom: bool = True,
) -> plt.Figure:
    r'''
    One metric of the target variables on a 2 x 4 grid.

    With ``stack_bottom`` the bottom row carries the lead-time tick
    labels and axis label, and the model legend is drawn below it.

    Panels are labelled ``(Aa)`` ... for ``part`` 0 (ACC) and ``(Ba)``
    ... for ``part`` 1 (RMSE); values, units, ticks and the Q700
    scientific offset are those of the former combined figure.
    '''
    layout = _split_layout(len(TARGET_SPECS), stack_bottom)
    width, height = layout["size"]
    fonts, lines, sizes = SPLIT_FONTS, SPLIT_LINES, SPLIT_SIZES
    prefix = chr(ord("A") + part)
    fig = plt.figure(figsize=layout["size"])
    axes = []
    for index, ((var_level, title), rect) in enumerate(
        zip(TARGET_SPECS, layout["panels"])
    ):
        ax = fig.add_axes([
            rect[0] / width, rect[1] / height,
            rect[2] / width, rect[3] / height,
        ])
        axes.append(ax)
        sub_var = df[df["var_level"] == var_level]
        for source in MODEL_ORDER:
            sub = sub_var[
                sub_var["forecast_name"] == source
            ].sort_values("lead_time_hours")
            if sub.empty:
                continue
            _plot_one_series(ax, sub, source, metric)
        for line in ax.lines:
            line.set_linewidth(lines["line"])
            line.set_solid_capstyle("round")
            line.set_solid_joinstyle("round")
        ax.set_title(
            f"({prefix}{chr(ord('a') + index)}) {title}", loc="left",
            fontsize=fonts["title"], fontweight="bold", pad=36.0,
        )
        ax.set_xticks(LEAD_TIME_TICKS_DAYS)
        if stack_bottom and index + SPLIT_COLUMNS >= len(TARGET_SPECS):
            ax.set_xlabel(
                LEAD_TIME_LABEL, fontsize=fonts["label"], labelpad=24.0,
            )
        else:
            ax.tick_params(axis="x", which="both", labelbottom=False)
        unit = VARIABLE_UNITS[var_level.split("@", 1)[0]]
        ax.set_ylabel(
            unit if metric == "rmse" else "",
            fontsize=fonts["label"], labelpad=24.0,
        )
        _format_metric_axis(ax, metric, acc_ticks=(0.25, 0.50, 0.75, 1.00))
        if metric == "rmse":
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if var_level == "specific_humidity@700":
                ax.ticklabel_format(
                    axis="y", style="sci", scilimits=(-3, -3),
                    useMathText=True, useOffset=False,
                )
                ax.yaxis.set_offset_position("right")
        ax.grid(axis="y", color="0.5", linewidth=lines["grid"],
                alpha=GRID_ALPHA)
        ax.tick_params(
            labelsize=fonts["tick"], length=lines["tick_length"],
            width=lines["axis"], pad=18.0,
        )
        ax.yaxis.get_offset_text().set_fontsize(fonts["tick"])
        for spine in ax.spines.values():
            spine.set_linewidth(lines["axis"])

    fig.text(
        sizes["left"] / width, 1.0 - sizes["heading_y"] / height,
        f"({prefix}) {heading}", ha="left", va="top",
        fontsize=fonts["heading"], fontweight="bold",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    if stack_bottom and handles:
        span = width - sizes["left"] - sizes["right"]
        fig.legend(
            handles, labels, loc="upper center",
            bbox_to_anchor=(
                (sizes["left"] + span / 2.0) / width,
                layout["legend_top"] / height,
            ),
            ncol=min(len(labels), LEGEND_COLUMNS), frameon=False,
            fontsize=fonts["legend"], borderaxespad=0.0,
            handlelength=2.0, handletextpad=0.8, columnspacing=1.6,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(output_path.with_suffix(".pdf"), facecolor="white")
    fig.savefig(output_path, dpi=PLOT_DPI, facecolor="white")
    return fig


def _plot_split_targets(df: pd.DataFrame) -> list[Path]:
    r'''
    Write the ACC (A) and RMSE (B) target figures as separate files.

    Returns
    -------
    list[Path]
        The PNG paths; a PDF is written beside each.
    '''
    paths = []
    for metric, part, heading, stack_bottom in SPLIT_GROUPS:
        path = OUTPUT_SPLIT_FIG_PATHS[metric]
        fig = _plot_split_target(
            df, metric, part, heading, path, stack_bottom,
        )
        plt.close(fig)
        paths.append(path)
    return paths


def _plot_common_average_1x2(df: pd.DataFrame, output_path: Path) -> None:
    common_vars = _common_var_levels(df, MODEL_ORDER)
    print(f"Common variables across the {len(MODEL_ORDER)} models: {len(common_vars)}")
    if not common_vars:
        raise RuntimeError(f"No common variables found across the {len(MODEL_ORDER)} models.")

    df_common = df[df["var_level"].isin(common_vars)].copy()
    avg_df = (
        df_common.groupby(["forecast_name", "lead_time_hours"], as_index=False)[["rmse", "acc"]]
        .mean()
        .sort_values(["forecast_name", "lead_time_hours"])
    )

    fig, axes = plt.subplots(1, 2, figsize=SUMMARY_FIGSIZE, squeeze=False)
    axes_flat = axes.ravel()
    for panel_index, (ax, metric) in enumerate(
        zip(axes_flat, ["acc", "rmse"])
    ):
        for src in MODEL_ORDER:
            sub = avg_df[avg_df["forecast_name"] == src].sort_values("lead_time_hours")
            if sub.empty:
                continue
            _plot_one_series(ax, sub, src, metric)
        ax.set_title(
            _science_panel_title(
                0 if metric == "acc" else 1,
                f"Average {metric.upper()}\nover {len(common_vars)} common variables",
            ),
            loc="left",
            fontsize=SUMMARY_TITLE_FONT_SIZE,
        )
        ax.set_xlabel(LEAD_TIME_LABEL)
        ax.set_xticks(LEAD_TIME_TICKS_DAYS)
        ax.set_ylabel("")
        _format_metric_axis(ax, metric)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=min(len(labels), LEGEND_COLUMNS),
            frameon=False,
            fontsize=LEGEND_FONT_SIZE_SUMMARY,
        )
        bottom = _legend_bottom(0.07, 0.055, len(labels))
        fig.tight_layout(rect=[0, bottom, 1, 0.96])
    else:
        fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path, dpi=PLOT_DPI, bbox_inches=_legend_cropped_bbox(fig),
    )
    plt.close(fig)


def _plot_delta_vs_archweather_1x2(df: pd.DataFrame, output_path: Path) -> None:
    base_name = BASELINE_MODEL
    if base_name not in MODEL_ORDER:
        raise RuntimeError(f"Base model '{base_name}' not found in MODEL_ORDER.")

    common_vars = _common_var_levels(df, MODEL_ORDER)
    print(f"Common variables for delta-vs-{base_name}: {len(common_vars)}")
    if not common_vars:
        raise RuntimeError(f"No common variables found across the {len(MODEL_ORDER)} models.")

    df_common = df[df["var_level"].isin(common_vars)].copy()
    avg_df = (
        df_common.groupby(["forecast_name", "lead_time_hours"], as_index=False)[["rmse", "acc"]]
        .mean()
        .sort_values(["forecast_name", "lead_time_hours"])
    )

    base_df = (
        avg_df[avg_df["forecast_name"] == base_name][["lead_time_hours", "rmse", "acc"]]
        .rename(columns={"rmse": "base_rmse", "acc": "base_acc"})
        .sort_values("lead_time_hours")
    )
    if base_df.empty:
        raise RuntimeError(f"Base model '{base_name}' has no aggregated rows.")

    delta_frames = []
    for src in MODEL_ORDER:
        if src == base_name:
            continue
        sub = avg_df[avg_df["forecast_name"] == src].copy()
        if sub.empty:
            continue
        sub = sub.merge(base_df, on="lead_time_hours", how="inner")
        if sub.empty:
            continue
        sub["delta_rmse"] = sub["rmse"] - sub["base_rmse"]
        sub["delta_acc"] = sub["acc"] - sub["base_acc"]
        delta_frames.append(sub)

    if not delta_frames:
        raise RuntimeError(f"No non-base models available to compare against '{base_name}'.")

    delta_df = pd.concat(delta_frames, ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=SUMMARY_FIGSIZE, squeeze=False)
    axes_flat = axes.ravel()
    base_label = MODEL_STYLES.get(base_name, {}).get("label", base_name)
    metric_specs = [
        ("delta_rmse", "RMSE", f"RMSE - {base_label}"),
        ("delta_acc", "ACC", f"ACC - {base_label}"),
    ]
    delta_sources = [src for src in MODEL_ORDER if src != base_name]

    for panel_index, (ax, (metric, title, ylabel)) in enumerate(
        zip(axes_flat, metric_specs)
    ):
        ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", alpha=0.7)
        for src in delta_sources:
            sub = delta_df[delta_df["forecast_name"] == src].sort_values("lead_time_hours")
            if sub.empty:
                continue
            _plot_one_series(ax, sub, src, metric)
        ax.set_title(
            _science_panel_title(
                panel_index,
                f"Average {title} difference vs\n"
                f"{base_label} ({len(common_vars)} common variables)",
            ),
            loc="left",
            fontsize=SUMMARY_TITLE_FONT_SIZE,
        )
        ax.set_xlabel(LEAD_TIME_LABEL)
        ax.set_xticks(LEAD_TIME_TICKS_DAYS)
        ax.set_ylabel(ylabel)
        _format_metric_axis(ax, metric)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=min(len(labels), LEGEND_COLUMNS),
            frameon=False,
            fontsize=LEGEND_FONT_SIZE_SUMMARY,
        )
        fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    else:
        fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path, dpi=PLOT_DPI, bbox_inches=_legend_cropped_bbox(fig),
    )
    plt.close(fig)


def _load_plot_dataframe() -> pd.DataFrame:
    r'''Rows of every plotted source; sets ``MODEL_ORDER``.'''
    global MODEL_ORDER, BASELINE_MODEL

    df_raw = _load_multi_source_summary(SUMMARY_CSV)
    source_order = _ordered_sources_from_summary(
        df_raw, os.environ.get("FORECAST_NAMES"),
    )
    if not source_order:
        raise RuntimeError(f"No forecast sources found in summary csv: {SUMMARY_CSV}")
    MODEL_ORDER = source_order
    if BASELINE_MODEL not in MODEL_ORDER:
        BASELINE_MODEL = MODEL_ORDER[0]

    frames = [
        _add_lead0_rows(
            df_raw[df_raw["forecast_name"] == source_name].copy(),
            forecast_name=source_name,
        )
        for source_name in MODEL_ORDER
    ]
    df = _build_plot_dataframe(*frames)
    df = _aggregate_duplicate_rows(df)
    df = _force_lead0_acc_to_one_when_rmse_zero(df)

    print(f"Loaded summary csv: {SUMMARY_CSV}")
    print(f"Plotting sources: {MODEL_ORDER}")
    return df


def main() -> None:
    df = _load_plot_dataframe()

    _plot_targets_2x2(df, "rmse", OUTPUT_RMSE_FIG_PATH)
    _plot_targets_2x2(df, "acc", OUTPUT_ACC_FIG_PATH)
    split_paths = _plot_split_targets(df)
    _plot_common_average_1x2(df, OUTPUT_COMMON_AVG_FIG_PATH)
    if len(MODEL_ORDER) > 1:
        _plot_delta_vs_archweather_1x2(df, OUTPUT_DELTA_VS_ARCHWEATHER_FIG_PATH)
    else:
        print("Skipped delta figure because only one source is available.")

    print(f"Saved RMSE target figure: {OUTPUT_RMSE_FIG_PATH}")
    print(f"Saved ACC target figure: {OUTPUT_ACC_FIG_PATH}")
    for path in split_paths:
        print(f"Saved split target figure: {path} and {path.with_suffix('.pdf')}")
    print(f"Saved common-average figure: {OUTPUT_COMMON_AVG_FIG_PATH}")
    if len(MODEL_ORDER) > 1:
        print(f"Saved delta-vs-{BASELINE_MODEL} figure: {OUTPUT_DELTA_VS_ARCHWEATHER_FIG_PATH}")


if __name__ == "__main__":
    main()
