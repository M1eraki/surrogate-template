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


DEFAULT_LOSS_TYPE = "lat_mse_simple"
LOSS_TYPE = os.environ.get("LOSS_TYPE", DEFAULT_LOSS_TYPE).strip().lower()
LOSS_TYPE_SUFFIX = LOSS_TYPE.replace("-", "_").replace(" ", "_")

# Plot settings
BASE_FONT_SIZE = 30
AXIS_LABEL_FONT_SIZE = 30
TARGET_TITLE_FONT_SIZE = 30
SUMMARY_TITLE_FONT_SIZE = 35
LEGEND_FONT_SIZE_TARGET = 25
LEGEND_FONT_SIZE_SUMMARY = 30
LINE_WIDTH = 5.0
MARKER_SIZE = 3.0
TARGET_FIGSIZE = (30.5, 14.0)
SUMMARY_FIGSIZE = (30.0, 15.2)
PLOT_DPI = 180
GRID_ALPHA = 0.25
LEGEND_COLUMNS = 4
LEAD_TIME_LABEL = "Lead Time (days)"
LEAD_TIME_TICKS_DAYS = np.arange(0.0, 10.0 + 1e-9, 2.0)

plt.rcParams.update(
    {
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
OUTPUT_COMMON_AVG_FIG_PATH = SCRIPT_DIR / f"acc_rmse_test_style_multi_source_common_average_{LOSS_TYPE_SUFFIX}.png"
OUTPUT_DELTA_VS_ARCHWEATHER_FIG_PATH = Path(
    SCRIPT_DIR
    / f"acc_rmse_test_style_multi_source_common_average_delta_vs_archweather_{LOSS_TYPE_SUFFIX}.png"
)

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

MODEL_ORDER = [
    "geoarches_det_001_forecast",
    "det_forecast_001",
    "flow_forecast_003_ens10",
    "flow_forecast_003_ens10_member0",
]
EXCLUDED_MODELS = {
    "branch_det_forecast_001",
    "branch_det_forecast_001_bf256_fh1024",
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
}
BASELINE_MODEL = "geoarches_det_001_forecast"
MODEL_STYLES = {
    "det_forecast_001": {
        "color": "#B64342",
        "label": "XuanJi-Det",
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
        "label": "ArchWeather-Det",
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


def _ordered_sources_from_summary(df: pd.DataFrame) -> list[str]:
    available = (
        set(df["forecast_name"].dropna().astype(str).unique().tolist())
        - EXCLUDED_MODELS
    )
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
        ax.set_title(title, fontsize=TARGET_TITLE_FONT_SIZE, fontweight="bold")
        if row_idx == 1:
            ax.set_xlabel(LEAD_TIME_LABEL)
        else:
            ax.set_xlabel("")
            ax.tick_params(axis="x", which="both", labelbottom=False)
        ax.set_xticks(LEAD_TIME_TICKS_DAYS)
        ax.set_ylabel(metric.upper())
        ax.grid(True, alpha=GRID_ALPHA)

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
        fig.tight_layout(rect=[0, 0.06, 1, 1])
    else:
        fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=PLOT_DPI)
    plt.close(fig)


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
    for ax, metric in zip(axes_flat, ["rmse", "acc"]):
        for src in MODEL_ORDER:
            sub = avg_df[avg_df["forecast_name"] == src].sort_values("lead_time_hours")
            if sub.empty:
                continue
            _plot_one_series(ax, sub, src, metric)
        ax.set_title(
            f"Average {metric.upper()} over {len(common_vars)} common variables",
            fontsize=SUMMARY_TITLE_FONT_SIZE,
        )
        ax.set_xlabel(LEAD_TIME_LABEL)
        ax.set_xticks(LEAD_TIME_TICKS_DAYS)
        ax.set_ylabel(metric.upper())
        ax.grid(True, alpha=GRID_ALPHA)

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
        fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    else:
        fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=PLOT_DPI)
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
    metric_specs = [
        ("delta_rmse", f"Average RMSE Difference vs {base_name}", f"RMSE - {base_name}"),
        ("delta_acc", f"Average ACC Difference vs {base_name}", f"ACC - {base_name}"),
    ]
    delta_sources = [src for src in MODEL_ORDER if src != base_name]

    for ax, (metric, title, ylabel) in zip(axes_flat, metric_specs):
        ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", alpha=0.7)
        for src in delta_sources:
            sub = delta_df[delta_df["forecast_name"] == src].sort_values("lead_time_hours")
            if sub.empty:
                continue
            _plot_one_series(ax, sub, src, metric)
        ax.set_title(f"{title} over {len(common_vars)} common variables", fontsize=SUMMARY_TITLE_FONT_SIZE)
        ax.set_xlabel(LEAD_TIME_LABEL)
        ax.set_xticks(LEAD_TIME_TICKS_DAYS)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=GRID_ALPHA)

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
        fig.tight_layout(rect=[0, 0.18, 1, 0.96])
    else:
        fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=PLOT_DPI)
    plt.close(fig)


def main() -> None:
    global MODEL_ORDER, BASELINE_MODEL

    df_raw = _load_multi_source_summary(SUMMARY_CSV)
    source_order = _ordered_sources_from_summary(df_raw)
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

    _plot_targets_2x2(df, "rmse", OUTPUT_RMSE_FIG_PATH)
    _plot_targets_2x2(df, "acc", OUTPUT_ACC_FIG_PATH)
    _plot_common_average_1x2(df, OUTPUT_COMMON_AVG_FIG_PATH)
    if len(MODEL_ORDER) > 1:
        _plot_delta_vs_archweather_1x2(df, OUTPUT_DELTA_VS_ARCHWEATHER_FIG_PATH)
    else:
        print("Skipped delta figure because only one source is available.")

    print(f"Saved RMSE target figure: {OUTPUT_RMSE_FIG_PATH}")
    print(f"Saved ACC target figure: {OUTPUT_ACC_FIG_PATH}")
    print(f"Saved common-average figure: {OUTPUT_COMMON_AVG_FIG_PATH}")
    if len(MODEL_ORDER) > 1:
        print(f"Saved delta-vs-{BASELINE_MODEL} figure: {OUTPUT_DELTA_VS_ARCHWEATHER_FIG_PATH}")


if __name__ == "__main__":
    main()
