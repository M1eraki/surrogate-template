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


CACHE_PATH = Path(__file__).with_name("activity_era5_cache.npz")
SAVE_PATH = Path(__file__).with_name("activity_era5.png")
SAVE_RATIO_PATH = Path(__file__).with_name("activity_era5_ratio.png")

TARGET_TITLE_FONT_SIZE = 28
AXIS_LABEL_FONT_SIZE = 28
TICK_LABEL_FONT_SIZE = 24
LEGEND_FONT_SIZE = 24
LINE_WIDTH = 3.5
GRID_ALPHA = 0.28
FIGSIZE = (26, 14)
DPI = 300
LEAD_TIME_TICKS_DAYS = np.arange(0.0, 10.0 + 1e-9, 2.0)

MODEL_STYLES = {
    "truth": {"label": "Truth", "color": "black", "lw": LINE_WIDTH, "linestyle": "-"},
    "mymodel": {"label": "XuanJi-Det", "color": "#1B9E77", "lw": LINE_WIDTH, "linestyle": "-."},
    "flow_mean": {"label": "XuanJi-EnsMean", "color": "#6A3D9A", "lw": LINE_WIDTH, "linestyle": "--"},
    "flow_member0": {"label": "XuanJi-EnsMember0", "color": "#E7298A", "lw": LINE_WIDTH, "linestyle": ":"},
    "geoarches_det": {"label": "ArchWeather (Tobias template)", "color": "#D95F02", "lw": LINE_WIDTH, "linestyle": "-"},
}

plt.rcParams.update(
    {
        "font.size": TICK_LABEL_FONT_SIZE,
        "axes.labelsize": AXIS_LABEL_FONT_SIZE,
        "axes.titlesize": TARGET_TITLE_FONT_SIZE,
        "xtick.labelsize": TICK_LABEL_FONT_SIZE,
        "ytick.labelsize": TICK_LABEL_FONT_SIZE,
        "legend.fontsize": LEGEND_FONT_SIZE,
        "axes.linewidth": 1.0,
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
)


def main() -> None:
    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            f"Cache not found: {CACHE_PATH}. Run evaluation/activity_era5.py first."
        )

    cache = np.load(CACHE_PATH, allow_pickle=False)
    target_labels = cache["target_labels"]
    lead_days = cache["lead_days"].astype(np.float64, copy=False)
    model_keys = cache["model_keys"]
    model_labels_cache = cache["model_labels"] if "model_labels" in cache.files else model_keys
    truth_activity = cache["truth_activity"].astype(np.float64, copy=False)
    model_activity = cache["model_activity"].astype(np.float64, copy=False)
    valid_model_entries = [
        (i, str(model_key), str(model_label))
        for i, (model_key, model_label) in enumerate(zip(model_keys, model_labels_cache, strict=True))
        if str(model_key) in MODEL_STYLES
    ]
    valid_model_indices = [i for i, _, _ in valid_model_entries]
    skipped_model_keys = [str(model_key) for model_key in model_keys if str(model_key) not in MODEL_STYLES]
    if skipped_model_keys:
        print(
            "Skipping unknown model keys from cache:",
            ", ".join(skipped_model_keys),
            "| rerun evaluation/activity_era5.py to refresh the cache.",
        )

    model_activity = np.stack([model_activity[:, i, :] for i in valid_model_indices], axis=1)
    ratio_activity = model_activity / np.clip(truth_activity[:, None, :], 1e-12, None)

    n_targets = int(target_labels.shape[0])
    ncols = 2
    nrows = int(np.ceil(n_targets / ncols))
    def _make_figure(include_truth: bool, ylabel: str, save_path: Path, data: np.ndarray) -> None:
        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=FIGSIZE,
            dpi=DPI,
            sharex=True,
            sharey=False,
        )
        axes = np.atleast_2d(axes)

        handles = []
        labels = []

        for itarget, target_label in enumerate(target_labels):
            r = itarget // ncols
            c = itarget % ncols
            ax = axes[r, c]

            if include_truth:
                truth_style = MODEL_STYLES["truth"]
                (truth_line,) = ax.plot(
                    lead_days,
                    truth_activity[itarget],
                    label=truth_style["label"],
                    color=truth_style["color"],
                    lw=truth_style["lw"],
                    linestyle=truth_style["linestyle"],
                )
                if truth_style["label"] not in labels:
                    handles.append(truth_line)
                    labels.append(truth_style["label"])

            for local_imodel, (_orig_imodel, model_key, _model_label) in enumerate(valid_model_entries):
                style = MODEL_STYLES[model_key]
                (line,) = ax.plot(
                    lead_days,
                    data[itarget, local_imodel],
                    label=style["label"],
                    color=style["color"],
                    lw=style["lw"],
                    linestyle=style["linestyle"],
                )
                if style["label"] not in labels:
                    handles.append(line)
                    labels.append(style["label"])

            if not include_truth:
                ax.axhline(1.0, color="black", lw=1.5, linestyle="--", alpha=0.75)

            ax.set_title(str(target_label))
            ax.grid(True, alpha=GRID_ALPHA, linestyle="--", linewidth=0.8)
            ax.set_xlim(0.0, 10.0)
            ax.set_xticks(LEAD_TIME_TICKS_DAYS)
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == nrows - 1:
                ax.set_xlabel("Lead time (days)")

        for idx in range(n_targets, nrows * ncols):
            axes[idx // ncols, idx % ncols].axis("off")

        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=min(len(labels), 3),
            frameon=False,
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
        fig.savefig(save_path, bbox_inches="tight")
        print(f"Saved figure to: {save_path}")

    _make_figure(include_truth=True, ylabel="Activity", save_path=SAVE_PATH, data=model_activity)
    _make_figure(include_truth=False, ylabel="Activity / Truth", save_path=SAVE_RATIO_PATH, data=ratio_activity)


if __name__ == "__main__":
    main()
