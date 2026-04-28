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

from spectral_fidelity_era5 import (
    MODEL_STYLES,
    RATIO_Y_LIM,
    RATIO_Y_TICKS,
    SAVE_CACHE_PATH,
    SAVE_PATH,
    SAVE_RAW_POWER_PATH,
    lead_row_label,
    ratio_tick_label,
    wavelength_tick_candidates,
    wavelength_tick_label,
)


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


def load_cache(path: Path = SAVE_CACHE_PATH) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def main() -> None:
    cache = load_cache(SAVE_CACHE_PATH)

    wavelength = cache["wavelength_1e3_km"]
    lead_hours = cache["lead_hours"]
    target_labels = cache["target_labels"]
    model_keys = cache["model_keys"]
    truth_power_by_model = cache["truth_power_by_model"]
    model_power = cache["model_power"]
    ratio = cache["ratio"]

    nrows = len(lead_hours)
    ncols = len(target_labels)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(6.0 * ncols, 4.2 * nrows),
        dpi=300,
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_2d(axes)

    raw_fig, raw_axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(6.0 * ncols, 4.2 * nrows),
        dpi=300,
        sharex=True,
        sharey=False,
    )
    raw_axes = np.atleast_2d(raw_axes)

    for icol, target_label in enumerate(target_labels):
        for irow, lead_hour in enumerate(lead_hours):
            ax = axes[irow, icol]
            raw_ax = raw_axes[irow, icol]

            for imodel, model_key in enumerate(model_keys):
                style = MODEL_STYLES[str(model_key)]
                ratio_plot = ratio[icol, irow, imodel]
                model_mean_plot = model_power[icol, irow, imodel]
                ax.plot(wavelength, ratio_plot, **style)
                raw_ax.plot(wavelength, model_mean_plot, **style)

            truth_reference = truth_power_by_model[icol, irow, 0]
            raw_ax.plot(
                wavelength,
                truth_reference,
                color="black",
                lw=3.2,
                linestyle="-",
                label="Truth",
            )

            ax.axhline(1.0, color="black", lw=1.2, alpha=0.45)
            ax.set_xscale("log")
            ax.grid(True, which="both", ls="--", alpha=0.25)
            ax.set_xlim(float(np.nanmax(wavelength)), float(np.nanmin(wavelength)))
            ax.set_xticks(wavelength_tick_candidates(wavelength))
            ax.set_ylim(*RATIO_Y_LIM)
            ax.set_yticks(RATIO_Y_TICKS)
            ax.tick_params(axis="both", which="major", labelsize=26)
            ax.get_xaxis().set_major_formatter(FuncFormatter(wavelength_tick_label))
            ax.get_yaxis().set_major_formatter(FuncFormatter(ratio_tick_label))

            raw_ax.set_xscale("log")
            raw_ax.set_yscale("log")
            raw_ax.grid(True, which="both", ls="--", alpha=0.25)
            raw_ax.set_xlim(float(np.nanmax(wavelength)), float(np.nanmin(wavelength)))
            raw_ax.set_xticks(wavelength_tick_candidates(wavelength))
            raw_ax.tick_params(axis="both", which="major", labelsize=26)
            raw_ax.get_xaxis().set_major_formatter(FuncFormatter(wavelength_tick_label))

            if irow == 0:
                ax.set_title(str(target_label), pad=10)
                raw_ax.set_title(str(target_label), pad=10)
            if icol == 0:
                row_label = lead_row_label(int(lead_hour))
                ax.set_ylabel(row_label)
                raw_ax.set_ylabel(row_label)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(
        0.015,
        0.5,
        "Spherical harmonics amplitude ratio",
        rotation=90,
        va="center",
        ha="center",
    )
    fig.text(0.5, 0.035, "Wavelength ($10^3$ km)", ha="center", va="center")
    fig.tight_layout(rect=(0.03, 0.06, 1.0, 0.96))
    fig.savefig(SAVE_PATH, dpi=200, bbox_inches="tight")
    print(f"Saved figure to: {SAVE_PATH}")

    raw_handles, raw_labels = raw_axes[0, 0].get_legend_handles_labels()
    raw_fig.legend(raw_handles, raw_labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.02))
    raw_fig.text(
        0.015,
        0.5,
        "Spherical harmonics power",
        rotation=90,
        va="center",
        ha="center",
    )
    raw_fig.text(0.5, 0.035, "Wavelength ($10^3$ km)", ha="center", va="center")
    raw_fig.tight_layout(rect=(0.03, 0.06, 1.0, 0.96))
    raw_fig.savefig(SAVE_RAW_POWER_PATH, dpi=200, bbox_inches="tight")
    print(f"Saved raw power figure to: {SAVE_RAW_POWER_PATH}")


if __name__ == "__main__":
    main()
