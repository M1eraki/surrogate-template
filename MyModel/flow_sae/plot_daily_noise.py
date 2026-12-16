"""Export and plot phase 2B-1 without rerunning the forecast."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from MyModel.flow_sae.daily_noise import ROOT, NAMES, RUN, SEEDS, daily_indices
from MyModel.flow_sae.plot_flow_sae_feature_evolution import summarize


def report(name):
    root = ROOT / name
    out = root / RUN
    with np.load(out / "daily.npz") as archive:
        data = dict(archive)
    with np.load(root / "feature_evolution/test2020/feature_evolution.npz") as phase:
        for key in ("sae_path", "sae_mtime_ns", "noise_variance"):
            np.testing.assert_equal(data[key], phase[key])
        stats = summarize(phase["fire_rate"], phase["pseudo_time"])
    ids = np.argsort(-stats["delta"], kind="stable")
    ids = ids[stats["candidate"][ids]]
    n = len(stats["feature"])
    steps = data["steps"]
    daily_indices(data["times"])
    np.testing.assert_array_equal(steps, np.arange(1, 26))
    np.testing.assert_array_equal(data["seeds"], SEEDS)
    np.testing.assert_allclose(data["pseudo_time"], np.arange(25)/25)
    rate = data["fire_rate"]
    np.testing.assert_equal(rate.shape, (25, n))
    np.testing.assert_array_equal(data["seed_counts"].sum(1), data["fire_count"])
    np.testing.assert_allclose(rate, data["fire_count"]/(731*512*10))
    np.testing.assert_allclose(data["position_var"]+data["weather_var"]+data["noise_var"],
                               data["total_var"], atol=1e-14)
    if np.any(data["seed_counts"].sum(2) > 731*512*128):
        raise ValueError("Exceeded the per-token TopK budget")
    fields = {k:v.ravel() for k,v in data.items() if v.shape == rate.shape}
    table = pd.DataFrame(dict(feature=np.tile(stats["feature"], 25),
                              step=np.repeat(steps, n),
                              pseudo_time=np.repeat(data["pseudo_time"], n),
                              phase1_rank=np.tile(stats["heatmap_rank"], 25),
                              phase1_candidate=np.tile(stats["candidate"], 25), **fields))
    table.to_csv(out/"all_features.csv", index=False, float_format="%.10g")
    table.loc[table.phase1_candidate].to_csv(out/"candidates.csv", index=False)
    print(name, "firing budget", rate.sum(1).min(), rate.sum(1).max(),
          "max endpoint error", data["endpoint_errors"].max())
    title = f"{name[5:]}   ·   Layer 7   ·   2020–2021 daily 00 UTC   ·   10 seeds"
    ticks = [1, 5, 10, 15, 20, 25]
    # The same rank as phase 1, but both panels use the new daily sample.
    order = np.argsort(stats["heatmap_rank"])
    order = order[stats["heatmap_rank"][order] > 0]
    peak = rate.max(0)
    normalized = np.divide(rate, peak, out=np.full_like(rate, np.nan), where=peak > 0)
    fig = Figure(figsize=(12, 8), layout="constrained")
    fig.suptitle(title, fontsize=15)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, values, label in zip(axes, (normalized, data["noise_fraction"]),
                                 ("Fraction of feature peak", "Noise variance / total variance")):
        # Pool adjacent ranks only for display. Ignore undefined ratios.
        groups = np.linspace(0, len(order), min(1024, len(order))+1, dtype=int)[:-1]
        rows = values[:, order].T
        count = np.add.reduceat(np.isfinite(rows), groups, axis=0, dtype=int)
        pooled = np.add.reduceat(np.nan_to_num(rows), groups, axis=0)
        image = ax.imshow(pooled/np.where(count, count, np.nan), cmap="viridis",
                          extent=(.5, 25.5, len(order)+.5, .5), aspect="auto",
                          interpolation="nearest", vmin=0, vmax=1)
        ax.set(title=label, xlabel="Euler step", xticks=ticks, facecolor=".85")
        fig.colorbar(image, ax=ax, shrink=.8, pad=.025)
    axes[0].set_ylabel("Feature rank by 2020 activation centroid")
    fig.savefig(out/"daily_heatmap.png", dpi=180)

    fig = Figure(figsize=(12, 8), layout="constrained")
    fig.suptitle(title, fontsize=15)
    axes = fig.subplots(2, 2, sharex=True)
    for ax, (key, label) in zip(axes.flat, [
            ("fire_rate", "Activation frequency (%)"),
            ("noise_fraction", "Noise variance / total variance"),
            ("jaccard", "Jaccard similarity"),
            ("spatial_corr", "Mean spatial correlation")]):
        for j in ids:
            ax.plot(steps, data[key][:, j]*(100 if key == "fire_rate" else 1),
                    lw=1.8, label=str(j))
        ax.set(title=label, xlim=(1, 25), xticks=ticks)
        ax.grid(alpha=.22)
        if key in ("fire_rate", "noise_fraction"):
            ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    axes[0, 0].legend(title="Feature ID", ncols=2, fontsize=8, frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("Euler step")
    fig.savefig(out/"daily_candidates.png", dpi=180)
    for j in ids:
        print(j, "noise fraction steps 1, 1–5 mean, 21–25 mean, 25",
              *np.round([data["noise_fraction"][sl, j].mean() for sl in
                         (0, slice(5), slice(-5, None), -1)], 5))


if __name__ == "__main__":
    for dictionary in NAMES:
        report(dictionary)
