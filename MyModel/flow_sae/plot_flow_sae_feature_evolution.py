"""Run python -m MyModel.flow_sae.plot_flow_sae_feature_evolution.

All 25 pre-update Euler states, 2020 by default or --full-test for all cached dates. Rates use every snapshot
and spatial token. Cached mean_act averages only nonzero codes.
Heatmap (b) includes zeros by multiplying mean_act by the firing rate.
"""
from pathlib import Path
import argparse
import csv

import numpy as np
import torch

from MyModel.flow_sae import RESULTS_DIR, dictionary_output_dir
from MyModel.flow_sae import plot_flow_sae_feature_maps as maps


@torch.inference_mode()
def reduce_step(sae, rows, device, batch_size):
    counts = torch.zeros(sae.n_dict, dtype=torch.long, device=device)
    sums = torch.zeros_like(counts, dtype=torch.float64)
    maxima = torch.zeros_like(counts, dtype=torch.float32)
    for i in range(0, len(rows), batch_size):
        batch = torch.tensor(rows[i:i + batch_size], device=device, dtype=torch.float32)
        codes, dense = sae.encode(batch.flatten(0, 1))
        del dense
        counts += torch.count_nonzero(codes, dim=0)
        sums += codes.sum(dim=0)
        maxima = torch.maximum(maxima, codes.amax(dim=0))
        del codes
    if not torch.isfinite(sums).all():
        raise ValueError("Non-finite SAE activations")
    return dict(fire_count=counts.cpu().numpy(),
                fire_rate=counts.cpu().numpy() / (len(rows) * rows.shape[1]),
                mean_act=(sums / counts.clamp_min(1)).cpu().numpy(),
                max_act=maxima.cpu().numpy())


def collect(args):
    cache = np.load(args.cache, mmap_mode="r")
    meta = maps._load_meta(args.cache)
    maps._validate_flow_meta(meta, args.cache, 7)
    maps._validate_cache(cache, meta, args.cache)
    stamps = maps._snapshot_times(meta, len(cache))
    bounds = ("", "") if args.full_test else ("2020-01-01", "2021-01-01")
    first, stop, start, end = maps._resolve_period(stamps, *bounds)
    steps = maps._select_steps(meta)
    if (str(meta["split"]) != "test" or int(meta["integration_steps"]) != 25
            or [s for _, s, _ in steps] != list(range(1, 26))
            or not np.allclose([t for _, _, t in steps], np.arange(25) / 25)
            or not np.array_equal(stamps[first:stop], np.arange(start, end, np.timedelta64(6, "h")))):
        raise ValueError("Expected complete 6-hourly test data for all 25 Euler steps")
    fixed = bool(meta.get("fixed_noise", False))
    label = "test_all" if args.full_test else "test2020"
    if fixed:
        label += f"_fixed_noise_seed{int(meta['noise_seed'])}"
    out = args.output or dictionary_output_dir(args.sae) / "feature_evolution" / label
    out.mkdir(parents=True, exist_ok=True)
    info = dict(period_start=str(start), period_end=str(end), n_snapshots=stop-first,
                n_tokens=cache.shape[1], noise_seed=meta["noise_seed"],
                noise_variance=meta["noise_variance"], flow_checkpoint=meta["ckpt_path"])
    if fixed or args.full_test:
        info.update(fixed_noise=fixed, noise_rule=meta["noise_rule"])
    for name, path in [("cache", args.cache), ("sae", args.sae),
                       ("meta", args.cache.with_name(args.cache.stem + "_meta.npz"))]:
        info[name + "_path"] = str(path.resolve())
        info[name + "_mtime_ns"] = path.stat().st_mtime_ns
    path = out / "feature_evolution.npz"
    if path.exists() and not args.refresh:
        with np.load(path) as old:
            if all(k in old and np.array_equal(old[k], v) for k, v in info.items()):
                print("Reusing", path)
                return out, dict(old)
    device = torch.device(args.device)
    sae = maps._load_checked_sae(args.sae, meta, cache, args.cache, device)
    print(out, device, start, end, stop-first, sae.n_dict, sae.k, flush=True)
    results = []
    for block, step, t in steps:
        offset = block * len(stamps)
        rows = cache[offset + first:offset + stop]
        stats = reduce_step(sae, rows, device, args.batch_size)
        results.append(stats)
        print(f"Step {step:02d} t={t:.2f} max rate={stats['fire_rate'].max():.5f}", flush=True)
    data = dict(info, k=sae.k, n_dict=sae.n_dict, euler_step=np.arange(1, 26),
                pseudo_time=np.array([t for _, _, t in steps]))
    data.update({key: np.stack([r[key] for r in results]) for key in results[0]})
    if args.sae.stat().st_mtime_ns != info["sae_mtime_ns"]:
        raise RuntimeError("Checkpoint changed during encoding. Run again with fixed weights.")
    np.savez_compressed(path, **data)
    return out, data


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=RESULTS_DIR / "layer7_flow003_strict/all_steps/test.npy")
    p.add_argument("--sae", type=Path, default=maps.CACHE_DIR / "dict_m8192_k256/sae_best.pt")
    p.add_argument("--output", type=Path)
    p.add_argument("--full-test", action="store_true",
                   help="Use every cached test time instead of calendar 2020.")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def summarize(rate, times):
    """Return one row per feature. Undefined correlations and centroids are NaN."""
    from scipy.stats import rankdata

    early, late = rate[:5].mean(axis=0), rate[-5:].mean(axis=0)
    delta = early - late
    preference = np.divide(delta, early + late, out=np.zeros_like(delta),
                           where=early + late > 0)
    ranks = rankdata(rate, axis=0)
    ranks -= ranks.mean(axis=0)
    t = rankdata(times)
    t -= t.mean()
    scale = np.linalg.norm(t) * np.linalg.norm(ranks, axis=0)
    rho = np.divide(t @ ranks, scale, out=np.full_like(delta, np.nan), where=scale > 0)
    total = rate.sum(axis=0)
    centroid = np.divide(times @ rate, total, out=np.full_like(delta, np.nan), where=total > 0)
    # Rank 0 denotes an inactive feature omitted from the heatmaps.
    order = np.argsort(centroid, kind="stable")
    rank = np.zeros(len(order), dtype=int)
    rank[order] = np.arange(1, len(order) + 1)
    rank[total == 0] = 0
    return dict(feature=np.arange(rate.shape[1]), heatmap_rank=rank,
                early_rate=early, late_rate=late,
                delta=delta, preference=preference, spearman_rho=rho, centroid=centroid,
                peak_step=np.where(total > 0, rate.argmax(axis=0) + 1, 0),
                peak_rate=rate.max(axis=0),
                candidate=(early > .05) & (preference > .8) & (rho < -.8))


def export(out, data, stats):
    order = np.argsort(-stats["delta"], kind="stable")
    for filename, ids in [("feature_statistics", stats["feature"]),
                          ("noise_candidate_features", order[stats["candidate"][order]])]:
        with (out / f"{filename}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(stats)
            writer.writerows([col[i] for col in stats.values()] for i in ids)
    with (out / "feature_by_step.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "pseudo_time", "feature", "fire_count", "fire_rate",
                         "mean_when_active", "mean_all_tokens", "max_act"])
        for i, t in enumerate(data["pseudo_time"]):
            rate, mean = data["fire_rate"][i], data["mean_act"][i]
            writer.writerows(zip([i+1]*len(rate), [round(t, 6)]*len(rate), stats["feature"],
                                 data["fire_count"][i], rate, mean, rate*mean, data["max_act"][i]))


def plot_heatmap(out, data, stats, title, ticks):
    from matplotlib.figure import Figure

    order = np.argsort(stats["heatmap_rank"])
    fired = order[stats["peak_rate"][order] > 0]
    if not len(fired):
        raise ValueError("No feature fired in the selected period")
    fig = Figure(figsize=(12, 8), layout="constrained")
    fig.suptitle(title, fontsize=15)
    axes = fig.subplots(1, 2, sharey=True)
    rate = data["fire_rate"]
    panels = [(rate, "(a) Activation frequency"),
              (rate * data["mean_act"], "(b) Mean activation including zeros")]
    for ax, (matrix, label) in zip(axes, panels):
        values = matrix[:, fired].T
        peaks = values.max(axis=1, keepdims=True)
        normalized = np.divide(values, peaks, out=np.zeros_like(values), where=peaks > 0)
        image = ax.imshow(normalized, extent=(.5, 25.5, len(fired)+.5, .5),
                          aspect="auto", cmap="viridis", interpolation="hanning",
                          interpolation_stage="data", vmin=0, vmax=1)
        ax.set(title=label, xlabel="Euler step", xticks=ticks)
    axes[0].set_ylabel("Feature rank by activation centroid (early to late)")
    fig.colorbar(image, ax=axes, shrink=.8, pad=.025, label="Fraction of feature peak")
    fig.savefig(out / "feature_evolution_heatmap.png", dpi=200)


def plot(out, data, stats):
    from matplotlib.figure import Figure

    steps = data["euler_step"]
    rate = data["fire_rate"]
    ticks = [1, 5, 10, 15, 20, 25]
    first_year = str(data["period_start"])[:4]
    last_year = str(np.datetime64(str(data["period_end"])) - np.timedelta64(6, "h"))[:4]
    years = first_year if first_year == last_year else f"{first_year}–{last_year}"
    title = f"Flow SAE  ·  Layer 7  ·  m={data['n_dict']}, k={data['k']}  ·  Test {years}"
    if data.get("fixed_noise", False):
        title += f"\nFixed initial noise  ·  Seed {int(data['noise_seed'])}"
    plot_heatmap(out, data, stats, title, ticks)

    candidates = np.flatnonzero(stats["candidate"])
    groups = [("Largest decreases", np.argsort(-stats["delta"], kind="stable")[:10]),
              ("Largest increases", np.argsort(stats["delta"], kind="stable")[:10])]
    if candidates.size:
        ids = candidates[np.argsort(-stats["delta"][candidates])[:10]]
        groups.append(("Early candidates", ids))
    fig = Figure(figsize=(6 * len(groups), 7.5), layout="constrained")
    fig.suptitle(title, fontsize=15)
    axes = fig.subplots(2, len(groups), sharex=True)
    for col, (name, ids) in enumerate(groups):
        axes[0, col].set_title(name)
        for ax, matrix in zip(axes[:, col], [100*rate, data["mean_act"]]):
            for j, feature in enumerate(ids):
                ax.plot(steps, matrix[:, feature], label=str(feature), lw=1.8,
                        linestyle="-" if j < 5 else "--")
            ax.set(xticks=ticks, xlim=(1, 25), ylim=(0, max(1e-8, matrix[:, ids].max() * 1.06)))
            ax.grid(alpha=.2)
            ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False,
                      fontsize=8, title="Feature")
        axes[1, col].set_xlabel("Euler step")
    axes[0, 0].set_ylabel("Activation frequency (%)")
    axes[1, 0].set_ylabel("Mean activation when active")
    fig.savefig(out / "feature_evolution_curves.png", dpi=180)

    fig = Figure(figsize=(7, 7), layout="constrained")
    ax = fig.subplots()
    mask = stats["candidate"]
    ax.plot([0, 100], [0, 100], lw=1, ls="--", color=".45")
    for selected, color, label in [(~mask, "#0072B2", "Other features"),
                                   (mask, "#D55E00", "Early candidates")]:
        ax.scatter(100*stats["early_rate"][selected], 100*stats["late_rate"][selected],
                   s=14, alpha=.7, color=color, linewidths=0, label=f"{label} ({selected.sum():,})")
    ax.set(xlabel="Mean activation frequency, steps 1–5 (%)",
           ylabel="Mean activation frequency, steps 21–25 (%)",
           xlim=(-2, 102), ylim=(-2, 102), aspect="equal", title=title)
    ax.legend(frameon=False)
    fig.savefig(out / "early_vs_late_scatter.png", dpi=180)


def main():
    args = parser().parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    out, data = collect(args)
    stats = summarize(data["fire_rate"], data["pseudo_time"])
    export(out, data, stats)
    plot(out, data, stats)
    print(f"{stats['candidate'].sum()} early candidates in {out}")


if __name__ == "__main__":
    main()
