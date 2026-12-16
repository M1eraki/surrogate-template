"""Phase 2A: paired test2020 seed 1/2 statistics at pre-update steps 1 and 25.

Run python -m MyModel.flow_sae.paired_noise. No flow inference or new
activation caches. Variance estimates follow TimestepMoments. Two-seed
correction can give noise fractions above one or negative weather estimates.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from MyModel.flow_sae import REPO_ROOT, RESULTS_DIR
from MyModel.flow_sae import plot_flow_sae_feature_maps as maps
from MyModel.flow_sae.plot_flow_sae_feature_evolution import summarize

LAYER = "layer7_flow003_strict"
SOURCE = REPO_ROOT / "data/sae" / LAYER
ROOT = RESULTS_DIR / LAYER
STEPS = (1, 25)


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


class PairTotals:
    """Reduce two aligned [time, token, feature] batches without storing time series."""

    def __init__(self, tokens, width, device):
        self.token_sum = torch.zeros(tokens, width, device=device, dtype=torch.float64)
        self.totals = torch.zeros(10, width, device=device, dtype=torch.float64)
        self.n = 0

    def add(self, x, y):
        if x.shape != y.shape or x.shape[1:] != self.token_sum.shape:
            raise ValueError("Unpaired SAE batches")
        self.n += x.shape[0]
        self.token_sum += (x + y).sum(0) * .5
        a, b = x != 0, y != 0
        # Pearson correlation across tokens first, then average valid snapshots.
        xc = x - x.mean(1, keepdim=True)
        yc = y - y.mean(1, keepdim=True)
        den = xc.norm(dim=1) * yc.norm(dim=1)
        valid = (x.amax(1) > x.amin(1)) & (y.amax(1) > y.amin(1)) & (den > 0)
        corr = torch.where(valid, (xc * yc).sum(1) / den, 0.)
        for acc, value in zip(self.totals, (
                a.sum((0, 1)), b.sum((0, 1)), (a & b).sum((0, 1)),
                x.sum((0, 1)), y.sum((0, 1)),
                (x.square() + y.square()).sum((0, 1)) * .5,
                (x-y).square().sum((0, 1)) * .5,
                corr.sum(0), valid.sum(0), (x-y).abs().sum((0, 1)))):
            acc.add_(value)

    def finish(self):
        n = self.n * self.token_sum.shape[0]
        totals = self.totals.cpu().numpy()
        if not n or not np.isfinite(totals).all():
            raise ValueError("Empty or nonfinite activations")
        a, b, both, sx, sy, square, spread, corr, valid, diff = totals
        position_mean = self.token_sum / self.n
        position = position_mean.var(0, unbiased=False).cpu().numpy()
        total = square/n - position_mean.mean(0).cpu().numpy()**2
        # E[(x-y)^2/2] estimates conditional variance for two independent seeds.
        noise = spread/n
        p, q = a/n, b/n
        return dict(count1=a.astype(int), count2=b.astype(int), shared=both.astype(int),
                    rate1=p, rate2=q, mean_abs_difference=diff/n,
                    mean_act1=ratio(sx, a), mean_act2=ratio(sy, b),
                    total_var=total, noise_var=noise, weather_var=total-position-noise,
                    position_var=position, noise_fraction=ratio(noise, total),
                    jaccard=ratio(both, a+b-both),
                    independent_jaccard=ratio(p*q, p+q-p*q),
                    spatial_corr=ratio(corr, valid), valid_snapshots=valid.astype(int),
                    valid_fraction=valid/self.n)


def read_pair():
    pair = []
    for seed, folder in enumerate((SOURCE, SOURCE.with_name(LAYER + "_noise2")), 1):
        path = folder / "test.npy"
        meta = maps._load_meta(path)
        cache = np.load(path, mmap_mode="r")
        maps._validate_flow_meta(meta, path, 7)
        maps._validate_cache(cache, meta, path)
        times = maps._snapshot_times(meta, len(cache))
        i, j, _, _ = maps._resolve_period(times, "2020-01-01", "2021-01-01")
        if (int(meta["noise_seed"]) != seed or str(meta["split"]) != "test"
                or not np.array_equal(meta["cached_euler_steps"], [0, 24])
                or not np.allclose(meta["cached_pseudo_times"], [0, .96])
                or j-i != 1464 or int(meta["integration_steps"]) != 25):
            raise ValueError(f"Unexpected cache metadata in {path}")
        slices = [slice(k*len(times)+i, k*len(times)+j) for k in range(2)]
        if pair:
            ref, _, indices = pair[0]
            for key in ("ckpt_path", "load_ema", "noise_variance", "noise_rule",
                        "token_lon", "token_lat", "cache_values", "normalisation_mode"):
                np.testing.assert_array_equal(ref[key], meta[key], err_msg=key)
            for left, right in zip(indices, slices):
                for key in ("times", "dataset_index", "euler_step", "pseudo_time"):
                    np.testing.assert_array_equal(ref[key][left], meta[key][right], err_msg=key)
        pair.append((meta, cache, slices))
    return pair


@torch.inference_mode()
def measure(pair, name, device, batch_size):
    meta, cache, _ = pair[0]
    path = SOURCE / name / "sae_best.pt"
    provenance = path.stat().st_mtime_ns
    sae = maps._load_checked_sae(path, meta, cache, SOURCE/"test.npy", device)
    if name != f"dict_m{sae.n_dict}_k{sae.k}":
        raise ValueError("Unexpected dictionary")
    output = ROOT / name / "paired_noise/test2020_seed1_seed2"
    output.mkdir(parents=True, exist_ok=True)
    stats = []
    for block, step in enumerate(STEPS):
        rows = [array[slices[block]] for _, array, slices in pair]
        acc = PairTotals(cache.shape[1], sae.n_dict, device)
        for start in range(0, len(rows[0]), batch_size):
            def encode(row):
                values = torch.tensor(row[start:start+batch_size], device=device, dtype=torch.float32)
                return sae.encode(values.flatten(0, 1))[0].reshape(*values.shape[:2], -1)
            acc.add(encode(rows[0]), encode(rows[1]))
        stats.append(acc.finish())
        print(name, step, acc.n, flush=True)
    if path.stat().st_mtime_ns != provenance:
        raise RuntimeError("Checkpoint changed")
    values = {k: np.stack([s[k] for s in stats]) for k in stats[0]}
    np.savez_compressed(output/"paired.npz", **values, steps=STEPS, seeds=[1, 2],
                        times=meta["times"][pair[0][2][0]], n_tokens=cache.shape[1],
                        sae_path=str(path.resolve()), sae_mtime_ns=provenance,
                        flow_checkpoint=meta["ckpt_path"], load_ema=meta["load_ema"],
                        noise_variance=meta["noise_variance"], noise_rule=meta["noise_rule"],
                        caches=[str(Path(c.filename).resolve()) for _, c, _ in pair])


def report(name):
    """Use phase 1 candidates without selecting on seed 2."""
    from matplotlib.figure import Figure

    root = ROOT / name
    out = root / "paired_noise/test2020_seed1_seed2"
    with np.load(out / "paired.npz") as results:
        data = dict(results)
    with np.load(root / "feature_evolution/test2020/feature_evolution.npz") as phase:
        for key in ("sae_path", "sae_mtime_ns", "noise_variance"):
            np.testing.assert_equal(data[key], phase[key])
        reference = phase["fire_rate"][[0, -1]]
        # Tiny changes in top-k ties can occur with a different batch size.
        error = abs(data["rate1"] - reference).max()
        if error > 1e-4:
            raise ValueError(f"Seed 1 disagrees with phase 1: {error}")
        stats = summarize(phase["fire_rate"], phase["pseudo_time"])
    ids = np.argsort(-stats["delta"], kind="stable")
    ids = ids[stats["candidate"][ids]]
    fields = [k for k, v in data.items() if v.shape == reference.shape]
    for filename, features in [("all_features", stats["feature"]), ("candidates", ids)]:
        with (out / f"{filename}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["feature", "step", "phase1_candidate", *fields])
            for j in features:
                for i, step in enumerate(STEPS):
                    writer.writerow([j, step, stats["candidate"][j], *[data[k][i, j] for k in fields]])
    print(name, "seed 1 maximum rate difference", error, "candidates", ids)
    if not len(ids):
        return
    fig = Figure(figsize=(12, 7), layout="constrained")
    fig.suptitle(f"Early candidates   ·   {name[5:]}   ·   Layer 7   ·   2020   ·   Seeds 1 and 2")
    axes = fig.subplots(2, 2)
    keys = [("noise_fraction", "Noise variance / total variance"),
            ("jaccard", "Jaccard similarity"),
            ("spatial_corr", "Mean spatial correlation"),
            ("valid_fraction", "Fraction of snapshots with valid correlation")]
    for ax, (key, title) in zip(axes.flat, keys):
        for i, color in enumerate(("#0072B2", "#D55E00")):
            pos = np.arange(len(ids)) + (i-.5)*.38
            values = data[key][i, ids]
            ax.bar(pos, values, width=.36, color=color, label=f"Step {STEPS[i]}")
            for x in pos[~np.isfinite(values)]:
                ax.text(x, .02, "NA", ha="center", fontsize=8)
        ax.set(title=title, xticks=np.arange(len(ids)), xticklabels=ids)
        upper = .20 if key == "noise_fraction" else 1.05
        ax.set_ylim(min(0, ax.get_ylim()[0]), max(upper, ax.get_ylim()[1]))
        ax.axhline(0, color=".3", lw=.6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(ncols=2, loc="lower center", bbox_to_anchor=(.5, 1.1), frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("Feature ID")
    fig.savefig(out / "paired_candidates.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.report_only:
        pair = read_pair()
    for name in ("dict_m8192_k128", "dict_m16384_k128"):
        if not args.report_only:
            measure(pair, name, args.device, args.batch_size)
        report(name)


if __name__ == "__main__":
    main()
