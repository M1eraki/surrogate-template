"""2B-1. Run python -m MyModel.flow_sae.daily_noise on the test split.

One trajectory per (00 UTC date, seed). The two dictionaries share the
same pre-update hidden states. No raw activations are saved.
"""
import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from MyModel.flow_sae import plot_sae_flow_step_fve as fve
from MyModel.flow_sae.paired_noise import ROOT, SOURCE, maps, ratio, read_pair
from MyModel.interpret.cache_flow_activations import snapshot_noise
from MyModel.interpret.flow_trajectory import euler_trajectory, flow_condition_and_residual
from MyModel.interpret.hooks import ActivationRecorder

NAMES = ("dict_m8192_k128", "dict_m16384_k128")
SEEDS = tuple(range(1, 11))
RUN = "daily_noise/test00_seed1_10"


def daily_indices(stamps):
    ids = np.flatnonzero(stamps == stamps.astype("datetime64[D]"))
    expected = np.arange("2020-01-01", "2022-01-01", dtype="datetime64[D]")
    np.testing.assert_array_equal(stamps[ids], expected.astype("datetime64[h]"))
    return ids


class Moments:
    """Online statistics of [case, seed, token, feature] nonnegative codes."""

    def __init__(self, steps, seeds, tokens, width, device):
        self.n = np.zeros(steps, dtype=int)
        self.r = seeds
        self.i, self.j = torch.triu_indices(seeds, seeds, 1, device=device)
        self.location = torch.zeros(steps, tokens, width, device=device)
        self.count = torch.zeros(steps, seeds, width, device=device)
        self.shared = torch.zeros(steps, len(self.i), width, device=device)
        self.sums = torch.zeros(steps, 7, width, dtype=torch.float64, device=device)

    def add(self, step, x):
        b, r, p, m = x.shape
        self.n[step] += b
        mean = x.mean(1)
        self.location[step].add_(mean.sum(0))
        act, second, noise, cor, valid, pairs, deviation = self.sums[step]
        act.add_(mean.sum((0, 1)))
        second.add_(x.square().sum((0, 1, 2)) / r)
        noise.add_(x.var(1, unbiased=True).sum((0, 1)))
        # Gini mean difference: weighted order statistics equal the sum
        # of absolute differences over all unordered seed pairs.
        weights = (2*torch.arange(r, device=x.device) + 1-r).to(x.dtype)
        deviation.add_((x.sort(dim=1).values.sum((0, 2))*weights[:, None]).sum(0)/len(self.i))
        # One token-by-case intersection per seed pair, pooled over dates.
        fired = (x != 0).permute(3, 1, 0, 2).reshape(m, r, b*p).float().contiguous()
        overlaps = torch.bmm(fired, fired.transpose(1, 2))
        self.count[step].add_(overlaps.diagonal(dim1=1, dim2=2).T)
        self.shared[step].add_(overlaps[:, self.i, self.j].T)
        del fired, overlaps
        # Sum pairwise Pearson coefficients via ||sum(unit vectors)||^2.
        # Average valid pairs inside each snapshot before averaging dates.
        mask = x.amax(2) > x.amin(2)
        num = mask.sum(1)
        n_pairs = num*(num-1)//2
        centered = x - x.mean(2, keepdim=True)
        norm = centered.norm(dim=2, keepdim=True)
        centered.div_(torch.where(mask.unsqueeze(2), norm, 1))
        centered.masked_fill_(~mask.unsqueeze(2), 0)
        dot = (centered.sum(1).square().sum(1) - num) / 2
        cor.add_(torch.where(n_pairs > 0, dot / n_pairs.clamp_min(1), 0).sum(0))
        valid.add_((n_pairs > 0).sum(0))
        pairs.add_(n_pairs.sum(0))

    def result(self, n):
        if not np.all(self.n == n):
            raise ValueError(f"Incomplete trajectories: {self.n}")
        size = n * self.location.shape[1]
        act, second, noise, cor, valid, pairs, diff = self.sums.cpu().numpy().transpose(1, 0, 2)
        if not np.isfinite(self.sums.cpu().numpy()).all():
            raise ValueError("Nonfinite moments")
        counts = self.count.cpu().numpy().astype(np.int64)
        both = self.shared.cpu().numpy().astype(np.int64)
        i, j = self.i.cpu().numpy(), self.j.cpu().numpy()
        a, b = counts[:, i], counts[:, j]
        overlap = ratio(both, a+b-both)
        num = np.isfinite(overlap).sum(1)
        independent = ratio(a*b, size*(a+b)-a*b)
        pos = self.location.var(1, unbiased=False).cpu().numpy().astype(float)/n**2
        total = second/size - (act/size)**2
        noise = noise/size
        fired = counts.sum(1)
        return dict(fire_count=fired, seed_counts=counts, fire_rate=fired/(size*self.r),
                    mean_act=ratio(act*self.r, fired), mean_abs_difference=diff/size,
                    position_var=pos, total_var=total, noise_var=noise,
                    weather_var=total-pos-noise, noise_fraction=ratio(noise, total),
                    jaccard=ratio(np.nansum(overlap, 1), num), valid_jaccard_pairs=num,
                    independent_jaccard=ratio(np.nansum(independent, 1), num),
                    spatial_corr=ratio(cor, valid), valid_fraction=valid/n,
                    valid_snapshots=valid.astype(int), valid_pair_fraction=pairs/(n*len(i)))


@torch.inference_mode()
def run(batch_size, device):
    refs = read_pair()
    meta, cache, _ = refs[0]
    stamps = maps._snapshot_times(meta, len(cache))
    ids = daily_indices(stamps)
    model, ds = fve.load_flow_setup(meta, batch_size=batch_size)
    fve._validate_dataset(ds, meta)
    model.to(device).eval()
    loader = DataLoader(Subset(ds, ids.tolist()), batch_size=batch_size, shuffle=False)
    encoders, totals, mtimes = {}, {}, {}
    for name in NAMES:
        path = SOURCE / name / "sae_best.pt"
        mtimes[name] = path.stat().st_mtime_ns
        sae = maps._load_checked_sae(path, meta, cache, SOURCE/"test.npy", device)
        if name != f"dict_m{sae.n_dict}_k{sae.k}":
            raise ValueError(name)
        encoders[name] = sae
        totals[name] = Moments(25, len(SEEDS), 512, sae.n_dict, device)
    print("Test 00 UTC", stamps[ids[0]], stamps[ids[-1]], len(ids), SEEDS, NAMES, flush=True)
    cursor = 0
    start = time.monotonic()
    recorder = ActivationRecorder(model.network, layer_index=7, keep_on_cpu=False)
    with recorder:
        for index, batch in enumerate(loader):
            truth = batch[model.state_key].to(device=device, dtype=torch.float32)
            cond, _ = flow_condition_and_residual(model, truth)
            times = batch["time"][:, :-1][:, -1].double().cpu()
            b = len(times)
            rows = ids[cursor:cursor+b]
            np.testing.assert_array_equal(times.numpy(), meta["times"][rows])
            eps = torch.stack([snapshot_noise(times, cond.shape[1:], s, model.noise_std)
                               for s in SEEDS], 1).flatten(0, 1).to(cond)
            check = [{}, {}]

            def observe(step, pseudo_time, state):
                hidden = recorder.activations
                if index == 0 and step in (0, 24):
                    for r in range(2):
                        check[r][step] = hidden[r::len(SEEDS)].float().cpu()
                for name, encoder in encoders.items():
                    codes = encoder.encode(hidden.reshape(-1, hidden.shape[-1]))[0]
                    totals[name].add(step, codes.view(b, len(SEEDS), 512, -1))
                    del codes
                recorder.clear()

            euler_trajectory(model.network, cond.repeat_interleave(len(SEEDS), 0),
                             eps, 25, step_callback=observe)
            if index == 0:
                errors = [fve._check_against_cache(check[r], rows, times.numpy(), arr, m)
                          for r, (m, arr, _) in enumerate(refs)]
                print("Seed 1/2 endpoint relative errors", errors, flush=True)
            cursor += b
            if index % 20 == 0 or cursor == len(ids):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                print(f"{cursor}/{len(ids)} cases, {time.monotonic()-start:.1f}s, "
                      f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
    for name, acc in totals.items():
        path = SOURCE/name/"sae_best.pt"
        if path.stat().st_mtime_ns != mtimes[name]:
            raise RuntimeError("SAE changed during evaluation")
        out = ROOT/name/RUN
        out.mkdir(exist_ok=True, parents=True)
        tmp = out/"daily.tmp.npz"
        np.savez_compressed(tmp, **acc.result(len(ids)), seeds=SEEDS, times=stamps[ids],
                            dataset_indices=ids, raw_times=meta["times"][ids], steps=np.arange(1, 26),
                            pseudo_time=np.arange(25)/25, sae_path=str(path.resolve()),
                            sae_mtime_ns=mtimes[name], n_tokens=512, layer_index=7,
                            flow_checkpoint=meta["ckpt_path"], load_ema=meta["load_ema"],
                            noise_variance=meta["noise_variance"], noise_rule=meta["noise_rule"],
                            endpoint_errors=errors)
        tmp.replace(out/"daily.npz")
        print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.batch_size, torch.device(args.device))
