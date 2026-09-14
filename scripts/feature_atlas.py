#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Stage 3 of the SAE workflow: build a per-feature atlas.

Running the trained dictionary over the whole activation cache and
accumulating statistics turns 4096 anonymous dictionary atoms into a
searchable table.  Everything downstream reads from here:

* **Usage distribution.** The training log's ``dead_frac`` is a weak
  signal at batch size 8192 -- with 32 active latents per sample there
  are ~64 firings per atom per batch, so an atom that fires once per
  batch is effectively unused yet never flagged.  The firing *rate*
  computed here is what shows whether the dictionary is really being
  used or whether a long tail is idling.
* **Geographic maps.** Token index is a fixed geographic address, so
  the mean activation across the 512 tokens reshapes directly into a
  32 x 16 map of where a feature lives.
* **Activation time series.** One value per feature per snapshot.
  This is the single most reusable artefact: seasonal and diurnal
  profiles, power spectra (the diurnal, annual and 30-60 day MJO
  bands), correlations against physical indices, and the search for
  peak-activation composites are all cheap offline computations on
  top of it.

The model is not needed here -- the cache already holds its
activations -- so this runs in a couple of minutes once the cache is
read.

Examples
--------
Build the atlas for the main dictionary::

    python scripts/feature_atlas.py
'''

# System modules
import logging
from pathlib import Path

# External modules
import hydra
from omegaconf import DictConfig

# Internal modules


main_logger = logging.getLogger(__name__)


def _load_sae(
        sae_path: str,
        device: object,
) -> object:
    r'''
    Rebuild a trained sparse autoencoder from its checkpoint.

    Parameters
    ----------
    sae_path : str
        Path to the ``sae.pt`` written by ``scripts/train_sae.py``.
    device : torch.device
        Device the autoencoder is moved to.

    Returns
    -------
    TopKSAE
        Autoencoder in eval mode with trained weights loaded.
    '''
    import torch

    from MyModel.interpret import TopKSAE

    payload = torch.load(
        sae_path, map_location="cpu", weights_only=False
    )
    sae = TopKSAE(
        n_input=payload["n_input"],
        n_dict=payload["n_dict"],
        k=payload["k"],
        k_aux=payload["k_aux"],
        aux_alpha=payload["aux_alpha"],
    )
    sae.load_state_dict(payload["state_dict"])
    sae.eval()
    sae.requires_grad_(False)
    main_logger.info(
        "Loaded dictionary %s: n_dict=%d, k=%d, frozen_decoder=%s",
        sae_path,
        payload["n_dict"],
        payload["k"],
        payload.get("freeze_decoder", False),
    )
    return sae.to(device)


def _accumulate_atlas(
        sae: object,
        cache: object,
        device: object,
        snapshots_per_batch: int,
) -> dict:
    r'''
    Stream the cache through the encoder and accumulate statistics.

    Activations are never stored in full: 3e7 vectors times 4096
    latents would be 1e11 numbers.  Only per-feature reductions are
    kept, which is why the accumulators below are written as running
    sums rather than as a second pass over stored activations.

    Parameters
    ----------
    sae : TopKSAE
        Trained dictionary.
    cache : np.ndarray
        Activation cache shaped ``(n_snapshots, n_tokens, n_input)``.
    device : torch.device
        Device the encoder runs on.
    snapshots_per_batch : int
        Number of snapshots encoded per step.

    Returns
    -------
    dict
        Accumulated arrays: ``fire_count``, ``act_sum``, ``act_max``,
        ``geo_sum``, ``geo_fire`` and ``series``.
    '''
    import numpy as np
    import torch

    n_snapshots, n_tokens, _ = cache.shape
    n_dict = sae.n_dict

    fire_count = torch.zeros(n_dict, dtype=torch.float64)
    act_sum = torch.zeros(n_dict, dtype=torch.float64)
    act_max = torch.zeros(n_dict, dtype=torch.float32)
    geo_sum = torch.zeros(n_dict, n_tokens, dtype=torch.float64)
    geo_fire = torch.zeros(n_dict, n_tokens, dtype=torch.float64)
    # One activation value per feature per snapshot; at 4096 x 58439
    # this is ~1 GB in float32, which is worth it because every later
    # temporal analysis reads from it instead of re-encoding.
    series = np.zeros((n_dict, n_snapshots), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n_snapshots, snapshots_per_batch):
            stop = min(start + snapshots_per_batch, n_snapshots)
            chunk = np.asarray(
                cache[start:stop], dtype=np.float32
            )
            batch = torch.from_numpy(chunk).to(device)
            n_batch = batch.shape[0]

            acts, _ = sae.encode(
                batch.reshape(-1, batch.shape[-1])
            )
            acts = acts.reshape(n_batch, n_tokens, n_dict)
            fired = acts != 0

            fire_count += fired.sum(dim=(0, 1)).double().cpu()
            act_sum += acts.sum(dim=(0, 1)).double().cpu()
            act_max = torch.maximum(
                act_max,
                acts.amax(dim=(0, 1)).float().cpu(),
            )
            geo_sum += acts.sum(dim=0).T.double().cpu()
            geo_fire += fired.sum(dim=0).T.double().cpu()
            series[:, start:stop] = (
                acts.mean(dim=1).T.float().cpu().numpy()
            )

            if (start // snapshots_per_batch) % 200 == 0:
                main_logger.info(
                    "Encoded %d / %d snapshots", stop, n_snapshots
                )

    return {
        "fire_count": fire_count.numpy(),
        "act_sum": act_sum.numpy(),
        "act_max": act_max.numpy(),
        "geo_sum": geo_sum.numpy(),
        "geo_fire": geo_fire.numpy(),
        "series": series,
    }


def _summarise_usage(
        totals: dict,
        n_samples: int,
) -> dict:
    r'''
    Convert raw accumulators into per-feature usage statistics.

    Parameters
    ----------
    totals : dict
        Accumulators returned by :func:`_accumulate_atlas`.
    n_samples : int
        Total number of token vectors encoded.

    Returns
    -------
    dict
        ``fire_rate``, ``mean_act`` (conditional on firing) and
        ``max_act`` per feature.
    '''
    import numpy as np

    fire_count = totals["fire_count"]
    fire_rate = fire_count / float(n_samples)
    # Mean magnitude *given* the feature fired: a feature that fires
    # rarely but strongly is a sharp detector, while one that fires
    # constantly and weakly is closer to a bias direction.
    mean_act = np.divide(
        totals["act_sum"],
        fire_count,
        out=np.zeros_like(totals["act_sum"]),
        where=fire_count > 0,
    )
    return {
        "fire_rate": fire_rate,
        "mean_act": mean_act,
        "max_act": totals["act_max"],
    }


def _log_usage_report(
        usage: dict,
        k: int,
        n_dict: int,
) -> None:
    r'''
    Log the dictionary's usage profile.

    Parameters
    ----------
    usage : dict
        Output of :func:`_summarise_usage`.
    k : int
        Latents kept per sample, i.e. the exact L0.
    n_dict : int
        Number of dictionary atoms.
    '''
    import numpy as np

    fire_rate = usage["fire_rate"]
    # If every atom were used equally often, each would fire on a
    # k/n_dict fraction of samples. Deviation from this reference is
    # what "the dictionary is unevenly used" means quantitatively.
    uniform_rate = k / n_dict
    order = np.argsort(fire_rate)[::-1]
    sorted_rate = fire_rate[order]
    cumulative = np.cumsum(sorted_rate) / sorted_rate.sum()
    n_for_90 = int(np.searchsorted(cumulative, 0.90) + 1)

    main_logger.info("Uniform reference fire rate: %.5f", uniform_rate)
    main_logger.info(
        "Fire rate: min %.6f, median %.6f, max %.6f",
        float(fire_rate.min()),
        float(np.median(fire_rate)),
        float(fire_rate.max()),
    )
    for threshold in (1e-6, 1e-5, 1e-4):
        n_below = int((fire_rate < threshold).sum())
        main_logger.info(
            "Features firing on < %.0e of samples: %d (%.1f%%)",
            threshold,
            n_below,
            100.0 * n_below / n_dict,
        )
    main_logger.info(
        "%d of %d features (%.1f%%) carry 90%% of all firings",
        n_for_90,
        n_dict,
        100.0 * n_for_90 / n_dict,
    )


def atlas_task(cfg: DictConfig) -> None:
    r'''
    Build and write the per-feature atlas.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration composed by Hydra.
    '''
    import numpy as np
    import torch

    from MyModel.interpret import token_coordinates

    device = torch.device(
        cfg.device
        if cfg.get("device", None) is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    cache = np.load(cfg.cache_path, mmap_mode="r")
    metadata = np.load(cfg.meta_path)
    n_snapshots, n_tokens, _ = cache.shape
    main_logger.info(
        "Cache %s: %d snapshots x %d tokens",
        cfg.cache_path,
        n_snapshots,
        n_tokens,
    )

    sae = _load_sae(cfg.sae_path, device)
    totals = _accumulate_atlas(
        sae, cache, device, int(cfg.snapshots_per_batch)
    )

    n_samples = n_snapshots * n_tokens
    usage = _summarise_usage(totals, n_samples)
    _log_usage_report(usage, k=sae.k, n_dict=sae.n_dict)

    # Mean activation per token position, reshaped into the model's
    # own longitude-by-latitude patch grid.
    geo_mean = (
        totals["geo_sum"] / float(n_snapshots)
    ).reshape(sae.n_dict, 32, 16).astype(np.float32)
    geo_rate = (
        totals["geo_fire"] / float(n_snapshots)
    ).reshape(sae.n_dict, 32, 16).astype(np.float32)

    token_lon, token_lat = token_coordinates(degrees=True)
    times = metadata["times"]
    # Cached times are CF hours since 1959-01-01; the values stay
    # below 2**24 so the float32 round-trip through the dataset is
    # exact and the calendar fields below are trustworthy.
    stamps = np.datetime64("1959-01-01") + times.astype(
        "int64"
    ).astype("timedelta64[h]")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "series.npy", totals["series"])
    np.savez(
        out_dir / "atlas.npz",
        fire_rate=usage["fire_rate"],
        mean_act=usage["mean_act"],
        max_act=usage["max_act"],
        geo_mean=geo_mean,
        geo_rate=geo_rate,
        token_lon=token_lon,
        token_lat=token_lat,
        times=times,
        stamps=stamps.astype("datetime64[h]").astype(np.int64),
        n_dict=np.int64(sae.n_dict),
        k=np.int64(sae.k),
        n_snapshots=np.int64(n_snapshots),
        sae_path=str(cfg.sae_path),
        cache_path=str(cfg.cache_path),
    )
    main_logger.info(
        "Wrote %s and %s",
        out_dir / "atlas.npz",
        out_dir / "series.npy",
    )


@hydra.main(
    version_base=None,
    config_path="../configs/",
    config_name="sae_atlas",
)
def main_atlas(cfg: DictConfig) -> None:
    r'''
    Hydra entry point for feature-atlas construction.

    Parameters
    ----------
    cfg : DictConfig
        Configuration composed by Hydra.
    '''
    atlas_task(cfg)


if __name__ == "__main__":
    main_atlas()
