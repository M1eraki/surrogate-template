#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Forecast with a sparse autoencoder spliced into the transformer.

Runs the standard forecast pipeline unchanged except for one thing:
the output of ``blocks[layer_index]`` is replaced by its SAE
reconstruction on every forward call,

.. math::

    X_t \to F_{\le l} \to h^{(l)} \to E_{\mathrm{SAE}} \to z
        \to D_{\mathrm{SAE}} \to \hat h^{(l)} \to F_{>l}
        \to \hat X_{t+1}.

Because the replacement is a forward hook and ``ForecastModel`` calls
the network once per autoregressive step, every step passes through
the bottleneck, not only the first.  The transformer and the
dictionary are both frozen; only forward passes run.

Everything else -- config resolution, init/lead-time grid, batching,
zarr layout, write-out -- is the code path of ``flow-forecast``,
so the output store lines up element-for-element with an ordinary
forecast from the same checkpoint.  That alignment is what lets the
evaluation compare the two directly.

Single-step recovery needs no separate run: the first lead time of
this forecast is one substituted step from the true initial state.

``sae.mode=identity`` installs the hook but leaves activations
unchanged.  A short identity run must reproduce the original forecast;
run it once before trusting any difference to the reconstruction.

Examples
--------
Use ``scripts/run_forecast_sae_tmux.sh``, which pins the settings of
``det_forecast_001`` so the two stores are comparable.
'''

# System modules
import logging
from pathlib import Path

# External modules
import hydra
import lightning.fabric
from omegaconf import DictConfig

# Internal modules
from flow_core.inference.environment import (
    initialize_client,
    setup_environment,
)
from flow_forecast.__main__ import _run_global_phase
from flow_forecast.forecast.checkpoint import load_forecast_model
from flow_forecast.forecast.restart import check_written_regions
from flow_forecast.forecast.runner import initialize_io, run_forecast
from MyModel.forecast_cli import _write_resolved_config
from MyModel.forecast.training_config import resolve_forecast_config
from MyModel.interpret import (
    SAESubstitution,
    load_normalisation,
    load_sae_checkpoint,
)


main_logger = logging.getLogger(__name__)


def _same_path(left: object, right: object) -> bool:
    r'''
    Compare two paths after resolving them.

    Parameters
    ----------
    left : object
        First path, or None.
    right : object
        Second path, or None.

    Returns
    -------
    bool
        True when both resolve to the same location.
    '''
    if left in (None, "") or right in (None, ""):
        return False
    return Path(str(left)).resolve() == Path(str(right)).resolve()


def _validate_against_cache(
        cfg: DictConfig,
        info: dict,
) -> None:
    r'''
    Check that the dictionary was fitted on this model's activations.

    A dictionary is only meaningful for the layer and weights whose
    activations it was trained on.  A mismatched layer is an error; a
    mismatched checkpoint or EMA setting is reported loudly, because
    it can be deliberate (e.g. probing transfer) but is usually a
    mistake.

    Parameters
    ----------
    cfg : DictConfig
        Resolved forecast configuration.
    info : dict
        Scalar metadata returned by ``load_normalisation``.

    Raises
    ------
    ValueError
        If the cache was built on a different layer.
    '''
    cached_layer = info.get("layer_index")
    if cached_layer is not None and int(cached_layer) != int(
        cfg.sae.layer_index
    ):
        raise ValueError(
            f"Cache metadata is for layer {cached_layer}, but "
            f"sae.layer_index={cfg.sae.layer_index}."
        )
    cached_ckpt = info.get("ckpt_path")
    if cached_ckpt and not _same_path(cached_ckpt, cfg.ckpt_path):
        main_logger.warning(
            "Dictionary was trained on activations of %s but the "
            "forecast loads %s.", cached_ckpt, cfg.ckpt_path,
        )
    cached_ema = info.get("load_ema")
    if cached_ema is not None and bool(cached_ema) != bool(
        cfg.get("load_ema", False)
    ):
        main_logger.warning(
            "Cache load_ema=%s but forecast load_ema=%s.",
            bool(cached_ema), bool(cfg.get("load_ema", False)),
        )


def _steps_per_forecast(cfg: DictConfig) -> tuple:
    r'''
    Forward calls per forecast and hours advanced per call.

    Parameters
    ----------
    cfg : DictConfig
        Resolved forecast configuration.

    Returns
    -------
    tuple
        Number of network calls from initial state to the final lead
        time, and the lead-time increment of one call in hours.

    Raises
    ------
    ValueError
        If the lead time is not a whole number of calls.
    '''
    import pandas as pd

    n_out = int(cfg.get("n_out_steps", 1))
    step_hours = (
        pd.Timedelta(str(cfg.step_freq)) / pd.Timedelta("1h")
    ) * n_out
    lead_hours = pd.Timedelta(str(cfg.lead_time)) / pd.Timedelta("1h")
    ratio = lead_hours / step_hours
    if abs(ratio - round(ratio)) > 1e-9:
        raise ValueError(
            f"lead_time={cfg.lead_time} is not a whole number of "
            f"{step_hours:g} h forward calls."
        )
    return int(round(ratio)), float(step_hours)


def _write_step_statistics(
        cfg: DictConfig,
        substitution: SAESubstitution,
        step_hours: float,
) -> None:
    r'''
    Write the per-step in-situ reconstruction table beside the store.

    Step ``s`` reconstructs the activations computed from the state at
    lead ``s * step_hours``; step 0 therefore sees the true initial
    state, and its explained variance must match the offline value if
    the normalisation is right.

    Parameters
    ----------
    cfg : DictConfig
        Resolved forecast configuration.
    substitution : SAESubstitution
        Substitution after the forecast loop has finished.
    step_hours : float
        Lead-time increment of one forward call.
    '''
    import pandas as pd

    stats = substitution.step_statistics()
    if stats is None or substitution.mode == "identity":
        return
    steps = substitution.steps_per_forecast
    if substitution.n_calls % steps != 0:
        main_logger.warning(
            "%d forward calls is not a multiple of %d steps per "
            "forecast; per-step attribution may be shifted.",
            substitution.n_calls, steps,
        )
    table = pd.DataFrame(
        {
            "step": stats["step"],
            "input_lead_hours": stats["step"] * step_hours,
            "output_lead_hours": (stats["step"] + 1) * step_hours,
            "explained_variance": stats["explained_variance"],
            "mean_signal_energy": stats["mean_signal_energy"],
            "n_vectors": stats["n_vectors"],
        }
    )
    path = Path(str(cfg.io.store_path)).parent / "sae_insitu_by_step.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    main_logger.info(
        "Wrote per-step in-situ statistics to %s (step 0 EV %.4f, "
        "last step EV %.4f)",
        path,
        stats["explained_variance"][0],
        stats["explained_variance"][-1],
    )


def _build_substitution(
        cfg: DictConfig,
        model: object,
        fabric: lightning.fabric.Fabric,
) -> SAESubstitution:
    r'''
    Load the dictionary and attach it to the loaded forecast model.

    Parameters
    ----------
    cfg : DictConfig
        Resolved forecast configuration with an ``sae`` section.
    model : ForecastModel
        Loaded forecast model.
    fabric : lightning.fabric.Fabric
        Fabric instance, for the target device.

    Returns
    -------
    SAESubstitution
        Substitution ready to be entered, recording per-step
        statistics.
    '''
    steps, _ = _steps_per_forecast(cfg)
    mean, scale, info = load_normalisation(str(cfg.sae.meta_path))
    _validate_against_cache(cfg, info)

    sae = load_sae_checkpoint(str(cfg.sae.sae_path))
    sae = sae.to(fabric.device)
    # Fabric wraps the module; the transformer blocks live on the
    # original object, which is where the hook has to go.
    module = getattr(model.module, "_original_module", model.module)
    main_logger.info(
        "Loaded dictionary %s (m=%d, k=%d) with normalisation from %s",
        cfg.sae.sae_path, sae.n_dict, sae.k, cfg.sae.meta_path,
    )
    return SAESubstitution(
        network=module.network,
        sae=sae,
        mean=mean.to(fabric.device),
        scale=scale,
        layer_index=int(cfg.sae.layer_index),
        mode=str(cfg.sae.mode),
        steps_per_forecast=steps,
        noise_seed=int(cfg.sae.get("noise_seed", 0)),
    )


def run_local_forecast_sae(
        fabric: lightning.fabric.Fabric,
        cfg: DictConfig,
        forecast_configs: list,
) -> None:
    r'''
    Per-worker forecast execution with the SAE substitution active.

    Mirrors ``flow_forecast.__main__.run_local_forecast`` and differs
    only in entering the substitution around the forecast loop.

    Parameters
    ----------
    fabric : lightning.fabric.Fabric
        Fabric instance for this worker.
    cfg : DictConfig
        Full Hydra configuration.
    forecast_configs : list
        Forecast configurations from the global phase.

    Raises
    ------
    RuntimeError
        If the output store has incomplete regions after the run.
    '''
    dp_rank = fabric.global_rank
    setup_environment(cfg, worker_rank=fabric.global_rank)

    with initialize_client(cfg, dp_rank=dp_rank) as client:
        input_reader, output_writer = initialize_io(cfg)
        model = load_forecast_model(cfg, fabric)
        substitution = _build_substitution(cfg, model, fabric)
        with substitution:
            run_forecast(
                client=client,
                model=model,
                input_reader=input_reader,
                output_writer=output_writer,
                forecast_configs=forecast_configs,
                dp_rank=dp_rank,
                dp_world_size=fabric.world_size,
                n_prefetch_init=cfg.dask.n_prefetch_init,
                n_prefetch_forcing=cfg.dask.n_prefetch_forcing,
                n_persist_flush=cfg.dask.n_persist_flush,
            )
        main_logger.info(
            "SAE substitution: %d forward calls intercepted, in-situ "
            "explained variance %.4f (rank %d)",
            substitution.n_calls,
            substitution.explained_variance,
            dp_rank,
        )
        if fabric.global_rank == 0:
            _, step_hours = _steps_per_forecast(cfg)
            _write_step_statistics(cfg, substitution, step_hours)

    fabric.barrier()

    if fabric.global_rank == 0:
        written = check_written_regions(
            cfg.io.store_path, cfg.io.state_variables,
        )
        if written:
            expected_last = len(output_writer.lead_times) - 1
            incomplete = {
                key: value for key, value in written.items()
                if value < expected_last
            }
            if incomplete:
                raise RuntimeError(
                    f"Output store has incomplete regions: {incomplete}"
                )
        main_logger.info("Completeness check passed")


def _launch_forecast_sae(cfg: DictConfig) -> None:
    r'''
    Resolve the config, run the global phase and launch the workers.

    Parameters
    ----------
    cfg : DictConfig
        Full Hydra configuration.

    Raises
    ------
    ValueError
        If the configuration has no ``sae`` section.
    '''
    if cfg.get("sae") is None:
        raise ValueError(
            "No 'sae' section in the config; use config_name "
            "forecast_sae."
        )
    cfg = resolve_forecast_config(cfg)
    _write_resolved_config(cfg)
    forecast_configs, _ = _run_global_phase(cfg)
    fabric = lightning.fabric.Fabric(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
        strategy=cfg.trainer.strategy,
    )
    fabric.launch(run_local_forecast_sae, cfg, forecast_configs)


@hydra.main(
    version_base=None,
    config_path="../configs/",
    config_name="forecast_sae",
)
def main_forecast_sae(cfg: DictConfig) -> None:
    r'''
    Hydra entry point for SAE-substituted forecasting.

    Parameters
    ----------
    cfg : DictConfig
        Configuration composed by Hydra.
    '''
    _launch_forecast_sae(cfg)


if __name__ == "__main__":  # pragma: no cover
    main_forecast_sae()
