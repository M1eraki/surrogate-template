Autoregressive Ensemble Forecasting
=====================================

This guide explains how to run the autoregressive ensemble forecast pipeline
provided by :py:mod:`{{cookiecutter.project_slug}}.forecast`. The pipeline performs multi-step rollouts
over an ensemble of members. Lightning Fabric manages model inference on the
main process while Dask distributed workers handle all IO in parallel. State,
forcing, and auxiliary inputs are read from zarr stores and results are written
to a zarr output store.

Overview
--------

The forecast pipeline executes the following stages for each
:py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastConfig` batch:

1. An :py:class:`~{{cookiecutter.project_slug}}.forecast.InputReader` loads zarr/netCDF inputs
   via Dask futures submitted with priority-based scheduling.
2. :py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastModel` runs on the main process
   under Lightning Fabric and advances the model over all ``lead_times``.
3. An :py:class:`~{{cookiecutter.project_slug}}.forecast.OutputWriter` writes predictions to a
   zarr output store as fire-and-forget Dask futures.

Ensemble members and initialisation times are batched through
:py:func:`~{{cookiecutter.project_slug}}.forecast.generate_forecast_configs`, which produces
independent :py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastConfig` objects.

Data
----

Training and prediction use the same variable families
(``state_variables``, ``forcing_variables``, ``auxiliary_variables``), but
they are sampled differently.

Training data structure
~~~~~~~~~~~~~~~~~~~~~~~

- Training/validation inputs come from zarr stores (typically
  ``train.zarr`` and ``val.zarr``) with a ``time`` axis.
- Each training sample contains state and forcing windows of shape
  ``(n_times, ...)``.
- Optional auxiliary variables are loaded from a netCDF file and added as
  static fields for every sample.

Prediction data structure
~~~~~~~~~~~~~~~~~~~~~~~~~

- Forecast initial states are read from zarr for the requested
  ``(init_time, ensemble)`` pairs, yielding arrays shaped ``(batch, ...)``.
- Optional forcings are read from zarr across requested lead times, yielding
  ``(batch, lead_time, ...)``.
- Optional auxiliary fields are loaded from netCDF for forecasting, then
  indexed by ensemble to produce ``(batch, ...)`` arrays.
- Auxiliary loading is activated only when both ``auxiliary_path`` and
  ``auxiliary_variables`` are configured.

State vs forcing vs auxiliary
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **State data**: model state variables that are advanced autoregressively and
  written as outputs.
- **Forcing data**: known time-varying inputs used during rollout but not
  directly written as forecast targets.
- **Auxiliary data**: static context fields (for example masks/mesh geometry)
  loaded once from netCDF and reused at each forecast step.

Auxiliary ensemble behavior
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- If auxiliary data has no ``ensemble`` dimension, a singleton ensemble axis
  is added and reused for all requested members.
- If auxiliary data includes ``ensemble``, requested ensemble members are
  mapped to available entries (with wrap-around when needed).

Prediction output structure
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- After prediction, only state variables are written to the output zarr store.
- Output arrays are indexed by ``init_time``, ``lead_time``, and
  ``ensemble``, plus the original spatial/state dimensions.
- Unwritten forecast regions remain ``NaN`` until the corresponding write is
  executed.

Configuration
-------------

:py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastConfig` is a dataclass that holds all
parameters required for a single forecast batch:

- ``init_times`` – ``pd.DatetimeIndex`` of initialisation datetimes for
  this batch.
- ``lead_times`` – ``pd.TimedeltaIndex`` of all lead times to produce.
- ``ens_mems`` – integer array of ensemble member indices for this batch.
- ``n_store_freq`` – size of each lead-time write chunk; controls how
  iteration over the config yields sub-sequences of ``lead_times``.

Iterating over a :py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastConfig` (``for chunk in
config``) yields successive ``pd.TimedeltaIndex`` slices of length
``n_store_freq``.  This is the mechanism by which the forecast runner
subdivides a long forecast into sequential write operations.

``batch_size`` is **not** a :py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastConfig`
field — it is consumed only by
:py:func:`~{{cookiecutter.project_slug}}.forecast.generate_forecast_configs` to control how many
``(init_time, ens_mem)`` pairs are grouped into each config object.

:py:func:`~{{cookiecutter.project_slug}}.forecast.generate_forecast_configs` accepts a Hydra
``DictConfig`` with the keys: ``init_start``, ``init_end``, ``init_freq``
(forwarded to :func:`pandas.date_range`); ``lead_time`` and ``step_freq``
(forwarded to :func:`pandas.timedelta_range`); plus ``ensemble_size``,
``batch_size``, and ``n_store_freq``.

.. code-block:: python

   import pandas as pd
   from omegaconf import OmegaConf
   from {{cookiecutter.project_slug}}.forecast import generate_forecast_configs

   cfg = OmegaConf.create({
       "init_start": "2020-01-01T00:00",
       "init_end": "2020-01-03T00:00",
       "init_freq": "1D",
       "lead_time": "240h",
       "step_freq": "6h",
       "ensemble_size": 3,
       "batch_size": 3,
       "n_store_freq": 2,
   })

   for config in generate_forecast_configs(cfg):
       print(config.init_times, config.ens_mems)

Multi-Step Input and Output
---------------------------

The forecast stack supports multi-step input windows and multi-step prediction
chunks. :py:class:`~{{cookiecutter.project_slug}}.forecast.InputReader` loads historical state slices
ending at each initialisation time, and
:py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastModel` advances the autoregressive window by
appending each module output and retaining the trailing input context.

Input windows
~~~~~~~~~~~~~

``n_in_steps`` defines how many consecutive state time steps are loaded for
each forecast initialisation. The configured ``init_time`` is the final entry
of that window. If ``n_in_steps`` is greater than one, ``step_freq`` defines
the spacing between the loaded states.

- ``load_states`` returns arrays shaped ``(batch, n_in_steps, ...)``.
- For ``n_in_steps=2`` and ``step_freq="6h"``, the loaded states correspond
  to ``[T-6h, T]`` for an initialisation time ``T``.
- ``step_freq`` is required when ``n_in_steps > 1`` because the historical
  offsets are derived from :py:func:`pandas.Timedelta`.

Forcing windows
~~~~~~~~~~~~~~~

The forcing window contains both the historical context and the future forcing
steps needed for the rollout. :py:class:`~{{cookiecutter.project_slug}}.forecast.InputReader` therefore
loads forcing arrays with shape ``(batch, n_in_steps + len(lead_times), ...)``.

- The first ``n_in_steps`` entries cover the historical window ending at
  ``init_time``.
- The remaining entries correspond to ``init_time + lead_times``.
- For ``n_in_steps=2`` and three requested lead times, the forcing time axis
  has length five.

Prediction chunks
~~~~~~~~~~~~~~~~~

``n_out_steps`` defines how many forecast steps a module emits per forward
call. :py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastModel` validates that every returned
tensor has this time-axis length, updates the rolling state window, and
concatenates the prediction chunks into the final trajectory.

- ``advance(n)`` performs ``n`` autoregressive calls, not ``n`` single-step
  updates.
- The returned forecast arrays therefore have shape
  ``(batch, n * n_out_steps, ...)``.
- The internal state always retains the trailing ``n_in_steps`` entries after
  each call.

Moving-window example
~~~~~~~~~~~~~~~~~~~~~

For :py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastModel` the state is advanced using a
shifting window over the time axis. With ``n_in_steps=2`` and
``n_out_steps=2``, an initialisation at time ``T`` uses state ``[T-6h, T]``.
The first ``advance(n=1)`` call yields predictions at ``[T+6h, T+12h]`` and
updates the internal state to ``[T+6h, T+12h]`` (dropping ``T-6h`` and ``T``).
The second call would predict ``[T+18h, T+24h]`` and update state to
``[T+18h, T+24h]``.

For forcing variables, the window includes historical context plus requested
future lead times. With ``n_in_steps=2`` and ``lead_times=[6h, 12h, 18h, 24h]``
the loaded forcing axis is:

- historical: ``[T-6h, T]``
- future: ``[T+6h, T+12h, T+18h, T+24h]``

Each module advance consumes a moving slice of length ``n_in_steps + n_out_steps``.
The first call uses ``[T-6h .. T+12h]``, the second call uses ``[T+6h .. T+24h]``.
This is consistent with chunked rollout of multiple lead times, where the
full lead set is produced by repeated calls to ``advance``.

.. code-block:: yaml

   n_in_steps: 2
   n_out_steps: 2
   step_freq: "6h"

.. note::

   ``n_store_freq`` should be divisible by ``n_out_steps`` so each write chunk
   aligns with the model output chunks. The framework does not validate this
   constraint.

I/O: reading inputs and writing outputs
-----------------------------------------

InputReader
~~~~~~~~~~~

:py:class:`~{{cookiecutter.project_slug}}.forecast.InputReader` opens three categories of dataset:

- **State** – a zarr store (``data_path``) containing the initial model
  state variables.
- **Forcing** – an optional zarr store supplying time-varying external inputs
  that are not forecast targets.
- **Auxiliary** – optional static fields loaded from netCDF (e.g.
  land–sea mask, grid geometry).

The private method :py:meth:`~{{cookiecutter.project_slug}}.forecast.InputReader._open_optional_dataset`
provides a unified interface for datasets that may or may not be present: it
returns ``None`` when optional variables are not configured; for forcings, it
can use either a dedicated zarr path or the default state dataset.

OutputWriter
~~~~~~~~~~~~

:py:class:`~{{cookiecutter.project_slug}}.forecast.OutputWriter` manages a zarr output store with
dimensions ``(init_time, lead_time, ensemble, ...)`` where trailing
dimensions follow each state variable's spatial layout in the reference store.

- When ``recreate=True`` the store is deleted and re-created; otherwise the
  writer verifies that the existing store has the expected shape before
  writing into it.
- Each call to the write method targets a specific ``(init_time, lead_time,
  ensemble)`` region so that results from concurrent Dask tasks land in the
  correct slice of the output array.

Forecast runner and Dask IO
---------------------------

:py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastModel` wraps a
:py:class:`~{{cookiecutter.project_slug}}.modules.ForecastModule` and runs entirely on the main
process under Lightning Fabric. This decoupling from Dask enables
multi-GPU strategies such as FSDP and DDP.

Device placement and mixed-precision autocast are delegated entirely to a
:py:class:`lightning.fabric.Fabric` instance stored as
``ForecastModel.fabric``. The module setter calls ``fabric.setup(module)``
to handle both single-GPU and multi-GPU distribution transparently.
``fabric.autocast()`` provides the precision context for each forward
pass.

All IO -- reading states, auxiliary data, and forcings, as well as
writing trajectories -- is offloaded to Dask workers via
``client.submit`` with priority-based scheduling. The
:py:func:`~{{cookiecutter.project_slug}}.forecast.run_forecast` function orchestrates the
outer loop over forecast configurations, while
:py:func:`~{{cookiecutter.project_slug}}.forecast.run_forecast_batch` handles the inner
loop over lead-time chunks for a single batch.

Prefetching
~~~~~~~~~~~

Two prefetch depth parameters control how far ahead IO tasks are
submitted relative to the current inference step.

- ``n_prefetch_init`` (default ``1``) governs how many additional
  configurations' states and auxiliary data are submitted before
  the runner blocks on the current batch.
- ``n_prefetch_forcing`` (default ``3``) governs how many forcing
  chunks are submitted ahead of the current lead-time chunk.

These are configured in the ``dask:`` section of
``configs/forecast.yaml``:

.. code-block:: yaml

   dask:
     n_prefetch_init: 1
     n_prefetch_forcing: 3

Higher values increase memory consumption on Dask workers but reduce
idle time between inference steps. The defaults are suitable for
most workloads.

Priority scheduling
~~~~~~~~~~~~~~~~~~~

Dask futures are submitted with explicit priorities so that the
scheduler favours reads that inference needs soonest:

- States and auxiliary reads use ``priority=1``.
- Forcing reads use ``priority=2`` (highest among IO tasks).
- Trajectory writes use ``priority=-1`` (fire-and-forget).

Write futures are not awaited during the main loop. After all
forecast configurations have been processed,
:py:func:`~{{cookiecutter.project_slug}}.forecast.run_forecast` calls
``distributed.wait()`` on the collected write futures to guarantee
data integrity before returning.

Conceptual data-flow::

   Main process (Fabric)          Dask workers (IO)
   =====================          =================
   run_forecast                   submit(load_states, priority=1)
     |                            submit(load_auxiliary, priority=1)
     +-- run_forecast_batch       submit(load_forcings, priority=2)
     |     set_state(result)
     |     set_auxiliary(result)
     |     advance(n=...)
     |     submit(write, priority=-1)
     |
     +-- wait(all_write_futures)

The :py:class:`~{{cookiecutter.project_slug}}.forecast.prefetch.Prefetcher` class provides
a reusable deque-based iterator for submitting work ahead of
consumption. It maintains a bounded window of in-flight futures
and yields results in submission order.

.. autosummary::

   {{cookiecutter.project_slug}}.forecast.runner.run_forecast
   {{cookiecutter.project_slug}}.forecast.runner.run_forecast_batch
   {{cookiecutter.project_slug}}.forecast.runner.initialize_io
   {{cookiecutter.project_slug}}.forecast.prefetch.Prefetcher

Hardware and precision
----------------------

Device placement and mixed-precision control are configured through the
``trainer:`` section of ``configs/forecast.yaml``. This section contains a
subset of trainer keys used to configure Lightning Fabric for inference.
Unlike the full ``trainer:`` block in ``configs/train.yaml``, it omits
training-specific fields such as ``max_epochs``.

The three keys and their defaults are:

.. code-block:: yaml

   trainer:
     accelerator: "cpu"      # 'cpu', 'gpu', or 'mps'
     devices: 1              # int or list of device indices
     precision: "32-true"    # '32-true', 'bf16-mixed', '16-mixed'

Lightning Fabric is a lightweight wrapper from the PyTorch Lightning project
that handles device placement and mixed-precision arithmetic without requiring
a full training loop setup. These values are consumed by
:py:func:`~{{cookiecutter.project_slug}}.forecast.setup_environment`
to construct a :py:class:`lightning.fabric.Fabric` instance. That
instance is passed directly to :py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastModel`.
The model's ``module.setter`` calls ``fabric.setup(module)`` once for
device placement. Each forward pass in ``_step`` then runs inside
``fabric.autocast()`` for precision control.

To run inference on a GPU with bfloat16 mixed precision, override the
``trainer`` keys from the command line:

.. code-block:: bash

   python scripts/forecast.py \
       trainer.accelerator=gpu \
       trainer.devices=1 \
       trainer.precision=bf16-mixed \
       ckpt_path=data/models/flow/my_model.ckpt \
       ...

A ``computer/`` profile (e.g. ``configs/computer/modern_multicuda.yaml``)
can also set these keys as a group so the same override applies to both
training and forecasting runs:

.. code-block:: yaml

   # configs/computer/modern_multicuda.yaml
   trainer:
     accelerator: "gpu"
     devices: [0, 1]
     precision: "bf16-mixed"

To apply a computer profile, pass it with the ``+computer=`` flag. The
``+`` prefix instructs Hydra to merge a config group that is not listed
in the file defaults:

.. code-block:: bash

   python scripts/forecast.py +computer=modern_multicuda \
       ckpt_path=data/models/best.ckpt

This overrides the ``trainer:`` defaults with the GPU settings defined
in the chosen profile (``accelerator``, ``devices``, ``precision``).

.. note::

   ``ForecastModel`` retains a separate ``dtype`` parameter (default
   ``torch.float32``) for state tensor storage. This is independent of the
   Fabric ``precision`` setting, which controls model weight and activation
   dtype. State tensors remain in full precision regardless of autocast.

API References
~~~~~~~~~~~~~~

.. autosummary::

   {{cookiecutter.project_slug}}.forecast.forecast_model.ForecastModel
   {{cookiecutter.project_slug}}.forecast.environment.setup_environment
   {{cookiecutter.project_slug}}.forecast.environment.initialize_client
   {{cookiecutter.project_slug}}.forecast.checkpoint.load_forecast_model

Running a forecast
------------------

The Hydra entry point is ``scripts/forecast.py``. Configuration is assembled
from files under ``configs/`` (``data/``, ``forecast_module/``, ``computer/``)
and can be overridden on the command line:

.. code-block:: bash

   python scripts/forecast.py \
       forecast_module=generative_flow \
       +computer=macbook \
       ckpt_path=data/models/flow/my_model.ckpt \
       io.data_path=data/train_data/wb2_64x32 \
       init_start='2020-01-01' \
       init_end='2020-01-07' \
       init_freq='1D' \
       lead_time='240h' \
       step_freq='6h' \
       ensemble_size=3 \
       batch_size=4 \
       n_store_freq=2

Key config groups:

- ``data/`` (e.g. ``wb2_64x32.yaml``) – dataset paths and variable lists.
- ``forecast_module/`` (e.g. ``generative_flow.yaml``) – module class and
  checkpoint path.
- ``computer/`` (e.g. ``macbook.yaml``) – ``trainer`` hardware keys
  (accelerator, devices, precision).
- ``trainer:`` inline block – device and precision defaults (see
  `Hardware and precision`_ above).
