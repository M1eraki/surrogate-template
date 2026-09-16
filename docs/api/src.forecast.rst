MyModel.forecast package
==============================================

The :py:mod:`MyModel.forecast` package implements an autoregressive
ensemble forecast pipeline. The pipeline separates into two phases: a
**global phase** that validates inputs and creates the output store in the
main process, and a **local phase** where each Fabric worker runs inference
with its own Dask client.  `Dask distributed`_ handles all IO through
persist-based prefetching and ``dask.delayed`` region writes.

.. _Dask distributed: https://distributed.dask.org/en/stable/

Overview
--------

The package exports the following public symbols:

- :py:class:`~MyModel.forecast.ForecastConfig` and
  :py:func:`~MyModel.forecast.generate_forecast_configs` -- batch
  configuration management with data-parallel-aware batch sizing.
- :py:class:`~MyModel.forecast.ForecastModel` -- stateful
  autoregressive model wrapper.
- :py:class:`~MyModel.forecast.InputReader` and
  :py:class:`~MyModel.forecast.OutputWriter` -- zarr-based IO.
  :py:class:`~MyModel.forecast.OutputWriter` writes predictions
  directly to zarr via ``dask.delayed`` region writes without xarray in the
  write path.
- :py:func:`~MyModel.forecast.run_forecast` and
  :py:func:`~MyModel.forecast.run_batch` -- persist-based
  orchestration loop with prefetching and DP-rank-strided config iteration.
- :py:func:`~MyModel.forecast.initialize_io` -- IO factory from
  Hydra config.
- :py:func:`~MyModel.forecast.load_forecast_model` -- checkpoint
  loading and model construction.
- :py:func:`~MyModel.forecast.setup_environment` and
  :py:func:`~MyModel.forecast.initialize_client` -- runtime
  environment (with per-worker seeds) and Dask client setup (with per-worker
  scheduler selection).
- Seven global validation functions from
  :py:mod:`~MyModel.forecast.validation`:
  :py:func:`~MyModel.forecast.validate_initial_conditions`,
  :py:func:`~MyModel.forecast.validate_auxiliary`,
  :py:func:`~MyModel.forecast.validate_forcing`,
  :py:func:`~MyModel.forecast.validate_checkpoint`,
  :py:func:`~MyModel.forecast.validate_output_store`,
  :py:func:`~MyModel.forecast.create_output_store`, and
  :py:func:`~MyModel.forecast.validate_dask_addresses`.
  These run before ``fabric.launch()`` to catch configuration errors early.

Full documentation for each symbol is in the submodule sections below.

.. autosummary::

    MyModel.forecast.ForecastConfig
    MyModel.forecast.generate_forecast_configs
    MyModel.forecast.ForecastModel
    MyModel.forecast.InputReader
    MyModel.forecast.OutputWriter
    MyModel.forecast.run_forecast
    MyModel.forecast.run_batch
    MyModel.forecast.initialize_io
    MyModel.forecast.load_forecast_model
    MyModel.forecast.setup_environment
    MyModel.forecast.initialize_client
    MyModel.forecast.validate_initial_conditions
    MyModel.forecast.validate_auxiliary
    MyModel.forecast.validate_forcing
    MyModel.forecast.validate_checkpoint
    MyModel.forecast.validate_output_store
    MyModel.forecast.create_output_store
    MyModel.forecast.validate_dask_addresses

Submodules
----------

MyModel.forecast.validation module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: MyModel.forecast.validation
   :members:
   :undoc-members:
   :show-inheritance:

flow_forecast.forecast.config module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: flow_forecast.forecast.config
   :members:
   :undoc-members:
   :show-inheritance:

MyModel.forecast.forecast\_model module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: MyModel.forecast.forecast_model
   :members:
   :undoc-members:
   :show-inheritance:

flow_forecast.forecast.runner module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: flow_forecast.forecast.runner
   :members:
   :undoc-members:
   :show-inheritance:

MyModel.forecast.checkpoint module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: MyModel.forecast.checkpoint
   :members:
   :undoc-members:
   :show-inheritance:

flow_core.inference.environment module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: flow_core.inference.environment
   :members:
   :undoc-members:
   :show-inheritance:

flow_forecast.forecast.input module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: flow_forecast.forecast.input
   :members:
   :private-members:
   :undoc-members:
   :show-inheritance:

MyModel.forecast.output module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: MyModel.forecast.output
   :members:
   :undoc-members:
   :show-inheritance:
