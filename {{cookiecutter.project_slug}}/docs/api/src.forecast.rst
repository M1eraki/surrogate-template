{{cookiecutter.project_slug}}.forecast package
================================================

The :py:mod:`{{cookiecutter.project_slug}}.forecast` package implements an autoregressive
ensemble forecast pipeline. Lightning Fabric manages model inference on the
main process while `Dask distributed`_ handles all IO through
priority-based futures with configurable prefetching.

.. _Dask distributed: https://distributed.dask.org/en/stable/

Overview
--------

The package exports the following public symbols:

- :py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastConfig` and
  :py:func:`~{{cookiecutter.project_slug}}.forecast.generate_forecast_configs` -- batch
  configuration management.
- :py:class:`~{{cookiecutter.project_slug}}.forecast.ForecastModel` -- stateful
  autoregressive model wrapper.
- :py:class:`~{{cookiecutter.project_slug}}.forecast.InputReader` and
  :py:class:`~{{cookiecutter.project_slug}}.forecast.OutputWriter` -- zarr-based IO.
- :py:func:`~{{cookiecutter.project_slug}}.forecast.run_forecast` and
  :py:func:`~{{cookiecutter.project_slug}}.forecast.run_forecast_batch` -- futures-based
  orchestration loop with prefetching.
- :py:func:`~{{cookiecutter.project_slug}}.forecast.initialize_io` -- IO factory from
  Hydra config.
- :py:func:`~{{cookiecutter.project_slug}}.forecast.load_forecast_model` -- checkpoint
  loading and model construction.
- :py:func:`~{{cookiecutter.project_slug}}.forecast.setup_environment` and
  :py:func:`~{{cookiecutter.project_slug}}.forecast.initialize_client` -- runtime
  environment and Dask client setup.

The :py:class:`~{{cookiecutter.project_slug}}.forecast.prefetch.Prefetcher` class is a
submodule utility importable from ``{{cookiecutter.project_slug}}.forecast.prefetch``.
It is not re-exported at the top level of the package.

Full documentation for each symbol is in the submodule sections below.

.. autosummary::

    {{cookiecutter.project_slug}}.forecast.ForecastConfig
    {{cookiecutter.project_slug}}.forecast.generate_forecast_configs
    {{cookiecutter.project_slug}}.forecast.ForecastModel
    {{cookiecutter.project_slug}}.forecast.InputReader
    {{cookiecutter.project_slug}}.forecast.OutputWriter
    {{cookiecutter.project_slug}}.forecast.run_forecast
    {{cookiecutter.project_slug}}.forecast.run_forecast_batch
    {{cookiecutter.project_slug}}.forecast.initialize_io
    {{cookiecutter.project_slug}}.forecast.load_forecast_model
    {{cookiecutter.project_slug}}.forecast.setup_environment
    {{cookiecutter.project_slug}}.forecast.initialize_client

Submodules
----------

{{cookiecutter.project_slug}}.forecast.config module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: {{cookiecutter.project_slug}}.forecast.config
   :members:
   :undoc-members:
   :show-inheritance:

{{cookiecutter.project_slug}}.forecast.forecast\_model module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: {{cookiecutter.project_slug}}.forecast.forecast_model
   :members:
   :undoc-members:
   :show-inheritance:

{{cookiecutter.project_slug}}.forecast.runner module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: {{cookiecutter.project_slug}}.forecast.runner
   :members:
   :undoc-members:
   :show-inheritance:

{{cookiecutter.project_slug}}.forecast.prefetch module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: {{cookiecutter.project_slug}}.forecast.prefetch
   :members:
   :undoc-members:
   :show-inheritance:

{{cookiecutter.project_slug}}.forecast.checkpoint module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: {{cookiecutter.project_slug}}.forecast.checkpoint
   :members:
   :undoc-members:
   :show-inheritance:

{{cookiecutter.project_slug}}.forecast.environment module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: {{cookiecutter.project_slug}}.forecast.environment
   :members:
   :undoc-members:
   :show-inheritance:

{{cookiecutter.project_slug}}.forecast.input module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: {{cookiecutter.project_slug}}.forecast.input
   :members:
   :private-members:
   :undoc-members:
   :show-inheritance:

{{cookiecutter.project_slug}}.forecast.output module
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: {{cookiecutter.project_slug}}.forecast.output
   :members:
   :undoc-members:
   :show-inheritance:
