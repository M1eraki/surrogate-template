MyModel.modules package
===================

The :py:mod:`MyModel.modules` package contains high-level training and forecasting
module abstractions built on PyTorch Lightning. It connects network forward
passes with pre/post pipelines and centralizes shared orchestration logic.

Overview
--------

- :py:mod:`MyModel.modules.forecast_module` provides a pure abstract base class
   for single-step forecast modules.  Subclasses implement
   :py:meth:`~MyModel.modules.forecast_module.ForecastModule.forward`;
   prediction-loop and zarr I/O logic lives outside this class.
- :py:mod:`MyModel.modules.train_module` provides an abstract training module with
   common Lightning hooks, EMA handling, and optimizer/scheduler setup.
- :py:mod:`MyModel.modules.utils` provides helper functions for input processing,
   latent target preparation, and parameter-group construction.

Submodules
----------

MyModel.modules.forecast\_module module
-----------------------------------

.. automodule:: MyModel.modules.forecast_module
   :members:
   :undoc-members:
   :show-inheritance:

MyModel.modules.train\_module module
--------------------------------

.. automodule:: MyModel.modules.train_module
   :members:
   :undoc-members:
   :show-inheritance:

MyModel.modules.utils module
------------------------

.. automodule:: MyModel.modules.utils
   :members:
   :undoc-members:
   :show-inheritance:

Module contents
---------------

.. automodule:: MyModel.modules
   :members:
   :undoc-members:
   :show-inheritance:
