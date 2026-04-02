MyModel.pipelines package
=====================

The :py:mod:`MyModel.pipelines` package provides composable preprocessing and
postprocessing layers for variable transforms between physical space and latent
network space.

Overview
--------

This package defines:

- base interfaces for pre-processing
   (:py:class:`MyModel.pipelines.pre_module.PreModule`) and post-processing
   (:py:class:`MyModel.pipelines.post_module.PostModule`),
- sequential composition containers
   (:py:class:`MyModel.pipelines.PrePipeline`,
   :py:class:`MyModel.pipelines.PostPipeline`), and
- concrete implementations for normalization, tendency conversion, and
   lower-bound enforcement.

These components are used by training and forecasting modules to keep data
transforms explicit, configurable, and testable.

Base modules
------------

MyModel.pipelines.pre\_module module
--------------------------------

.. automodule:: MyModel.pipelines.pre_module
   :members:
   :undoc-members:
   :show-inheritance:

MyModel.pipelines.post\_module module
---------------------------------

.. automodule:: MyModel.pipelines.post_module
   :members:
   :undoc-members:
   :show-inheritance:

Implementations
---------------

MyModel.pipelines.bounding module
-----------------------------

.. automodule:: MyModel.pipelines.bounding
   :members:
   :undoc-members:
   :show-inheritance:

MyModel.pipelines.normalization module
----------------------------------

.. automodule:: MyModel.pipelines.normalization
   :members:
   :undoc-members:
   :show-inheritance:

MyModel.pipelines.pipelines module
------------------------------

.. automodule:: MyModel.pipelines.pipelines
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

MyModel.pipelines.tendency module
-----------------------------

.. automodule:: MyModel.pipelines.tendency
   :members:
   :undoc-members:
   :show-inheritance:

Other utilities
---------------

MyModel.pipelines.utils module
--------------------------

.. automodule:: MyModel.pipelines.utils
   :members:
   :undoc-members:
   :show-inheritance:

Module contents
---------------

.. automodule:: MyModel.pipelines
   :members:
   :undoc-members:
   :show-inheritance:
