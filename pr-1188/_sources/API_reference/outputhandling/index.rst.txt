Output handling
===============

``cubie.outputhandling``
------------------------

.. currentmodule:: cubie.outputhandling

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   output_functions
   output_config
   output_compile_flags
   output_array_heights
   single_run_output_sizes
   batch_input_sizes
   batch_output_sizes
   output_function_cache
   summary_metrics
   register_metric

The output handling package manages CUDA device callbacks that save state
trajectories and summary calculations from integration loops. It turns loop
settings into checked configuration, builds the device functions through the
CUDA factory tools, and provides sizing helpers so callers can allocate host and
device buffers without repeating dimension logic.

.. toctree::
   :maxdepth: 2
   :caption: Subpackages
   :titlesonly:

   summarymetrics

Entry point
-----------

:doc:`OutputFunctions <output_functions>` is the main interface. Create it with loop
dimensions and requested outputs to compile CUDA functions that save solver
state, refresh summary metrics, and write reductions back to host arrays. The
factory keeps an :class:`OutputConfig` instance and rebuilds compiled callbacks
when configuration changes.

Configuration
-------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`OutputConfig <output_config>`
     - ``attrs`` container for requested outputs and summaries.
   * - :doc:`OutputCompileFlags <output_compile_flags>`
     - Compile-time flags for CUDA output kernels.

Sizing utilities
----------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`OutputArrayHeights <output_array_heights>`
     - Height metadata calculator for output arrays.
   * - :doc:`SingleRunOutputSizes <single_run_output_sizes>`
     - Shapes for single-run solver outputs.
   * - :doc:`BatchInputSizes <batch_input_sizes>`
     - Input buffer sizes for batch runs.
   * - :doc:`BatchOutputSizes <batch_output_sizes>`
     - Output buffer sizes for batch runs.

Runtime factories and registries
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`OutputFunctions <output_functions>`
     - Factory cubie uses to compile CUDA callbacks for saving state and
       summaries.
   * - :doc:`OutputFunctionCache <output_function_cache>`
     - Cache container for compiled device callables keyed by
       configuration.
   * - :doc:`summary_metrics <summary_metrics>`
     - Shared registry of registered summary metrics.
   * - :doc:`register_metric <register_metric>`
     - Decorator for registering a metric implementation with the shared
       registry.

Dependencies
------------

* Compiles CUDA callables through :class:`cubie.CUDAFactory` and
  :mod:`numba_cuda_mlir.cuda`.
* Loop buffers and output slices align with expectations from
  :mod:`cubie.integrators.loops` and related algorithm factories.
