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
   array_sizing_class
   output_array_heights
   single_run_output_sizes
   batch_input_sizes
   batch_output_sizes
   output_function_cache
   device_factories
   summary_metrics
   register_metric

In ``cubie.outputhandling``, cubie compiles and caches the CUDA device
functions for saving state trajectories and computing summary metrics during
integration. Cubie turns your loop output settings into a validated
:class:`~cubie.outputhandling.OutputConfig`, compiles the device callbacks
through :class:`~cubie.outputhandling.OutputFunctions`, and provides sizing
classes so you can allocate host and device buffers without repeating
dimension logic.

.. toctree::
   :maxdepth: 2
   :caption: Subpackages
   :titlesonly:

   summarymetrics

Entry point
-----------

You use :doc:`OutputFunctions <output_functions>` as the main interface. When
you construct it with loop dimensions and requested outputs, cubie stores an
:class:`~cubie.outputhandling.OutputConfig` and compiles CUDA device functions
for saving solver state, updating summary metrics, and writing window
reductions to output arrays. Whenever you update the configuration, cubie
rebuilds the compiled callbacks.

Configuration
-------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`OutputConfig <output_config>`
     - ``attrs`` container that cubie uses to store and validate requested
       outputs and summary settings.
   * - :doc:`OutputCompileFlags <output_compile_flags>`
     - Compile-time boolean flags that cubie uses to enable or disable CUDA
       output paths.

Sizing utilities
----------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`ArraySizingClass <array_sizing_class>`
     - Base sizing container where cubie provides ``nonzero`` expansion for
       safe buffer allocation.
   * - :doc:`OutputArrayHeights <output_array_heights>`
     - Height metadata that cubie computes for state, observable, and summary
       output arrays.
   * - :doc:`SingleRunOutputSizes <single_run_output_sizes>`
     - Array shapes that cubie computes for a single run's solver outputs.
   * - :doc:`BatchInputSizes <batch_input_sizes>`
     - Input buffer dimensions that cubie computes for batch runs.
   * - :doc:`BatchOutputSizes <batch_output_sizes>`
     - Output buffer dimensions that cubie computes for batch runs.

Runtime factories and registries
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`OutputFunctions <output_functions>`
     - Factory that cubie uses to compile CUDA callbacks for saving state and
       summaries.
   * - :doc:`OutputFunctionCache <output_function_cache>`
     - Cache container where cubie stores the compiled device callbacks.
   * - :doc:`Device function factories <device_factories>`
     - Low-level factories that cubie calls to compile the save-state,
       update-summary, and save-summary device callbacks.
   * - :doc:`summary_metrics <summary_metrics>`
     - Shared registry where cubie looks up summary metric implementations.
   * - :doc:`register_metric <register_metric>`
     - Decorator you use to register a summary metric implementation with the
       shared registry.

Dependencies
------------

* Cubie compiles CUDA device callbacks through
  :class:`~cubie.CUDAFactory.CUDAFactory` and :mod:`numba_cuda_mlir.cuda`.
* Cubie aligns output buffer layouts and slices with the integration loops in
  :mod:`cubie.integrators.loops`.
