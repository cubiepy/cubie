Reference Manual
================

.. module:: cubie

.. toctree::
   :hidden:
   :maxdepth: 2
   :titlesonly:

   batchsolving/index
   odesystems/index
   integrators/index
   outputhandling/index
   memory
   backend/index
   array_interpolator
   time_logger
   cache_root
   cuda_factory
   buffer_registry
   gui/index

Cubie organises its :mod:`cubie` API into subpackages, with
:class:`~cubie.batchsolving.solver.Solver` as the main entry point for
launching batch runs.

Top-level exports
-----------------

You can import these 12 convenience names directly from ``cubie``:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Symbol
     - Description
   * - :class:`~cubie.batchsolving.solver.Solver`
     - Reusable batch ODE and DAE solver.
   * - :func:`~cubie.batchsolving.solver.solve_ivp`
     - One-call batch integration entry point.
   * - :func:`~cubie.odesystems.create_ODE_system`
     - Build a symbolic ODE or DAE system from Python or equations.
   * - :func:`~cubie.odesystems.load_cellml_model`
     - Load a CellML 1.0 or 1.1 model into a symbolic ODE system.
   * - :class:`~cubie.odesystems.SymbolicODE`
     - Symbolic ODE and DAE system container.
   * - :class:`~cubie.array_interpolator.DriverSamples`
     - Sampled time-varying driver series container.
   * - :data:`~cubie.batchsolving.ArrayTypes`
     - Type alias for host and device array types accepted by solvers.
   * - :data:`~cubie.outputhandling.summarymetrics.summary_metrics`
     - Shared registry of built-in and custom summary metrics.
   * - :data:`~cubie.memory.default_memmgr`
     - Process-wide GPU memory manager instance.
   * - :class:`~cubie.time_logger.TimeLogger`
     - Callback-based compilation and runtime timing logger.
   * - :data:`~cubie.time_logger.default_timelogger`
     - Shared process-wide timing logger instance.
   * - :class:`~cubie.result_codes.CUBIE_RESULT_CODES`
     - Per-run status bit flags decoded on the host.

Modules
-------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`Batch solving <batchsolving/index>`
     - Batch ODE and DAE solvers
       (:class:`~cubie.batchsolving.solver.Solver`,
       :func:`~cubie.batchsolving.solver.solve_ivp`), results,
       calibration, optimisation, and array managers.
   * - :doc:`ODE systems <odesystems/index>`
     - Symbolic ODE and DAE system construction
       (:func:`~cubie.odesystems.create_ODE_system`,
       :func:`~cubie.odesystems.load_cellml_model`), variable layouts,
       and code generation.
   * - :doc:`Integrators <integrators/index>`
     - Single-trajectory CUDA integrator assembly, integration
       algorithms, step controllers, loops, and matrix-free solvers.
   * - :doc:`Output handling <outputhandling/index>`
     - CUDA output callbacks, buffer sizing helpers, and summary
       metrics.
   * - :doc:`Memory <memory>`
     - GPU memory management, stream-ordered array allocation, and CUDA
       stream groups.
   * - :doc:`Backend <backend/index>`
     - CUDA JIT keyword defaults, device hardware queries, and compiled
       kernel resource inspection.
   * - :doc:`Driver interpolation <array_interpolator>`
     - Sampled time-varying driver container and spline interpolator
       (:class:`~cubie.array_interpolator.DriverSamples`,
       :class:`~cubie.array_interpolator.ArrayInterpolator`).
   * - :doc:`Time logging <time_logger>`
     - Compilation and runtime timing logger
       (:class:`~cubie.time_logger.TimeLogger`,
       :data:`~cubie.time_logger.default_timelogger`).
   * - :doc:`Cache root <cache_root>`
     - Shared on-disk cache root helpers
       (:func:`~cubie.cache_root.get_cache_root`,
       :func:`~cubie.cache_root.set_cache_root`).
   * - :doc:`CUDA factories <cuda_factory>`
     - Cached-compilation base classes
       (:class:`~cubie.CUDAFactory.CUDAFactory`,
       :class:`~cubie.CUDAFactory.CUDAFactoryConfig`,
       :class:`~cubie.CUDAFactory.MultipleInstanceCUDAFactory`).
   * - :doc:`Buffer registry <buffer_registry>`
     - Shared and local device buffer layout and allocator generation
       (:data:`~cubie.buffer_registry.buffer_registry`,
       :class:`~cubie.buffer_registry.CUDABuffer`).
   * - :doc:`GUI editors <gui/index>`
     - Optional Qt editors for inspecting and editing ODE system parameters
       and initial states.
