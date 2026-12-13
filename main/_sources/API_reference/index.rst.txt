Reference Manual
================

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
   gui/index

The :mod:`cubie` API is organized into subpackages. The main entry point is
:class:`cubie.batchsolving.Solver` for launching batch runs. The following
pages describe each top-level module inside :mod:`cubie`.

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
     - Sampled time-varying driver container
       (:class:`~cubie.array_interpolator.DriverSamples`).
   * - :doc:`Time logging <time_logger>`
     - Compilation and runtime timing logger
       (:class:`~cubie.time_logger.TimeLogger`,
       :data:`~cubie.time_logger.default_timelogger`).
   * - :doc:`GUI Editors <gui/index>`
     - Optional Qt-based editors for ODE system parameters, states, and
       pre-parse dictionaries.
