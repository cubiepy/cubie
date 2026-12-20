Batch solving
=============

``cubie.batchsolving``
----------------------

.. module:: cubie.batchsolving

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   solver
   solve_ivp
   solve_result
   solve_spec
   solver_settings
   calibration
   optimize
   comparison
   batch_input_handler
   batch_solver_config
   batch_solver_kernel
   system_interface

In :mod:`cubie.batchsolving`, cubie provides
:class:`~cubie.batchsolving.solver.Solver` for running batches of ODE
and DAE solves on the GPU, and
:func:`~cubie.batchsolving.solver.solve_ivp` for running a single batch
solve in one call without keeping a solver around. Cubie uses the
supporting modules here to build input grids, compile and launch the GPU
kernel, race solver configurations, and hold host or device results.

.. toctree::
   :maxdepth: 2
   :caption: Subpackages
   :titlesonly:

   arrays

Core API
--------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`Solver <solver>`
     - Reusable solver for configuring, compiling and launching batch
       integrations.
   * - :doc:`solve_ivp <solve_ivp>`
     - One-shot convenience helper for building a solver, running a
       batch, and closing the solver before returning.
   * - :doc:`SolveResult <solve_result>`
     - Host and device result containers for trajectories, summaries,
       status codes and metadata.
   * - :doc:`SolveSpec <solve_spec>`
     - Snapshot of the settings used for a solve.
   * - :doc:`Calibration <calibration>`
     - Algorithm and solver-setting timing across a representative batch
       (:meth:`Solver.calibrate <cubie.batchsolving.solver.Solver.calibrate>`).
   * - :doc:`Optimisation <optimize>`
     - Buffer-placement, loop-unrolling and launch-size tuning for one
       algorithm (:meth:`Solver.optimize <cubie.batchsolving.solver.Solver.optimize>`).
   * - :doc:`Candidate comparison <comparison>`
     - Shared timing runner used by calibration and optimisation.

Supporting infrastructure
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`BatchInputHandler <batch_input_handler>`
     - Input-grid builder and swept-parameter updater for dictionary and
       array batch inputs.
   * - :doc:`SolverSettings <solver_settings>`
     - Frozen records of user-given and resolved solver settings.
   * - :doc:`BatchSolverConfig <batch_solver_config>`
     - Compile-critical settings and disk-cache configuration for the
       batch kernel.
   * - :doc:`BatchSolverKernel <batch_solver_kernel>`
     - CUDA batch integration kernel factory and launcher.
   * - :doc:`SystemInterface <system_interface>`
     - Label-to-index lookup for a bound ODE system's states,
       observables and parameters.

Type aliases
------------

.. py:data:: ArrayTypes

   Optional array type alias covering NumPy host arrays and CUDA device or
   mapped arrays.

Dependencies
------------

- Cubie builds the batch kernel on
  :class:`~cubie.CUDAFactory.CUDAFactory`, using
  :doc:`/API_reference/integrators/algorithms` and
  :doc:`/API_reference/integrators/step_control` for loop callables and
  :doc:`/API_reference/array_interpolator` for driver interpolation.
- Cubie sizes output buffers with
  :doc:`/API_reference/outputhandling/index` and allocates memory
  through :doc:`/API_reference/memory` managers.
- Cubie exposes summary metrics registered in
  :doc:`/API_reference/outputhandling/summarymetrics` on solver results.
