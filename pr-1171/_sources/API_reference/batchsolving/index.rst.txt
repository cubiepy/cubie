Batch solving
=============

``cubie.batchsolving``
----------------------

.. currentmodule:: cubie.batchsolving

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

In :mod:`cubie.batchsolving`, cubie provides :class:`Solver` for running
batches of ODE and DAE solves on the GPU, and :func:`solve_ivp` for
running a single batch solve in one call without keeping a solver
around. Cubie uses the supporting modules here to build input grids,
compile and launch the GPU kernel, race solver configurations, and hold
host or device results.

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
     - One-shot convenience function that builds a solver, runs a batch,
       and closes the solver before returning.
   * - :doc:`SolveResult <solve_result>`
     - Host and device result containers for trajectories, summaries,
       status codes and metadata.
   * - :doc:`SolveSpec <solve_spec>`
     - Snapshot of the settings used for a solve.
   * - :doc:`Calibration <calibration>`
     - Races algorithm and solver settings on a representative batch and
       picks the fastest (:meth:`Solver.calibrate`).
   * - :doc:`Optimisation <optimize>`
     - Times buffer placement, loop unrolling and launch size for one
       algorithm and keeps the fastest (:meth:`Solver.optimize`).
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
     - Builds aligned input grids from dicts or arrays and updates swept
       parameters.
   * - :doc:`SolverSettings <solver_settings>`
     - Frozen records of user-given and resolved solver settings.
   * - :doc:`BatchSolverConfig <batch_solver_config>`
     - Compile-critical settings and disk-cache configuration for the
       batch kernel.
   * - :doc:`BatchSolverKernel <batch_solver_kernel>`
     - Compiles and launches the CUDA batch integration kernel.
   * - :doc:`SystemInterface <system_interface>`
     - Resolves state, observable and parameter labels to indices for a
       bound ODE system.

Dependencies
------------

- Cubie builds the batch kernel on :class:`cubie.CUDAFactory`, using
  :mod:`cubie.integrators.algorithms` and
  :mod:`cubie.integrators.step_control` for loop callables and
  :mod:`cubie.array_interpolator` for driver interpolation.
- Cubie sizes output buffers with
  :mod:`cubie.outputhandling.output_sizes` and allocates memory through
  :mod:`cubie.memory` managers.
- Cubie exposes summary metrics registered in
  :mod:`cubie.outputhandling.summarymetrics` on solver results.
