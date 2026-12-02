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

:class:`Solver` is the main entry point for running batches of ODE and
DAE solves on the GPU, while :func:`solve_ivp` runs a single batch solve
in one call without keeping a solver around. The supporting modules
build input grids, compile and launch the GPU kernel, race solver
configurations, and hold host or device results.

.. toctree::
   :maxdepth: 2
   :caption: Subpackages
   :titlesonly:

   arrays

Core API
--------

* :doc:`Solver <solver>` – reusable solver for configuring, compiling
  and launching batch integrations.
* :doc:`solve_ivp <solve_ivp>` – one-shot convenience function that
  builds a solver, runs a batch, and closes the solver before returning.
* :doc:`SolveResult <solve_result>` – host and device result containers
  for trajectories, summaries, status codes and metadata.
* :doc:`SolveSpec <solve_spec>` – snapshot of the settings used for a
  solve.
* :doc:`Calibration <calibration>` – races algorithm and solver settings
  on a representative batch and picks the fastest (:meth:`Solver.calibrate`).
* :doc:`Optimisation <optimize>` – times buffer placement, loop
  unrolling and launch size for one algorithm and keeps the fastest
  (:meth:`Solver.optimize`).
* :doc:`Candidate comparison <comparison>` – shared timing runner used
  by calibration and optimisation.

Supporting infrastructure
-------------------------

* :doc:`BatchInputHandler <batch_input_handler>` – builds aligned input
  grids from dicts or arrays and updates swept parameters.
* :doc:`SolverSettings <solver_settings>` – frozen records of user-given
  and resolved solver settings.
* :doc:`BatchSolverConfig <batch_solver_config>` – compile-critical
  settings and disk-cache configuration for the batch kernel.
* :doc:`BatchSolverKernel <batch_solver_kernel>` – compiles and launches
  the CUDA batch integration kernel.
* :doc:`SystemInterface <system_interface>` – resolves state, observable
  and parameter labels to indices for a bound ODE system.

Dependencies
------------

- Batch kernel compilation extends :class:`cubie.CUDAFactory` and relies on
  :mod:`cubie.integrators.algorithms` and
  :mod:`cubie.integrators.step_control` for loop callables, and
  :mod:`cubie.array_interpolator` for driver interpolation.
- Array managers size buffers with
  :mod:`cubie.outputhandling.output_sizes` and allocate memory through
  :mod:`cubie.memory` managers.
- Solver results surface summary metrics registered via
  :mod:`cubie.outputhandling.summarymetrics`.
