Integrators
===========

``cubie.integrators``
---------------------

.. currentmodule:: cubie.integrators

.. toctree::
   :hidden:
   :maxdepth: 2
   :titlesonly:

   single_integrator_run
   single_integrator_run_core
   integrator_run_settings
   cubie_result_codes
   dae_initialiser
   starting_step
   norms
   stage_predictors

Cubie uses ``cubie.integrators`` to assemble and compile the CUDA device
functions that integrate a single ODE or DAE trajectory. To run batch
integrations directly, you can call
:class:`~cubie.batchsolving.solver.Solver` or
:func:`~cubie.batchsolving.solver.solve_ivp`, which build and manage a
:doc:`SingleIntegratorRun <single_integrator_run>` for you.

.. toctree::
   :maxdepth: 2
   :caption: Subpackages
   :titlesonly:

   algorithms
   loops
   matrix_free_solvers
   step_control

Core API
--------

* :doc:`SingleIntegratorRun <single_integrator_run>` – read-only interface to a compiled single-trajectory integrator.
* :doc:`SingleIntegratorRunCore <single_integrator_run_core>` – factory that wires algorithm steps, controllers, output handlers, DAE initialisation, starting-step estimation, and the integration loop.
* :doc:`IntegratorRunSettings <integrator_run_settings>` – top-level compile settings for a single integrator run.
* :doc:`CUBIE_RESULT_CODES <cubie_result_codes>` – bit-flag status codes returned for each run and their host-side decoder.

Supporting factories
--------------------

* :doc:`DAEInitialiser <dae_initialiser>` – CUDA factory for consistent DAE initialisation at ``t0``.
* :doc:`StartingStepEstimator <starting_step>` – CUDA factory for Hairer's starting-step estimate when ``dt`` is unset.
* :doc:`Scaled norms <norms>` – CUDA factories for scaled vector, stage-tiled, correction, and masked norms.
* :doc:`Dense stage prediction <stage_predictors>` – CUDA factory for in-place stage extrapolation to warm-start implicit Newton solves.
