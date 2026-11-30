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
integrations directly, use :class:`~cubie.batchsolving.solver.Solver` or
:func:`~cubie.batchsolving.solve_ivp.solve_ivp`; those interfaces build
and manage a :doc:`SingleIntegratorRun <single_integrator_run>` for you.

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

* :doc:`DAEInitialiser <dae_initialiser>` – compiles consistent-initialisation solves for DAE systems at ``t0``.
* :doc:`StartingStepEstimator <starting_step>` – compiles Hairer's starting-step estimate for adaptive runs without an explicit ``dt``.
* :doc:`Scaled norms <norms>` – compiles scaled vector, stage-tiled, correction, and masked norms for error and Newton checks.
* :doc:`Dense stage prediction <stage_predictors>` – compiles in-place stage extrapolation to warm-start implicit Newton solves.
