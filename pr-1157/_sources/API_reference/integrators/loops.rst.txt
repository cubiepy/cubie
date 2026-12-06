Loops
=====

``cubie.integrators.loops``
---------------------------

.. module:: cubie.integrators.loops

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   loops/ivp_loop
   loops/ode_loop_config

In :mod:`cubie.integrators.loops`, cubie builds the CUDA device function
that runs a single trajectory from ``t0`` to the end of the integration.
You normally configure loop behaviour through timing options such as
``save_every``, ``summarise_every`` and ``sample_summaries_every``, and
through ``*_location`` buffer options on
:class:`~cubie.batchsolving.solver.Solver` or
:func:`~cubie.batchsolving.solver.solve_ivp` (see
:doc:`/user_guide/using_the_solver/timing` and
:doc:`/user_guide/using_the_solver/configuration`).

Loop factory and configuration
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`IVPLoop <loops/ivp_loop>`
     - Factory that compiles the per-thread CUDA integration loop, its
       cache container, and accepted setting names.
   * - :doc:`ODELoopConfig <loops/ode_loop_config>`
     - Compile-time configuration for loop dimensions, timing, buffer
       locations, and device callbacks.
