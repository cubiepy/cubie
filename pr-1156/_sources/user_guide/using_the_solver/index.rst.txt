Using the solver
================

Once you have defined an ODE system (see
:doc:`/user_guide/defining_systems/index`), cubie gives you two ways to
solve it: the convenience function
:func:`~cubie.batchsolving.solver.solve_ivp` and the reusable
:class:`~cubie.batchsolving.solver.Solver` class.

Cubie can build the batches you want to solve over (see :doc:`inputs`),
and returns results in several formats (see :doc:`results`). You'll
usually want to adjust the timing parameters to suit your integration (see
:doc:`timing`), and you can configure every other solver option too (see
:doc:`configuration`).

.. toctree::
   :maxdepth: 1

   solving
   inputs
   results
   timing
   configuration
