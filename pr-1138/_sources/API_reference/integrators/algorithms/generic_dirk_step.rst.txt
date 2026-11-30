DIRKStep
========

.. currentmodule:: cubie.integrators.algorithms

:class:`DIRKStep` provides a diagonally implicit Runge--Kutta integrator that
solves stage systems with the cached Newton--Krylov helpers supplied by
:mod:`cubie.integrators.matrix_free_solvers`. The factory consumes
:class:`~cubie.integrators.algorithms.generic_dirk.DIRKTableau` instances,
supporting L-stable SDIRK and ESDIRK methods for stiff problems while
preserving adaptive error control through embedded weights.

Defaults
--------

When you select ``algorithm="dirk"``, cubie integrates with the
``l_stable_dirk_3`` tableau (L-stable, stiffly accurate, three stages,
order 3). That tableau has no embedded error estimate, so cubie runs it
with fixed-step control by default; when you choose a DIRK tableau that
provides an error estimate, cubie uses adaptive PI control (step-size
growth clamped to 0.2–10.0×). Cubie runs one Newton–Krylov solve per
stage using the shared defaults listed in :ref:`algorithm-defaults`.
Cubie also runs the implicit-midpoint, SDIRK, ESDIRK, and ELDIRK methods
on the :doc:`DIRK tableau registry <generic_dirk_tableaus>` page through
this class.

.. autoclass:: DIRKStep
    :members:
    :show-inheritance:

.. autoclass:: cubie.integrators.algorithms.generic_dirk.DIRKStepConfig
    :members:
