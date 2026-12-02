FIRKStep
========

.. currentmodule:: cubie.integrators.algorithms

With :class:`FIRKStep`, cubie builds a fully implicit Runge--Kutta step
function for any
:class:`~cubie.integrators.algorithms.generic_firk_tableaus.FIRKTableau`,
solving all stages together as one coupled system with the solvers in
:mod:`cubie.integrators.matrix_free_solvers`.

Defaults
--------

When you pass ``algorithm="firk"``, cubie uses the
``firk_gauss_legendre_2`` tableau (two-stage Gauss--Legendre, order 4)
with the solver defaults listed in :ref:`algorithm-defaults`. Because
that tableau has no embedded error estimate, cubie runs it with fixed
steps by default. When you select a FIRK tableau with an embedded error estimate — such
as ``radau`` (Radau IIA-5) — cubie enables Gustafsson predictive
control (step-size ratio clamped to 0.2--8.0). Cubie uses this step
class for every method on the
:doc:`FIRK tableau registry <generic_firk_tableaus>` page.

.. autoclass:: FIRKStep
    :members:
    :show-inheritance:

.. autoclass:: cubie.integrators.algorithms.generic_firk.FIRKStepConfig
    :members:
