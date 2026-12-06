ExplicitEulerStep
=================

.. currentmodule:: cubie.integrators.algorithms

Defaults
--------

When you pass ``algorithm="euler"``, cubie runs a single-stage,
first-order forward Euler method under fixed-step control. Because
forward Euler has no embedded error estimate, cubie cannot run it with
an adaptive controller, and because it is explicit, cubie needs no
nonlinear or linear solver. See :ref:`algorithm-defaults` for the
defaults shared across algorithms.

.. autoclass:: ExplicitEulerStep
    :members:
    :show-inheritance:
