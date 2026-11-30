ExplicitEulerStep
=================

.. currentmodule:: cubie.integrators

Defaults
--------

When you select ``algorithm="euler"``, cubie performs a single-stage,
order-1 forward-Euler update under fixed-step control. Because forward
Euler has no embedded error estimate, adaptive control is unavailable,
and as an explicit method it needs no nonlinear or linear solver. See
:ref:`algorithm-defaults` for the defaults shared across algorithms.

.. autoclass:: ExplicitEulerStep
    :members:
    :show-inheritance:
