BackwardsEulerStep
==================

.. currentmodule:: cubie.integrators

Defaults
--------

When you select ``algorithm="backwards_euler"``, cubie performs a
single-stage, order-1 backward-Euler update under fixed-step control.
Because this method has no embedded error estimate, adaptive control is
unavailable. Cubie solves each implicit stage equation with the shared
Newton–Krylov defaults listed in :ref:`algorithm-defaults`.

.. autoclass:: BackwardsEulerStep
    :members:
    :show-inheritance:
