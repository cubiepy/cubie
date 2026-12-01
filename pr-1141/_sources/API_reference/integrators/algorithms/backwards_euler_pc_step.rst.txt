BackwardsEulerPCStep
====================

.. currentmodule:: cubie.integrators.algorithms

Defaults
--------

When you pass ``algorithm="backwards_euler_pc"``, cubie uses the same
defaults as :doc:`BackwardsEulerStep <backwards_euler_step>` — order 1,
fixed-step control and the solver defaults in
:ref:`algorithm-defaults` — and computes an explicit forward-Euler
prediction before solving the implicit backward-Euler corrector.

.. autoclass:: BackwardsEulerPCStep
    :members:
    :show-inheritance:
