BackwardsEulerStep
==================

.. currentmodule:: cubie.integrators.algorithms

Defaults
--------

When you pass ``algorithm="backwards_euler"``, cubie runs a
single-stage, first-order backward Euler method under fixed-step
control. Because backward Euler has no embedded error estimate, cubie
cannot run it with an adaptive controller. On each step, cubie solves
the implicit stage equation with the default Newton and linear-solver
settings listed in :ref:`algorithm-defaults`.

.. autoclass:: BackwardsEulerStep
    :members:
    :show-inheritance:

.. autoclass:: cubie.integrators.algorithms.backwards_euler.BackwardsEulerStepConfig
    :members:
