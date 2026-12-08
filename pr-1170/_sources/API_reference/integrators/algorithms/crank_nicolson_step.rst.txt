CrankNicolsonStep
=================

.. currentmodule:: cubie.integrators.algorithms

Defaults
--------

When you pass ``algorithm="crank_nicolson"``, cubie runs a
single-stage, second-order Crank--Nicolson update together with a
backward-Euler solve on each step, and uses their difference as an
embedded error estimate. Cubie defaults to the Gustafsson predictive
controller (step-size ratio clamped to 0.2--8.0) and uses the solver
defaults in :ref:`algorithm-defaults` for both implicit solves.

.. autoclass:: CrankNicolsonStep
    :members:
    :show-inheritance:

.. autoclass:: cubie.integrators.algorithms.crank_nicolson.CrankNicolsonStepConfig
    :members:
