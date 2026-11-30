ERKStep
=======

.. currentmodule:: cubie.integrators.algorithms

The :class:`ERKStep` factory wraps a configurable explicit Runge--Kutta
integrator. It accepts any :class:`~cubie.integrators.algorithms.generic_erk.ERKTableau`
and ships with adaptive integral step-control defaults. The factory performs
staged right-hand-side evaluations on the GPU and supports optional driver
and observable callbacks.

Defaults
--------

When you select ``algorithm="erk"``, cubie integrates with the
``tsit5`` tableau — explicit Tsitouras 5(4), seven stages, with an
embedded fourth-order error estimate — under adaptive integral control
(``integral_gain=1.2``, ``safety=0.9``, step-size growth clamped to
0.2–10.0×). Cubie also runs every other named method in the
:doc:`ERK tableau registry <generic_erk_tableaus>` through this class,
and uses fixed-step control when a tableau has no error estimate
(:ref:`algorithm-defaults`). Explicit methods need no nonlinear or
linear solver.

.. autoclass:: ERKStep
    :members:
    :show-inheritance:

.. autoclass:: cubie.integrators.algorithms.generic_erk.ERKStepConfig
    :members:
