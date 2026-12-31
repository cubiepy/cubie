ERKStep
=======

.. currentmodule:: cubie.integrators.algorithms

With :class:`ERKStep`, cubie builds an explicit Runge--Kutta step
function for any
:class:`~cubie.integrators.algorithms.generic_erk_tableaus.ERKTableau`.

Defaults
--------

When you pass ``algorithm="erk"``, cubie uses the ``tsit5`` tableau —
Tsitouras 5(4), with an embedded fourth-order error estimate — under
adaptive proportional--integral control (``integral_gain=0.3``,
``proportional_gain=0.4``, ``safety=0.9``, step-size ratio clamped to
0.2--10.0). Cubie uses this step class for every method on the
:doc:`ERK tableau registry <generic_erk_tableaus>` page, applying the
same proportional--integral defaults to most adaptive tableaus and
Gustafsson control to ``cash-karp-54``, ``vern7`` and
``dormand-prince-853``. If you select a tableau without an error
estimate, cubie runs it with fixed steps (:ref:`algorithm-defaults`).
Because explicit methods require no nonlinear or linear solve, cubie
ignores implicit solver options.

.. autoclass:: ERKStep
    :members:
    :show-inheritance:

.. autoclass:: cubie.integrators.algorithms.generic_erk.ERKStepConfig
    :members:
