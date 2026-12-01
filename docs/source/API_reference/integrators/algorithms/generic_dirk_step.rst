DIRKStep
========

.. currentmodule:: cubie.integrators.algorithms

With :class:`DIRKStep`, cubie builds a diagonally implicit
Runge--Kutta step function for any
:class:`~cubie.integrators.algorithms.generic_dirk_tableaus.DIRKTableau`,
solving each implicit stage with the Newton and linear solvers in
:mod:`cubie.integrators.matrix_free_solvers`.

Defaults
--------

When you pass ``algorithm="dirk"``, cubie uses the ``l_stable_dirk_3``
tableau (L-stable, stiffly accurate, three stages, order 3). Because
that tableau has no embedded error estimate, cubie runs it with fixed
steps by default. When you select a DIRK tableau that has an embedded
error estimate, cubie uses an order-dependent PI controller by default
(``safety=0.9``, step-size ratio clamped to 0.2--10.0) with
``attempt_dense_prediction=False``. Cubie solves each implicit stage with the solver defaults listed in
:ref:`algorithm-defaults`. Cubie uses this step class for every method
on the :doc:`DIRK tableau registry <generic_dirk_tableaus>` page.

.. autoclass:: DIRKStep
    :members:
    :show-inheritance:

.. autoclass:: cubie.integrators.algorithms.generic_dirk.DIRKStepConfig
    :members:
