GenericRosenbrockWStep
======================

.. currentmodule:: cubie.integrators.algorithms

With :class:`GenericRosenbrockWStep`, cubie builds a linearly implicit
Rosenbrock-W step function for any
:class:`~cubie.integrators.algorithms.generic_rosenbrockw_tableaus.RosenbrockTableau`,
solving one linear system per stage with the linear solvers in
:mod:`cubie.integrators.matrix_free_solvers`.

Defaults
--------

When you pass ``algorithm="rosenbrock"``, cubie uses the ``ros3p``
tableau (three stages, order 3(2)) under Gustafsson predictive control
(step-size ratio clamped to 0.2--8.0). With a Rosenbrock-W method,
cubie solves one linear system per stage instead of running Newton
iterations. Only the linear-solver and preconditioner defaults in
:ref:`algorithm-defaults` apply, and cubie ignores ``newton_*``
options. Cubie uses this step class for every method on the
:doc:`Rosenbrock tableau registry <generic_rosenbrock_tableaus>` page.

.. autoclass:: GenericRosenbrockWStep
    :members:
    :show-inheritance:

.. autoclass:: cubie.integrators.algorithms.generic_rosenbrock_w.RosenbrockWStepConfig
    :members:
