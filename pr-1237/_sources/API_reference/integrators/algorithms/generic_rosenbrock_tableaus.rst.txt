Rosenbrock tableau registry
===========================

.. currentmodule:: cubie.integrators.algorithms

Cubie stores its built-in Rosenbrock-W methods in
``ROSENBROCK_TABLEAUS`` as
:class:`~cubie.integrators.algorithms.generic_rosenbrockw_tableaus.RosenbrockTableau`
instances. You can pass any key from this registry to
:func:`~cubie.batchsolving.solver.solve_ivp`,
:class:`~cubie.batchsolving.solver.Solver` or
:func:`get_algorithm_step`.

.. py:data:: ROSENBROCK_TABLEAUS
   :type: dict[str, ~cubie.integrators.algorithms.generic_rosenbrockw_tableaus.RosenbrockTableau]

   Cubie looks up built-in Rosenbrock-W tableaus in this dictionary by
   algorithm name.

When you pass ``algorithm="rosenbrock"`` without specifying a tableau,
cubie uses the three-stage, third-order ROS3P tableau (``"ros3p"``).

Available aliases
-----------------

See :doc:`/user_guide/algorithms_and_tuning/choosing_algorithms` for the
complete list of Rosenbrock-W methods, orders, stage counts and
references. Common choices include ``"ros3p"``, ``"rodas3p"``,
``"rosenbrock23"`` (``"ode23s"``, ``"rosenbrock23_sciml"``),
``"rodas4"``, ``"rodas4p"``, ``"rodas5p"`` and ``"rodas6p"``.

Tableau container
-----------------

.. autoclass:: cubie.integrators.algorithms.generic_rosenbrockw_tableaus.RosenbrockTableau
    :members:
    :show-inheritance:
