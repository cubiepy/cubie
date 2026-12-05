Solver helpers
==============

.. currentmodule:: cubie.odesystems.solver_helpers

For implicit and Rosenbrock-W methods, cubie requests compiled
Jacobian--vector products, residuals, preconditioners, sparse LU
solvers, mass-matrix operators and time derivatives from an ODE system
through :meth:`~cubie.odesystems.BaseODE.get_solver_helper`. In
:mod:`cubie.odesystems.solver_helpers`, cubie defines the request, role,
variant, result and cache containers shared between integrators and code
generation.

Registries and binding constants
--------------------------------

.. py:data:: ROLE_REGISTRY
   :type: dict[str, type[SolverHelperRole]]

   Registered :class:`SolverHelperRole` subclasses keyed by
   :attr:`SolverHelperRole.name`.

.. py:data:: PRECONDITIONER_ROLES
   :type: dict[str, type[SolverHelperRole]]

   Preconditioner :class:`SolverHelperRole` subclasses keyed by their
   ``preconditioner_type`` name.

.. py:data:: SCALAR_FACTORY_ARGS
   :type: tuple[str, ...]

   Factory-binding argument names for helpers that take no extra
   arguments beyond ``precision`` and ``lineinfo``.

.. py:data:: ORDERED_FACTORY_ARGS
   :type: tuple[str, ...]

   Factory-binding argument names for polynomial preconditioners that
   take a series order and loop-unroll flags.

Requests, roles and variants
----------------------------

.. autoclass:: HelperVariant
    :members:
    :show-inheritance:

.. autoclass:: SolverHelperRole
    :members:
    :show-inheritance:

.. autoclass:: SolverHelperRequest
    :members:
    :show-inheritance:

Results, counts and cache
-------------------------

.. autoclass:: HelperResult
    :members:
    :show-inheritance:

.. autoclass:: OperationCounts
    :members:
    :show-inheritance:

.. autofunction:: device_function_operation_count

.. autoclass:: SolverHelperCache
    :members:
    :show-inheritance:
