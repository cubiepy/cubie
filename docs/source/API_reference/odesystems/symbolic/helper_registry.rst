Solver-helper roles
===================

.. currentmodule:: cubie.odesystems.symbolic.helper_registry

In :mod:`cubie.odesystems.symbolic.helper_registry`, cubie registers the
concrete solver-helper roles that
:meth:`~cubie.odesystems.SymbolicODE.get_solver_helper` dispatches to
when compiling implicit, Rosenbrock-W and DAE integrators.

Linear operators and preconditioners
------------------------------------

.. autoclass:: LinearOperator
    :members:
    :show-inheritance:

.. autoclass:: NeumannPreconditioner
    :members:
    :show-inheritance:

.. autoclass:: JacobiPreconditioner
    :members:
    :show-inheritance:

.. autoclass:: NoPreconditioner
    :members:
    :show-inheritance:

Direct sparse LU helpers
------------------------

.. autoclass:: LuSolve
    :members:
    :show-inheritance:

.. autoclass:: LuPrepareBlocks
    :members:
    :show-inheritance:

.. autoclass:: LuSmoothingSolve
    :members:
    :show-inheritance:

Residuals and DAE initialisation
--------------------------------

.. autoclass:: Residual
    :members:
    :show-inheritance:

.. autoclass:: InitResidual
    :members:
    :show-inheritance:

.. autoclass:: InitLuSolve
    :members:
    :show-inheritance:

Mass-matrix, time-derivative and cache-preparation helpers
----------------------------------------------------------

.. autoclass:: ApplyMass
    :members:
    :show-inheritance:

.. autoclass:: EvaluateInvMassF
    :members:
    :show-inheritance:

.. autoclass:: TimeDerivativeRHS
    :members:
    :show-inheritance:

.. autoclass:: PrepareJac
    :members:
    :show-inheritance:

Digest and symbolic-differentiation helpers
-------------------------------------------

.. autofunction:: helper_source_hash

.. autofunction:: helper_member_hash

.. autofunction:: system_jacobian

.. autofunction:: system_jvp_equations
