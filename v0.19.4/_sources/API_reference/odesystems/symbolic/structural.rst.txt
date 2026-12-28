Structural simplification
=========================

.. module:: cubie.odesystems.symbolic.structural

In :mod:`cubie.odesystems.symbolic.structural`, cubie simplifies and
tears DAE systems before generating solver code. You can pass keyword
arguments for :func:`structural_simplify` through the
``simplify_options`` parameter of
:func:`~cubie.odesystems.create_ODE_system` and
:meth:`~cubie.odesystems.SymbolicODE.create`.

Pipeline and containers
-----------------------

.. autofunction:: structural_simplify

.. autoclass:: StructuralState
    :members:
    :show-inheritance:

.. autoclass:: SimplifiedSystem
    :members:
    :show-inheritance:

Exceptions
----------

.. autoexception:: InvalidSystemError
    :show-inheritance:

.. autoexception:: ExtraVariablesSystemError
    :show-inheritance:

.. autoexception:: ExtraEquationsSystemError
    :show-inheritance:
