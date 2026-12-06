"""CUDA-ready ODE and DAE system factories.

Call :func:`create_ODE_system` to build a :class:`SymbolicODE` from a
Python function, equation strings or SymPy expressions, or call
:func:`load_cellml_model` to import a CellML file. Cubie builds
:class:`SymbolicODE` on top of :class:`BaseODE` and compiles its CUDA
device functions through :class:`cubie.CUDAFactory`. See
:mod:`cubie.odesystems.variables` for the states, parameters,
observables and drivers you declare, :class:`SystemLayout` for the
variable order in each solver buffer, :class:`ODEData` for compile-time
system settings, and :mod:`cubie.odesystems.solver_helpers` for the
solver-helper request and cache types.

Subpackages
-----------
``cubie.odesystems.symbolic``
    Symbolic frontend in which cubie parses Python functions, equation
    strings, SymPy expressions and CellML models into its expression IR
    and generates CUDA device functions and solver helpers for
    :mod:`cubie.integrators`.
"""

from cubie.odesystems.layout import SystemLayout
from cubie.odesystems.ODEData import ODEData, SystemSizes
from cubie.odesystems.variables import (
    CompiledParameter,
    Parameter,
    ParameterSet,
    State,
    Variable,
    ValuedSet,
    VariableSet,
)
from cubie.odesystems.baseODE import BaseODE, ODECache
from cubie.odesystems.symbolic import (SymbolicODE, create_ODE_system,
                                       load_cellml_model)

__all__ = [
    "BaseODE",
    "CompiledParameter",
    "ODECache",
    "ODEData",
    "Parameter",
    "ParameterSet",
    "State",
    "SystemLayout",
    "SystemSizes",
    "Variable",
    "ValuedSet",
    "VariableSet",
    "SymbolicODE",
    "create_ODE_system",
    "load_cellml_model",
]
