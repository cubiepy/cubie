Code Generation Pipeline
========================

CuBIE transforms symbolic ODE definitions into compiled CUDA device
functions.  SymPy is the parse layer for string and SymPy input; every
expression converts to a lightweight interned expression IR (the
``engine`` package) at the parse boundary, and every later stage —
classification, structural simplification, differentiation, CSE,
hashing, and printing — runs on the IR.  This page describes the
pipeline.

Pipeline Overview
-----------------

::

   String / SymPy / CellML equations
       → SymPy parse layer and CellML substitutions
       → engine IR (hash-consed expression nodes)
       → normalise/classify → structural simplification for DAEs
       → SystemLayout (variables in each device buffer)
       → JVPEquations (Jacobian-vector product expressions)
       → IR printer → code strings
       → ODEFile (written to generated/ directory)
       → Numba JIT → CUDA device functions

Parser
------

The parser in ``src/cubie/odesystems/symbolic/parsing/`` tokenises the
equation strings, identifies states (variables with ``d<name>`` on the
left-hand side), parameters, and observables, and converts
every expression to engine IR before returning.

Array references
----------------

The IR represents array values as ``Arr(name, index)`` nodes. The
printer maps scalar names to fixed state, parameter, driver, and output
indices.

JVPEquations
------------

For implicit algorithms, the pipeline differentiates each RHS expression
with respect to every state variable, applies chain-rule grouping to
share subexpressions, and produces a function
:math:`(x, v) \mapsto J\,v`.

Expression engine and printer
-----------------------------

``src/cubie/odesystems/symbolic/engine/`` holds the expression IR the
compute phase runs on: nodes are interned (structurally
identical expressions are the same object), so substitution,
differentiation, and common-subexpression elimination are single passes
over a DAG.  The engine's printer renders IR as Numba-CUDA source:

- Mapping function calls to their ``math.*``/builtin equivalents.
- Wrapping numeric literals in ``precision(...)`` casts.
- Rewriting small integer powers to multiplication chains and half
  powers to ``math.sqrt``.
- Emitting ``Piecewise`` selections as nested ternaries.

``print_cuda_multiple`` renders a list of assignments as source lines;
shared-subexpression extraction happens beforehand on the IR.

Solver Helpers
--------------

When you implement an implicit or Rosenbrock-W integrator, you request
compiled helpers through
:meth:`~cubie.odesystems.BaseODE.get_solver_helper` by passing a
registered role name (or a ``preconditioner_type`` name such as
``"jacobi"``, ``"neumann"`` or ``"none"``) and variant axes
(``jacobian_at`` in ``{"stage", "state", "step"}``, ``prefactored`` and
``stacked``). Cubie validates each lookup through
:class:`~cubie.odesystems.solver_helpers.SolverHelperRequest` and
returns a :class:`~cubie.odesystems.solver_helpers.HelperResult`
holding the compiled device callable, any companion ``prepare_jac``
callable, buffer sizes and operation counts (see
:doc:`/API_reference/odesystems/solver_helpers`). Concrete roles such as
``"linear_operator"``, ``"residual"``, ``"lu_solve"``,
``"time_derivative_rhs"``, ``"prepare_jac"``, ``"apply_mass"`` and
``"evaluate_inv_mass_f"`` are registered in
``src/cubie/odesystems/symbolic/helper_registry.py``.

Stage Utilities
---------------

``_stage_utils`` provides helpers for FIRK methods that need to generate
code for multiple coupled stages simultaneously, including
block-structured linear algebra and transformation matrices.

Generated File Structure
------------------------

Each system uses one generated Python module at
``generated/<system_name>/<system_name>.py``. Solver helpers are added
to that module as they are requested. Numba compiles the factories on
import.
