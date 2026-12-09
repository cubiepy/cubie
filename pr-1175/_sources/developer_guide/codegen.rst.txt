Code Generation Pipeline
========================

Cubie turns symbolic ODE and DAE definitions into compiled CUDA device
functions. When you pass equation strings or SymPy expressions, cubie
uses SymPy only at the parse boundary and converts every expression into
its own interned expression IR (in :mod:`cubie.odesystems.symbolic.engine`).
From there, cubie runs classification, structural simplification,
differentiation, common-subexpression elimination, hashing and CUDA
printing on the IR.

Pipeline Overview
-----------------

::

   String / SymPy / Python function / CellML input
       → SymPy parse layer and CellML substitutions
       → engine IR (hash-consed expression nodes)
       → normalise and classify → ParsedSystem
       → SystemSpecialiser (fold fixed parameters, structural simplification)
       → SpecialisedSystem (SystemLayout, equations, callables, hash, mass)
       → JVPEquations (Jacobian-vector product expressions, on demand)
       → IR printer → CUDA factory source strings
       → ODEFile (cached under <cache_root>/<name>/<name>_<hash10>.py)
       → Numba JIT → CUDA device functions

Parser
------

In ``src/cubie/odesystems/symbolic/parsing/``, cubie parses equation
strings, Python functions, SymPy expressions and CellML files, classifies
states, parameters, drivers and observables, and converts every
expression to engine IR before returning a ``ParsedSystem``.

Specialisation
--------------

Cubie attaches a ``SystemSpecialiser`` child factory to each
:class:`~cubie.odesystems.SymbolicODE` to handle parameter
specialisation. When you choose which parameters to sweep and which to
keep fixed, cubie folds fixed parameter values into the IR as literals,
runs structural simplification and tearing for DAEs, and produces a
``SpecialisedSystem`` with the final ``SystemLayout``, equations, user
callables, source hash and mass matrix.

Structural simplification
-------------------------

In ``src/cubie/odesystems/symbolic/structural/``, cubie runs structural
simplification, index reduction, dummy-derivative state selection and
tearing on the engine IR. When cubie can tear all algebraic equations
symbolically, it reassembles an explicit ODE with topologically sorted
observed equations. When algebraic loops remain, cubie reassembles a
semi-explicit index-1 DAE whose residual equations are paired with the
remaining algebraic states so cubie can build the mass matrix in
``parsing/assemble.py``.

Array references
----------------

In the engine IR, cubie represents device-buffer entries as
``Arr(name, index)`` nodes. During CUDA printing, cubie maps each scalar
variable name to its fixed index in the state, parameter, driver or
output array.

JVPEquations
------------

For implicit methods, cubie differentiates each right-hand-side
expression with respect to every state variable, groups shared
chain-rule subexpressions, and generates device helpers for
:math:`(x, v) \mapsto J\,v` and related matrix-free or direct linear
operators.

Expression engine and printer
-----------------------------

In ``src/cubie/odesystems/symbolic/engine/`` (see
:doc:`/API_reference/odesystems/symbolic/engine`), cubie represents
every symbolic expression as an interned DAG node so that identical
subexpressions resolve to one object. That lets cubie run substitution,
differentiation, common-subexpression elimination, dependency ordering
and dead-assignment pruning in single passes over the graph.

When cubie renders IR assignments as Numba-CUDA source with
:func:`~cubie.odesystems.symbolic.engine.print_cuda_multiple`, cubie:

- Maps function calls to their ``math.*`` or builtin equivalents (with
  ``sign`` lowered to ``cuda.selp`` and ``math.copysign``, and ``Mod``
  to ``%``).
- Wraps numeric literals—and user-function calls unless listed in
  ``nonfloat_functions``—in ``precision(...)`` casts.
- Rewrites small integer powers to multiplication chains, negative
  integer powers to parenthesised reciprocals, and half powers to
  ``math.sqrt``.
- Emits ``Piecewise`` selections as branchless ``cuda.selp`` calls with
  bitwise ``&`` and ``|`` predicates.

Before printing, cubie extracts shared subexpressions and orders the
assignments with
:func:`~cubie.odesystems.symbolic.engine.cse_and_stack`, then prunes
assignments that do not feed requested outputs with
:func:`~cubie.odesystems.symbolic.engine.prune_unused`.

Solver Helpers
--------------

When you implement an implicit integrator, you request compiled helpers
through :meth:`~cubie.odesystems.BaseODE.get_solver_helper` by passing a
registered role name (or a ``preconditioner_type`` name such as
``"jacobi"``, ``"neumann"`` or ``"none"``) and variant axes
(``jacobian_at`` in ``{"stage", "state", "step"}``, ``prefactored`` and
``stacked``). Cubie validates each request through
:class:`~cubie.odesystems.solver_helpers.SolverHelperRequest`, resolves
the concrete ``SolverHelperRole`` subclass registered in
``src/cubie/odesystems/symbolic/helper_registry.py``, generates the
corresponding factory into the system's ``ODEFile``, and returns a
:class:`~cubie.odesystems.solver_helpers.HelperResult` holding the
compiled device function, any companion ``prepare_jac`` function, buffer
sizes and operation counts.

Stage Utilities
---------------

In ``_stage_utils``, cubie provides codegen helpers for multi-stage
coupled methods (such as FIRK), where cubie generates block-structured
linear algebra and stage-transformation code across all stages together.

Generated File Structure
------------------------

Cubie writes each specialised system to a cached Python module at
``<cache_root>/<name>/<name>_<hash10>.py`` through ``ODEFile``, where
cubie derives ``<hash10>`` from the specialised equations, parameter
layout and ``operation_ordering`` policy. Cubie writes a package-source
salt on line 1 of the module so cubie regenerates stale files
automatically when the codegen source changes. Because cubie gives each
specialised identity its own file, cubie keeps every cached module on
disk when you switch between different sets of swept parameters. Cubie
appends solver-helper factories to that file as integrators request them
and imports the factories through ``importlib`` so Numba compiles the
device functions on demand.
