Symbolic systems
================

``cubie.odesystems.symbolic``
-----------------------------

.. module:: cubie.odesystems.symbolic

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   symbolic/specialiser
   symbolic/structural
   symbolic/engine
   symbolic/odefile
   symbolic/helper_registry
   symbolic/codegen
   symbolic/sym_utils

In :mod:`cubie.odesystems.symbolic`, cubie parses symbolic ODE and DAE
definitions, specialises swept and fixed parameters, caches generated
CUDA factory source on disk, and builds compiled device functions. You
normally construct a system through
:func:`~cubie.odesystems.create_ODE_system` or
:func:`~cubie.odesystems.load_cellml_model`
(see :doc:`/user_guide/defining_systems/index`), and cubie returns a
:class:`~cubie.odesystems.SymbolicODE`.

System construction and specialisation
--------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`create_ODE_system <create_ode_system>`
     - Build a :class:`~cubie.odesystems.SymbolicODE` from a Python
       function, equation strings or SymPy expressions.
   * - :doc:`load_cellml_model <load_cellml_model>`
     - Load a CellML 1.0 or 1.1 model into a
       :class:`~cubie.odesystems.SymbolicODE`.
   * - :doc:`SymbolicODE <symbolic_ode>`
     - Cubie's symbolic ODE and DAE system class (built on
       :class:`~cubie.odesystems.BaseODE`).
   * - :doc:`SystemSpecialiser <symbolic/specialiser>`
     - Child factory and configuration container cubie uses to fold
       fixed parameter values and simplify a parsed system.
   * - :doc:`Structural simplification <symbolic/structural>`
     - DAE simplification pipeline (:func:`~cubie.odesystems.symbolic.structural.structural_simplify`),
       its state and result containers, and structural consistency
       exceptions.

Expression engine, caching and utilities
----------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`Expression engine <symbolic/engine>`
     - Interned expression IR, SymPy conversion, assignment ordering
       and CSE passes, system-IR adapters and the CUDA printer.
   * - :doc:`ODEFile <symbolic/odefile>`
     - Disk-backed cache for generated CUDA factory source modules and
       their standard import header.
   * - :doc:`Symbolic utilities <symbolic/sym_utils>`
     - Deterministic system hashing, reserved codegen prefix and SymPy
       dependency-ordering helpers.

Solver-helper registry and code generation
------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`Solver-helper roles <symbolic/helper_registry>`
     - Concrete solver-helper roles for implicit methods, plus
       Jacobian, JVP and helper-digest functions.
   * - :doc:`Code generation <symbolic/codegen>`
     - CUDA factory source generators for right-hand sides, Jacobians,
       linear operators, residuals, preconditioners and direct sparse
       LU solvers.

Subpackages
-----------

Cubie splits the lower-level pipeline stages across four internal
subpackages (see :doc:`/developer_guide/codegen`):

- ``parsing``: where cubie parses equation strings, Python functions,
  SymPy expressions and CellML models into a ``ParsedSystem``.
- :doc:`structural <symbolic/structural>`: where cubie runs structural
  simplification, index reduction and tearing for DAE systems.
- :doc:`engine <symbolic/engine>`: where cubie stores expressions as an
  interned DAG IR and runs differentiation, substitution, CSE and CUDA
  printing.
- :doc:`codegen <symbolic/codegen>`: where cubie emits CUDA factory source
  for ``dxdt``, ``observables`` and implicit solver helpers.
