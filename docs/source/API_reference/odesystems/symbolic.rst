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
   symbolic/odefile
   symbolic/helper_registry
   symbolic/sym_utils

In :mod:`cubie.odesystems.symbolic`, cubie parses symbolic ODE and DAE
definitions, specialises swept and fixed parameters, caches generated
CUDA factory source on disk, and builds compiled device functions. You
normally construct a system through
:func:`~cubie.odesystems.create_ODE_system` or ``load_cellml_model``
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
   * - :doc:`SymbolicODE <symbolic_ode>`
     - Concrete :class:`~cubie.odesystems.BaseODE` subclass for symbolic
       ODE and DAE systems.
   * - :doc:`SystemSpecialiser <symbolic/specialiser>`
     - Child factory and configuration container cubie uses to fold
       fixed parameter values and simplify a parsed system.

Source caching and utilities
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`ODEFile <symbolic/odefile>`
     - Disk-backed cache for generated CUDA factory source modules and
       their standard import header.
   * - :doc:`Symbolic utilities <symbolic/sym_utils>`
     - Deterministic system hashing, reserved codegen prefix and SymPy
       dependency-ordering helpers.

Solver-helper registry
----------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`Solver-helper roles <symbolic/helper_registry>`
     - Concrete solver-helper roles for implicit, Rosenbrock-W and DAE
       methods, plus Jacobian, JVP and helper-digest functions.

Subpackages
-----------

Cubie splits the lower-level pipeline stages across four internal
subpackages (see :doc:`/developer_guide/codegen`):

- ``parsing``: where cubie parses equation strings, Python functions,
  SymPy expressions and CellML models into a ``ParsedSystem``.
- ``structural``: where cubie runs structural simplification, index
  reduction and tearing for DAE systems.
- ``engine``: where cubie stores expressions as an interned DAG IR and
  runs differentiation, substitution, CSE and CUDA printing.
- ``codegen``: where cubie emits CUDA factory source for ``dxdt``,
  ``observables`` and implicit solver helpers.
