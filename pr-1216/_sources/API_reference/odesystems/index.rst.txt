ODE systems
===========

``cubie.odesystems``
--------------------

.. currentmodule:: cubie.odesystems

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   create_ode_system
   load_cellml_model
   symbolic_ode
   base_ode
   ode_data
   variables
   layout
   system_sizes
   ode_cache
   solver_helpers

In :mod:`cubie.odesystems`, cubie defines :class:`SymbolicODE`, its
:class:`BaseODE` base class, and the metadata containers that describe a
system's variables, array layout, compile settings and solver helpers.
You create a system by passing a Python function, equation strings or
SymPy expressions to :func:`create_ODE_system`—or a CellML file to
:func:`load_cellml_model` (see
:doc:`/user_guide/defining_systems/index`)—and cubie returns a
:class:`SymbolicODE`.

.. toctree::
   :maxdepth: 2
   :caption: Subpackages
   :titlesonly:

   symbolic

Core API
--------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`create_ODE_system <create_ode_system>`
     - Build a :class:`SymbolicODE` from a Python function, equation
       strings or SymPy expressions.
   * - :doc:`load_cellml_model <load_cellml_model>`
     - Load a CellML 1.0 or 1.1 model into a :class:`SymbolicODE`.
   * - :doc:`SymbolicODE <symbolic_ode>`
     - Compiled symbolic ODE and DAE system returned by
       :func:`create_ODE_system` and :func:`load_cellml_model`.
   * - :doc:`BaseODE <base_ode>`
     - Base class behind :class:`SymbolicODE`, managing declared
       defaults, swept and fixed parameters, compile settings and the
       :class:`ODECache` build cache.

Data containers and caches
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`ODEData <ode_data>`
     - Compile-time system settings (precision and operation ordering).
   * - :doc:`Variables <variables>`
     - Frozen variable records and sorted containers for states,
       parameters, observables, drivers and swept/fixed parameter sets.
   * - :doc:`SystemLayout <layout>`
     - Variable ordering for each solver buffer (states, swept
       parameters, observables and drivers).
   * - :doc:`SystemSizes <system_sizes>`
     - Counts of states, parameters, observables and drivers passed to
       compiled kernels.
   * - :doc:`ODECache <ode_cache>`
     - Cache container holding compiled ``dxdt``, ``observables`` and
       solver-helper device functions.
   * - :doc:`Solver helpers <solver_helpers>`
     - Role, request, variant, result, operation-count and cache types
       for compiled implicit-solver helpers.
