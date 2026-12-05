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

In :mod:`cubie.odesystems`, cubie defines the ODE and DAE system classes
and the metadata containers that describe a system's variables, array
layout, compile settings and solver helpers. You normally create a
system by passing a Python function, equation strings or SymPy
expressions to :func:`create_ODE_system`—or a CellML file to
:func:`load_cellml_model` (see
:doc:`/user_guide/defining_systems/index`)—which returns a
:class:`SymbolicODE` built on the :class:`BaseODE` base class.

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
     - Concrete :class:`BaseODE` subclass that generates and compiles
       CUDA device functions for a symbolic system.
   * - :doc:`BaseODE <base_ode>`
     - Abstract base class shared by ODE systems, managing compile
       settings, defaults, swept parameters and compiled device caches.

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
