Defining systems
================

Before you can solve an ODE or DAE system, you define its equations for
cubie. You can call :func:`create_ODE_system <cubie.odesystems.create_ODE_system>`
to build a :class:`SymbolicODE <cubie.odesystems.SymbolicODE>` from a
Python function, equation strings or SymPy expressions, or you can pass
the function or strings straight to ``solve_ivp`` and let cubie build
the system for you. Build the system yourself when you want to set
default values, inspect its variables, or reuse it across solves.

You can also include time-dependent inputs (see :doc:`drivers`), call
your own helper functions inside equations (see :doc:`userfunctions`),
or import a CellML model (see :doc:`cellml`).

Glossary
--------

States
   The variables that cubie solves for. You give each state a derivative
   equation, :math:`\frac{dx}{dt}`, and an initial value at which its run
   starts.

Parameters
   Inputs that cubie does not solve for, which stay constant within each
   run of a batch. You can give them default values, and give several
   values for a parameter when you build a batch, so that cubie integrates
   one run for each parameter set.

Observables
   Values that cubie does not solve for, but works out from the states and
   parameters. You usually compute them on the way to the derivative
   equations, often as physical quantities of interest in the system. List
   a variable as an observable when you want to record it.

Drivers
   Time-dependent inputs to the system, also called forcing terms. Cubie
   gives every run in a batch the same driver samples. To vary a forcing term
   between runs, write it as a function of ``t`` with parameters (see
   :doc:`/user_guide/defining_systems/drivers`).

.. toctree::
   :maxdepth: 1

   systems
   drivers
   userfunctions
   cellml
