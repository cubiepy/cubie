Code generation
===============

.. module:: cubie.odesystems.symbolic.codegen

In :mod:`cubie.odesystems.symbolic.codegen`, cubie generates Python
source strings defining Numba-CUDA device factories from parsed symbolic
equations. When you compile a system or request a solver helper through
:meth:`~cubie.odesystems.SymbolicODE.get_solver_helper`, cubie calls
these generators, writes the returned factory source to the system's
:class:`~cubie.odesystems.symbolic.odefile.ODEFile`, imports the module,
and compiles the device function on demand.

Right-hand side and observables
-------------------------------

.. module:: cubie.odesystems.symbolic.codegen.dxdt

.. autofunction:: generate_dxdt_fac_code

.. autofunction:: generate_observables_fac_code

.. autofunction:: generate_evaluate_inv_mass_f_code

.. autofunction:: generate_dxdt_lines

.. autofunction:: generate_observables_lines

Explicit time derivative
------------------------

.. module:: cubie.odesystems.symbolic.codegen.time_derivative

.. autofunction:: generate_time_derivative_fac_code

.. autofunction:: generate_time_derivative_lines

Analytic Jacobian and Jacobian-vector products
----------------------------------------------

.. module:: cubie.odesystems.symbolic.codegen.jacobian

.. autofunction:: generate_jacobian

.. autofunction:: generate_analytical_jvp

Linear operators and Jacobian caching
-------------------------------------

.. module:: cubie.odesystems.symbolic.codegen.linear_operators

.. autofunction:: generate_linear_operator_code

.. autofunction:: generate_prepare_jac_code

.. autofunction:: generate_apply_mass_code

.. autofunction:: build_stage_jvp_assignments

.. autofunction:: build_stage_cached_jvp_assignments

.. autofunction:: cached_shared_assignments

Nonlinear residuals
-------------------

.. module:: cubie.odesystems.symbolic.codegen.nonlinear_residuals

.. autofunction:: generate_residual_code

.. autofunction:: generate_init_residual_code

.. autofunction:: build_stage_substitutions

Preconditioners
---------------

.. module:: cubie.odesystems.symbolic.codegen.preconditioners

.. autofunction:: generate_neumann_preconditioner_code

.. autofunction:: generate_jacobi_preconditioner_code

.. autofunction:: generate_no_preconditioner_code

Direct sparse LU solvers
------------------------

.. module:: cubie.odesystems.symbolic.codegen.lu_solver

.. autofunction:: generate_lu_solve_code

.. autofunction:: generate_init_lu_solve_code

.. autofunction:: generate_lu_prepare_blocks_code

.. autofunction:: generate_lu_smoothing_solve_code

Static LU pivot orderings
-------------------------

.. module:: cubie.odesystems.symbolic.codegen.lu_pivoting

.. autofunction:: best_ordering

.. autofunction:: markowitz_ordering

.. autofunction:: min_fill_ordering

.. autofunction:: natural_ordering

.. autofunction:: amd_ordering
