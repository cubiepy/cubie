Matrix-free solvers
===================

``cubie.integrators.matrix_free_solvers``
-----------------------------------------

.. module:: cubie.integrators.matrix_free_solvers

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   matrix_free_solvers/base_solver
   matrix_free_solvers/linear_solver_base
   matrix_free_solvers/mr_linear_solver
   matrix_free_solvers/bicgstab_solver
   matrix_free_solvers/lu_solver
   matrix_free_solvers/newton_krylov

In :mod:`cubie.integrators.matrix_free_solvers`, cubie builds the CUDA
device functions that solve the linear and nonlinear stage equations of
implicit and Rosenbrock-W integration methods. You normally configure
these solvers through the ``linear_correction_type``, ``newton_*``,
``krylov_*`` and ``preconditioner_*`` options on
:class:`~cubie.batchsolving.solver.Solver` or
:func:`~cubie.batchsolving.solver.solve_ivp` (see
:doc:`/user_guide/using_the_solver/configuration` and
:doc:`/theory/solvers`).

Linear solvers
--------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`MRLinearSolver <matrix_free_solvers/mr_linear_solver>`
     - Matrix-free preconditioned steepest-descent and minimal-residual
       linear solver factory.
   * - :doc:`BiCGSTABSolver <matrix_free_solvers/bicgstab_solver>`
     - Matrix-free preconditioned BiCGSTAB linear solver factory.
   * - :doc:`LUSolver <matrix_free_solvers/lu_solver>`
     - Direct sparse LU linear solver factory wrapping a generated
       ``lu_solve`` device helper.

Nonlinear solver
----------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`NewtonKrylov <matrix_free_solvers/newton_krylov>`
     - Newton--Krylov nonlinear solver factory wrapping a linear solver
       with a warm-started contraction test.

Base classes
------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`MatrixFreeSolver <matrix_free_solvers/base_solver>`
     - Shared factory base managing the convergence norm and prefixed
       tolerance settings.
   * - :doc:`LinearSolverBase <matrix_free_solvers/linear_solver_base>`
     - Abstract linear solver bases, shared configuration classes, and
       the linear solver cache container.

Status codes
------------

Every solver returns a bit-flag status word using
:class:`~cubie.result_codes.CUBIE_RESULT_CODES` (see
:doc:`cubie_result_codes`).
