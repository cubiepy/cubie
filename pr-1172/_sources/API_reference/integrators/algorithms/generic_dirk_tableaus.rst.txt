DIRK tableau registry
=====================

.. currentmodule:: cubie.integrators.algorithms

Cubie stores its built-in diagonally implicit Runge--Kutta methods in
``DIRK_TABLEAU_REGISTRY`` as
:class:`~cubie.integrators.algorithms.generic_dirk_tableaus.DIRKTableau`
instances. You can pass any key from this registry to
:func:`~cubie.batchsolving.solver.solve_ivp`,
:class:`~cubie.batchsolving.solver.Solver` or
:func:`get_algorithm_step`.

.. py:data:: DIRK_TABLEAU_REGISTRY
   :type: dict[str, ~cubie.integrators.algorithms.generic_dirk_tableaus.DIRKTableau]

   Cubie looks up built-in diagonally implicit Runge--Kutta tableaus in
   this dictionary by algorithm name.

When you pass ``algorithm="dirk"`` without specifying a tableau, cubie
uses ``"l_stable_dirk_3"`` — a three-stage, third-order L-stable,
stiffly accurate method with no embedded error estimate, which runs
with fixed steps by default.

Available aliases
-----------------

.. list-table:: Named diagonally implicit Runge--Kutta tableaus
   :header-rows: 1

   * - Key
     - Description
     - Reference
   * - ``"implicit_midpoint"``
     - Single-stage implicit midpoint rule with symplectic structure.
     - [SanzSerna1988]_
   * - ``"trapezoidal_dirk"``, ``"ode23t"``
     - Two-stage trapezoidal ESDIRK method.
     - [CrankNicolson1947]_
   * - ``"sdirk_2_2"``
     - Alexander's two-stage, second-order L-stable SDIRK method.
     - [Alexander1977]_
   * - ``"l_stable_dirk_3"``
     - Three-stage, third-order L-stable SDIRK method with stiff
       accuracy. Default for ``"dirk"``.
     - [MOOSELStableDirk3]_
   * - ``"kvaerno3"``
     - Four-stage, third-order A-L stable ESDIRK 3(2) pair.
     - [Kvaerno2004]_
   * - ``"kvaerno5"``
     - Seven-stage, fifth-order A-L stable ESDIRK 5(4) pair.
     - [Kvaerno2004]_
   * - ``"l_stable_sdirk_4"``
     - Hairer--Wanner five-stage, fourth-order L-stable SDIRK 4(3)
       pair.
     - [HairerWanner1996]_
   * - ``"eldirk32_euler"``
     - RK(3)2-Eul: implicit Euler with two explicit stages for a
       third-order error estimate.
     - [Mahnken2023]_
   * - ``"eldirk32_trapezoidal"``
     - RK(3)2-Trap: trapezoidal rule with one explicit stage for a
       third-order error estimate.
     - [Mahnken2023]_
   * - ``"eldirk32_ellsiepen"``
     - RK(3)2-Ell: Ellsiepen's SDIRK (``sdirk_2_2``) with one explicit
       stage for a third-order error estimate.
     - [Mahnken2023]_

Tableau container
-----------------

.. autoclass:: cubie.integrators.algorithms.generic_dirk_tableaus.DIRKTableau
    :members:
    :show-inheritance:

References
----------

.. [SanzSerna1988] J. M. Sanz-Serna. "Runge--Kutta schemes for Hamiltonian
   systems." *BIT Numerical Mathematics* 28(4), 1988.
.. [CrankNicolson1947] J. Crank and P. Nicolson. "A practical method for
   numerical solution of partial differential equations of the
   heat-conduction type." *Math. Proc. Camb. Phil. Soc.* 43(1), 1947.
.. [Alexander1977] R. Alexander. "Diagonally implicit Runge--Kutta methods
   for stiff ODEs." *SIAM J. Numer. Anal.* 14(6), 1977.
.. [MOOSELStableDirk3] Idaho National Laboratory. "LStableDirk3 time
   integrator." *MOOSE Framework Documentation*.
   https://mooseframework.inl.gov/source/timeintegrators/LStableDirk3.html.
.. [Kvaerno2004] A. Kværnø. "Singly diagonally implicit Runge--Kutta
   methods with an explicit first stage." *BIT Numerical Mathematics*
   44(3), 2004.
.. [HairerWanner1996] E. Hairer and G. Wanner. *Solving Ordinary
   Differential Equations II: Stiff and Differential-Algebraic Problems*
   (2nd ed.). Springer, 1996.
.. [Mahnken2023] R. Mahnken. "Derivation of third order Runge--Kutta
   methods (ELDIRK) by embedding of lower order implicit time integration
   schemes for local and global error estimation." *Computational Mechanics*
   72, 1239--1261, 2023. https://doi.org/10.1007/s00466-023-02347-2.
