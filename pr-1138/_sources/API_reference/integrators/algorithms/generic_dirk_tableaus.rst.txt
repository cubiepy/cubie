DIRK tableau registry
=====================

.. currentmodule:: cubie.integrators.algorithms

``DIRK_TABLEAU_REGISTRY`` exposes diagonally implicit Runge--Kutta schemes as
:class:`~cubie.integrators.algorithms.generic_dirk.DIRKTableau` instances.
Aliases in the registry integrate with :func:`get_algorithm_step` so callers can
select stiffly accurate SDIRK and ESDIRK families without repeating
coefficients.

.. autodata:: DIRK_TABLEAU_REGISTRY
    :annotation: Dict[str, DIRKTableau]

The :class:`DIRKStep` factory defaults to ``"l_stable_dirk_3"``—a
three-stage, third-order L-stable, stiffly accurate DIRK scheme with no
embedded error estimate, so the default runs fixed-step.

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
     - Two-stage trapezoidal (Crank--Nicolson) ESDIRK method.
     - [CrankNicolson1947]_
   * - ``"sdirk_2_2"``
     - Alexander's two-stage, second-order L-stable SDIRK method
       (fixed-step; no embedded estimate).
     - [Alexander1977]_
   * - ``"l_stable_dirk_3"``
     - Three-stage, third-order L-stable SDIRK method with stiff accuracy.
     - [MOOSELStableDirk3]_
   * - ``"kvaerno3"``
     - Four-stage, 3(2) A-L stable ESDIRK method.
     - [Kvaerno2004]_
   * - ``"kvaerno5"``
     - Seven-stage, 5(4) A-L stable ESDIRK method.
     - [Kvaerno2004]_
   * - ``"l_stable_sdirk_4"``
     - Hairer--Wanner five-stage, fourth-order L-stable SDIRK tableau.
     - [HairerWanner1996]_
   * - ``"eldirk32_euler"``
     - RK(3)2-Eul: implicit Euler advanced by ``b``, two explicit stages
       supplying a third-order estimate.
     - [Mahnken2023]_
   * - ``"eldirk32_trapezoidal"``
     - RK(3)2-Trap: trapezoidal rule with one explicit stage supplying a
       third-order estimate.
     - [Mahnken2023]_
   * - ``"eldirk32_ellsiepen"``
     - RK(3)2-Ell: Ellsiepen's SDIRK (``sdirk_2_2``) with one explicit
       stage supplying a third-order estimate.
     - [Mahnken2023]_

Tableau container
-----------------

.. autoclass:: cubie.integrators.algorithms.generic_dirk_tableaus.DIRKTableau
    :members:
    :show-inheritance:

References
----------

.. [SanzSerna1988] J. M. Sanz-Serna. "Runge--Kutta schemes for Hamiltonian systems."
   *BIT Numerical Mathematics* 28(4), 1988.
.. [CrankNicolson1947] J. Crank and P. Nicolson. "A practical method for numerical
   solution of partial differential equations of the heat-conduction type."
   *Math. Proc. Camb. Phil. Soc.* 43(1), 1947.
.. [Alexander1977] R. Alexander. "Diagonally implicit Runge--Kutta methods for stiff
   ODEs." *SIAM J. Numer. Anal.* 14(6), 1977.
.. [MOOSELStableDirk3] Idaho National Laboratory. "LStableDirk3 time integrator."
   *MOOSE Framework Documentation*. https://mooseframework.inl.gov/source/
   timeintegrators/LStableDirk3.html.
.. [Kvaerno2004] A. Kværnø. "Singly diagonally implicit Runge-Kutta methods
   with an explicit first stage." *BIT Numerical Mathematics* 44(3), 2004.
.. [HairerWanner1996] E. Hairer and G. Wanner. *Solving Ordinary Differential
   Equations II: Stiff and Differential-Algebraic Problems* (2nd ed.). Springer,
   1996.
.. [Mahnken2023] R. Mahnken. "Derivation of third order Runge--Kutta methods
   (ELDIRK) by embedding of lower order implicit time integration schemes for
   local and global error estimation." *Computational Mechanics* 72, 1239--1261,
   2023. https://doi.org/10.1007/s00466-023-02347-2.
