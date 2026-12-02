ERK tableau registry
====================

.. currentmodule:: cubie.integrators.algorithms

Cubie stores its built-in explicit Runge--Kutta methods in
``ERK_TABLEAU_REGISTRY`` as
:class:`~cubie.integrators.algorithms.generic_erk_tableaus.ERKTableau`
instances. You can pass any key from this registry to
:func:`~cubie.batchsolving.solver.solve_ivp`,
:class:`~cubie.batchsolving.solver.Solver` or
:func:`get_algorithm_step`.

.. py:data:: ERK_TABLEAU_REGISTRY
   :type: dict[str, ~cubie.integrators.algorithms.generic_erk_tableaus.ERKTableau]

   Cubie looks up built-in explicit Runge--Kutta tableaus in this
   dictionary by algorithm name.

When you pass ``algorithm="erk"`` without specifying a tableau, cubie
uses :data:`~cubie.integrators.algorithms.generic_erk_tableaus.DEFAULT_ERK_TABLEAU`
(Tsitouras 5(4), ``"tsit5"``).

Available aliases
-----------------

.. list-table:: Named explicit Runge--Kutta tableaus
   :header-rows: 1

   * - Key
     - Description
     - Reference
   * - ``"heun-21"``
     - Heun's second-order method.
     - [Heun1900]_
   * - ``"ralston-33"``
     - Ralston's third-order method with minimised error constants.
     - [Ralston1962]_
   * - ``"bogacki-shampine-32"``, ``"rk23"``, ``"ode23"``
     - Bogacki--Shampine embedded 3(2) pair.
     - [BogackiShampine1989]_
   * - ``"classical-rk4"``, ``"rk4"``
     - Classical fourth-order Runge--Kutta method.
     - [Kutta1901]_
   * - ``"cash-karp-54"``
     - Cash--Karp embedded 5(4) pair.
     - [CashKarp1990]_
   * - ``"fehlberg-45"``
     - Runge--Kutta--Fehlberg embedded 5(4) pair.
     - [Fehlberg1969]_
   * - ``"dormand-prince-54"``, ``"dopri54"``, ``"rk45"``, ``"ode45"``
     - Dormand--Prince embedded 5(4) pair.
     - [DormandPrince1980]_
   * - ``"tsit5"``
     - Tsitouras embedded 5(4) pair. Default for ``"erk"``.
     - [Tsitouras2011]_
   * - ``"vern7"``
     - Verner embedded 7(6) pair.
     - [Verner2010]_
   * - ``"dormand-prince-853"``, ``"dop853"``
     - Dormand--Prince 8(5,3) coefficients with a fifth-order embedded
       error estimate.
     - [HairerNorsettWanner1993]_

Tableau container
-----------------

.. autoclass:: cubie.integrators.algorithms.generic_erk_tableaus.ERKTableau
    :members:
    :show-inheritance:

References
----------

.. [Heun1900] K. Heun. *Neue Methoden zur approximativen Integration der
   Differentialgleichungen einer unabhängigen Veränderlichen.* Z. Math. Phys.
   45, 1900.
.. [Ralston1962] A. Ralston. "Runge-Kutta methods with minimum error bounds."
   *Math. Comp.* 16, 1962.
.. [BogackiShampine1989] P. Bogacki and L. F. Shampine. "A 3(2) pair of
   Runge-Kutta formulas." *Appl. Math. Lett.* 2(4), 1989.
.. [DormandPrince1980] J. R. Dormand and P. J. Prince. "A family of embedded
   Runge-Kutta formulae." *J. Comput. Appl. Math.* 6(1), 1980.
.. [Kutta1901] W. Kutta. "Beitrag zur näherungsweisen Integration totaler
   Differentialgleichungen." *Zeitschr. Math. Phys.* 46, 1901.
.. [CashKarp1990] J. R. Cash and A. H. Karp. "A variable order Runge-Kutta
   method for initial value problems with rapidly varying right-hand sides."
   *ACM Trans. Math. Softw.* 16(3), 1990.
.. [Fehlberg1969] E. Fehlberg. *Low-order classical Runge-Kutta formulas with
   stepsize control and their application to some heat transfer problems.* NASA
   Technical Report 315, 1969.
.. [Tsitouras2011] Ch. Tsitouras. "Runge-Kutta pairs of order 5(4) satisfying
   only the first column simplifying assumption." *Comput. Math. Appl.* 62(2),
   2011.
.. [Verner2010] J. H. Verner. "Numerically optimal Runge-Kutta pairs with
   interpolants." *Numer. Algorithms* 53, 2010.
.. [HairerNorsettWanner1993] E. Hairer, S. P. Nørsett, and G. Wanner.
   *Solving Ordinary Differential Equations I: Nonstiff Problems* (2nd ed.).
   Springer, 1993.
