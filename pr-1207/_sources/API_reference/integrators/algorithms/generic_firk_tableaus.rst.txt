FIRK tableau registry
=====================

.. currentmodule:: cubie.integrators.algorithms

Cubie stores its built-in fully implicit Runge--Kutta methods in
``FIRK_TABLEAU_REGISTRY`` as
:class:`~cubie.integrators.algorithms.generic_firk_tableaus.FIRKTableau`
instances. You can pass any key from this registry to
:func:`~cubie.batchsolving.solver.solve_ivp`,
:class:`~cubie.batchsolving.solver.Solver` or
:func:`get_algorithm_step`.

.. py:data:: FIRK_TABLEAU_REGISTRY
   :type: dict[str, ~cubie.integrators.algorithms.generic_firk_tableaus.FIRKTableau]

   Cubie looks up built-in fully implicit Runge--Kutta tableaus in this
   dictionary by algorithm name.

When you pass ``algorithm="firk"`` without specifying a tableau, cubie
uses the two-stage, fourth-order Gauss--Legendre tableau
(``"firk_gauss_legendre_2"``).

Available aliases
-----------------

.. list-table:: Named fully implicit Runge--Kutta tableaus
   :header-rows: 1

   * - Key
     - Description
     - Reference
   * - ``"firk_gauss_legendre_2"``
     - Two-stage, fourth-order Gauss--Legendre method with symplectic
       structure. Fixed-step, no embedded error estimate.
     - [HairerLubichWanner2006FIRK]_
   * - ``"firk_gauss_legendre_4"``
     - Four-stage, eighth-order Gauss--Legendre method with a
       second-order embedded error estimate.
     - [HairerLubichWanner2006FIRK]_
   * - ``"radau_iia_3"``
     - Two-stage, third-order Radau IIA method with stiff accuracy and a
       first-order embedded error estimate.
     - [HairerWanner1996FIRK]_
   * - ``"radau_iia_5"``, ``"radau"``
     - Three-stage, fifth-order Radau IIA method with stiff accuracy and
       a smoothed error estimate.
     - [HairerWanner1996FIRK]_
   * - ``"radau_iia_9"``
     - Five-stage, ninth-order Radau IIA method with stiff accuracy and
       a smoothed error estimate.
     - [HairerWanner1996FIRK]_

Tableau containers and helpers
------------------------------

.. autoclass:: cubie.integrators.algorithms.generic_firk_tableaus.FIRKTableau
    :members:
    :show-inheritance:

.. autoclass:: cubie.integrators.algorithms.generic_firk_tableaus.RadauIIATableau
    :members:
    :show-inheritance:

.. autofunction:: cubie.integrators.algorithms.generic_firk_tableaus.compute_embedded_weights

References
----------

.. [HairerLubichWanner2006FIRK] E. Hairer, C. Lubich, and G. Wanner.
   *Geometric Numerical Integration* (2nd ed.). Springer, 2006.
.. [HairerWanner1996FIRK] E. Hairer and G. Wanner. *Solving Ordinary
   Differential Equations II: Stiff and Differential-Algebraic Problems*
   (2nd ed.). Springer, 1996.
