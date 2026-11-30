Rosenbrock tableau registry
==========================

.. currentmodule:: cubie.integrators.algorithms

``ROSENBROCK_TABLEAUS`` maps human-friendly identifiers to
:class:`~cubie.integrators.algorithms.generic_rosenbrockw_tableaus.RosenbrockTableau`
instances. The registry powers :func:`get_algorithm_step` aliases and allows
callers to select Rosenbrock-W schemes without manually specifying the
coefficients.

.. autodata:: ROSENBROCK_TABLEAUS
    :annotation: Dict[str, RosenbrockTableau]

The default :class:`GenericRosenbrockWStep` configuration uses the three-stage
third-order ROS3P tableau (``"ros3p"``). The registry contains 37
Rosenbrock and Rosenbrock-W tableaus; see
:doc:`/user_guide/algorithms_and_tuning/choosing_algorithms` for the full
table of names, orders, stage counts, and references.

Highlighted aliases
-------------------

.. list-table:: Representative Rosenbrock-W tableaus
   :header-rows: 1

   * - Key
     - Description
     - Reference
   * - ``"ros3p"``
     - Three-stage 3(2) ROS3P method (default Rosenbrock-W tableau).
     - [LangVerwer2001]_
   * - ``"rodas3p"``
     - Five-stage 3(2) RODAS3P method.
     - [Steinebach2024]_
   * - ``"rosenbrock23"``, ``"ode23s"``, ``"rosenbrock23_sciml"``
     - Three-stage Rosenbrock 2(3) method (MATLAB ``ode23s`` analogue).
     - [ShampineReichelt1997]_

Tableau container
-----------------

.. autoclass:: cubie.integrators.algorithms.generic_rosenbrockw_tableaus.RosenbrockTableau
    :members:
    :show-inheritance:

References
----------

.. [LangVerwer2001] J. Lang and J. Verwer. "ROS3P—An accurate third-order
   Rosenbrock solver designed for parabolic problems." *BIT Numerical
   Mathematics* 41(4), 2001.
.. [Steinebach2024] G. Steinebach. "Construction of Rosenbrock--Wanner
   method Rodas5P and numerical benchmarks within the Julia Differential
   Equations package." *BIT Numerical Mathematics* 63, 2023 (and 2024
   Rodas3P/Rodas23W extensions).
.. [ShampineReichelt1997] L. F. Shampine and M. W. Reichelt. "The MATLAB ODE
   Suite." *SIAM J. Sci. Comput.* 18(1), 1997.
