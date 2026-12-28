Choosing an Algorithm
=====================

Cubie provides several groups of ODE integration algorithms, from fast
explicit methods for non-stiff systems to implicit methods for stiff
systems. You select an algorithm by passing its name as ``method`` to
:func:`~cubie.batchsolving.solver.solve_ivp` or ``algorithm`` to
:class:`~cubie.batchsolving.solver.Solver`. Cubie ignores letter case in
algorithm names.

Decision Guide
--------------

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Problem type
     - Recommended group
     - Notes
   * - Non-stiff
     - ERK
     - Fastest per step.
   * - Mildly stiff
     - DIRK or Rosenbrock-W
     - You get reliable handling of stiff dynamics with a DIRK method,
       at higher compile and run cost. With a Rosenbrock-W method,
       cubie runs faster per step.
   * - Very stiff
     - FIRK
     - Use a FIRK method such as ``radau_iia_5`` (or ``radau``) for
       extreme stiffness.

You can also pass a bare group name — ``"erk"``, ``"dirk"``, ``"firk"``
or ``"rosenbrock"`` — and cubie selects its default method for that
group (``tsit5``, ``l_stable_dirk_3``, ``firk_gauss_legendre_2`` and
``ros3p``).

Adaptive or fixed?
------------------

When a method is marked **Yes** under *Adaptive* in the tables below,
cubie can estimate its local error on each step and adjust the step
size automatically. Where an order is written as ``p(q)``, cubie
advances the solution at order ``p`` and estimates the error at order
``q``. For a method without an error estimate, cubie always takes fixed
steps. If you request an adaptive controller with a fixed-step method,
cubie raises a ``UserWarning`` and switches to fixed stepping.

Available Algorithms
--------------------

**Explicit Runge--Kutta (ERK)**

.. list-table::
   :header-rows: 1
   :widths: 40 10 10 40

   * - Name
     - Order
     - Adaptive
     - Notes
   * - ``heun-21``
     - 2
     - No
     - Heun's method.
   * - ``ralston-33``
     - 3
     - No
     - Ralston's third-order method.
   * - ``bogacki-shampine-32`` / ``rk23`` / ``ode23``
     - 3(2)
     - Yes
     - Low-order, cheap per step.
   * - ``classical-rk4`` / ``rk4``
     - 4
     - No
     - Classical fourth-order Runge--Kutta method.
   * - ``fehlberg-45``
     - 5(4)
     - Yes
     - Fehlberg's method.
   * - ``cash-karp-54``
     - 5(4)
     - Yes
     - Cash--Karp method. Cubie uses the Gustafsson controller by
       default.
   * - ``dormand-prince-54`` / ``dopri54`` / ``rk45`` / ``ode45``
     - 5(4)
     - Yes
     - Dormand--Prince 5(4), widely used standard method.
   * - ``tsit5``
     - 5(4)
     - Yes
     - Tsitouras 5(4), often slightly more efficient than
       Dormand--Prince. Cubie's default algorithm and the default for
       ``erk``.
   * - ``vern7``
     - 7(6)
     - Yes
     - Verner's seventh-order method. Cubie uses the Gustafsson
       controller by default.
   * - ``dormand-prince-853`` / ``dop853``
     - 8(5)
     - Yes
     - Dormand--Prince 8(5,3) coefficients with a fifth-order embedded
       error estimate for smooth problems. Cubie uses the Gustafsson
       controller by default.

**Diagonally Implicit Runge--Kutta (DIRK)**

.. list-table::
   :header-rows: 1
   :widths: 40 10 10 40

   * - Name
     - Order
     - Adaptive
     - Notes
   * - ``implicit_midpoint``
     - 2
     - No
     - Symmetric, energy-preserving.
   * - ``trapezoidal_dirk`` / ``ode23t``
     - 2
     - No
     - Trapezoidal rule.
   * - ``sdirk_2_2``
     - 2
     - No
     - Two-stage L-stable SDIRK method.
   * - ``l_stable_dirk_3``
     - 3
     - No
     - Default for ``dirk``. L-stable, stiffly accurate, 3 stages.
   * - ``kvaerno3``
     - 3(2)
     - Yes
     - A-L stable ESDIRK, 4 stages.
   * - ``kvaerno5``
     - 5(4)
     - Yes
     - A-L stable ESDIRK, 7 stages. Cubie uses exact Newton iterations
       by default.
   * - ``l_stable_sdirk_4``
     - 4(3)
     - Yes
     - L-stable, 5 stages. Cubie uses exact Newton iterations by
       default.
   * - ``eldirk32_euler``
     - 2(3)
     - Yes
     - ELDIRK: implicit Euler with two explicit stages.
   * - ``eldirk32_trapezoidal``
     - 2(3)
     - Yes
     - ELDIRK: trapezoidal rule with one explicit stage.
   * - ``eldirk32_ellsiepen``
     - 2(3)
     - Yes
     - ELDIRK: ``sdirk_2_2`` with one explicit stage.

**Fully Implicit Runge--Kutta (FIRK)**

.. list-table::
   :header-rows: 1
   :widths: 40 10 10 40

   * - Name
     - Order
     - Adaptive
     - Notes
   * - ``firk_gauss_legendre_2``
     - 4
     - No
     - Two-stage Gauss--Legendre. Default for ``firk``.
   * - ``firk_gauss_legendre_4``
     - 8(2)
     - Yes
     - Four-stage Gauss--Legendre. Cubie controls the step
       conservatively because it estimates the error at second order.
   * - ``radau_iia_3``
     - 3(1)
     - Yes
     - Two-stage Radau IIA, the cheapest of the Radau methods.
   * - ``radau_iia_5`` / ``radau``
     - 5(3)
     - Yes
     - Three-stage Radau IIA, a strong choice for stiff problems. Cubie
       smooths the error estimate by default, giving a third-order
       estimate. If you set ``use_smoothed_error=False``, the order is
       5(2).
   * - ``radau_iia_9``
     - 9(5)
     - Yes
     - Five-stage Radau IIA for tight tolerances, with five coupled
       stages per step. Cubie uses BiCGSTAB with exact Newton iterations
       by default, and smooths the error estimate to fifth order. If you
       set ``use_smoothed_error=False``, the order is 9(4).

**Rosenbrock-W**

.. list-table::
   :header-rows: 1
   :widths: 40 10 10 40

   * - Name
     - Order
     - Adaptive
     - Notes
   * - ``ros3p``
     - 3(2)
     - Yes
     - Lang and Verwer (2001), 3 stages. Default for ``rosenbrock``.
   * - ``rodas3p``
     - 3(2)
     - Yes
     - Steinebach (2024), 5 stages.
   * - ``rosenbrock23_sciml`` / ``rosenbrock23`` / ``ode23s``
     - 2(3)
     - Yes
     - Shampine and Reichelt (1997), 3 stages. Matches MATLAB's
       ``ode23s``.
   * - ``rosenbrock32``
     - 3(2)
     - Yes
     - Shampine and Reichelt (1997), 3 stages.
   * - ``ros2``
     - 2(1)
     - Yes
     - Verwer et al. (1999), 2 stages.
   * - ``ros2pr``
     - 2(1)
     - Yes
     - Rang (2014), 3 stages.
   * - ``ros2s``
     - 2(1)
     - Yes
     - Rang (2014), 3 stages.
   * - ``ros3``
     - 3(2)
     - Yes
     - Hairer and Wanner (1996), 3 stages.
   * - ``ros3pr``
     - 3(2)
     - Yes
     - Rang (2014), 3 stages.
   * - ``scholz4_7``
     - 3(2)
     - Yes
     - Rang (2014), 3 stages.
   * - ``ros34pw1a``
     - 3(2)
     - Yes
     - Rang and Angermann (2005), 4 stages.
   * - ``ros34pw1b``
     - 3(2)
     - Yes
     - Rang and Angermann (2005), 4 stages.
   * - ``ros34pw2``
     - 3(2)
     - Yes
     - Rang and Angermann (2005), 4 stages.
   * - ``ros34pw3``
     - 4(3)
     - Yes
     - Rang and Angermann (2005), 4 stages.
   * - ``ros34prw``
     - 3(2)
     - Yes
     - Rang (2015), 4 stages.
   * - ``ros3prl``
     - 3(2)
     - Yes
     - Rang (2014), 4 stages.
   * - ``ros3prl2``
     - 3(2)
     - Yes
     - Rang (2014), 4 stages.
   * - ``rok4a``
     - 4(3)
     - Yes
     - Tranquilli and Sandu (2014), 4 stages.
   * - ``rosshamp4``
     - 4(3)
     - Yes
     - Shampine (1982), 4 stages.
   * - ``veldd4``
     - 4(3)
     - Yes
     - van Veldhuizen (1984), 4 stages.
   * - ``velds4``
     - 4(3)
     - Yes
     - van Veldhuizen (1984), 4 stages.
   * - ``grk4t``
     - 4(3)
     - Yes
     - Kaps and Rentrop (1979), 4 stages.
   * - ``grk4a``
     - 4(3)
     - Yes
     - Kaps and Rentrop (1979), 4 stages.
   * - ``ros4lstab``
     - 4(3)
     - Yes
     - Hairer and Wanner (1996), 4 stages.
   * - ``rosenbrockw6s4os``
     - 4
     - No
     - 6 stages.
   * - ``rodas3``
     - 3(2)
     - Yes
     - Sandu et al. (1997), 4 stages.
   * - ``rodas3d``
     - 3(2)
     - Yes
     - Yu et al. (2024), 4 stages.
   * - ``rodas23w``
     - 2(3)
     - Yes
     - Steinebach (2024), 5 stages.
   * - ``rodas4``
     - 4(3)
     - Yes
     - Hairer and Wanner (1996), 6 stages.
   * - ``rodas42``
     - 4(3)
     - Yes
     - Hairer and Wanner (1996), 6 stages.
   * - ``rodas4p``
     - 4(3)
     - Yes
     - Steinebach (1995), 6 stages.
   * - ``rodas4p2``
     - 4(3)
     - Yes
     - Steinebach (2020), 6 stages.
   * - ``rodas4pw``
     - 4(3)
     - Yes
     - Steinebach, 9 stages.
   * - ``rodas5``
     - 5(4)
     - Yes
     - Di Marzo (1993), 8 stages.
   * - ``rodas5p``
     - 5(4)
     - Yes
     - Steinebach (2023), 8 stages.
   * - ``rodas5pe``
     - 5(4)
     - Yes
     - Steinebach (2024), 8 stages.
   * - ``rodas6p``
     - 6(5)
     - Yes
     - Steinebach (2025), 16 stages.

**Simple methods**

.. list-table::
   :header-rows: 1
   :widths: 40 10 10 40

   * - Name
     - Order
     - Adaptive
     - Notes
   * - ``euler``
     - 1
     - No
     - Forward Euler (explicit).
   * - ``backwards_euler``
     - 1
     - No
     - Backward Euler (implicit, L-stable).
   * - ``backwards_euler_pc``
     - 1
     - No
     - Predictor-corrector backward Euler.
   * - ``crank_nicolson``
     - 2(1)
     - Yes
     - Implicit trapezoidal rule. Cubie estimates the error from a
       second backward-Euler solve.

.. _choosing-a-controller:

Choosing a Controller
---------------------

For adaptive algorithms, cubie uses a step-size controller to adjust the
step size after each step. You can choose one by passing
``step_controller`` as ``"fixed"``, ``"i"``, ``"pi"``, ``"pid"`` or
``"gustafsson"``.

**fixed**
   Cubie takes constant steps with no error control. Cubie chooses this
   controller automatically for methods without an error estimate.

**i, pi, pid**
   After every step, cubie compares the estimated error against
   ``atol + rtol * max(|this_state|, |last_state|)`` and proposes the
   next step size to bring the ratio of error to tolerance toward 1. You
   can tune how cubie responds to current and recent error ratios with
   three gain arguments:

   - With ``integral_gain``, cubie scales the step-size adjustment by
     the current step's error-to-tolerance ratio.
   - With ``proportional_gain``, cubie adjusts the step size according
     to how much that ratio changed since the previous step.
   - With ``derivative_gain``, cubie damps sharp changes in how quickly
     the ratio is changing over two steps.

   If you pass gain arguments without naming a ``step_controller``,
   cubie keeps the algorithm's default controller if it already
   supports those gains, and otherwise chooses the simplest of ``"i"``,
   ``"pi"`` and ``"pid"`` that uses every nonzero gain you gave. You
   can also choose a published controller by name with
   ``filter_coefficients``.

**gustafsson**
   Cubie predicts the next step size using the previous step size and
   both the current and previous error ratios, and scales down the step
   as Newton iterations increase. This controller is widely used with
   implicit methods and helps when step rejections are frequent.

Cubie chooses a default step controller tuned for each algorithm, which
you can override for your problem. The examples below use this
Lotka--Volterra system:

.. code-block:: python

   import numpy as np
   from cubie import Solver, create_ODE_system

   LV = create_ODE_system(
       """
       dx = alpha * x - beta * x * y
       dy = delta * x * y - gamma * y
       """,
       states={"x": 10.0, "y": 5.0},
       parameters={"alpha": 1.5, "beta": 1.0, "delta": 0.75, "gamma": 1.0},
   )
   x0_values = np.linspace(5.0, 15.0, 8)
   alpha_values = np.linspace(1.0, 2.0, 8)

To use a different controller, pass its name to
:class:`~cubie.batchsolving.solver.Solver` or
:func:`~cubie.batchsolving.solver.solve_ivp`:

.. code-block:: python

   solver = Solver(
       LV,
       algorithm="dormand-prince-54",
       step_controller="gustafsson",
   )

Automatic calibration
---------------------

Because the fastest algorithm, linear solver, preconditioner and Newton
settings depend on your system, you can let cubie measure them on a
representative batch with :meth:`Solver.calibrate
<cubie.batchsolving.solver.Solver.calibrate>`:

.. code-block:: python

   solver = Solver(LV, algorithm="ros3p", atol=1e-6, rtol=1e-6)
   report = solver.calibrate(
       {"x": x0_values},
       {"alpha": alpha_values},
       duration=10.0,
   )
   print(report.summary())

When you call ``calibrate``, cubie races several algorithm orders and,
for implicit methods, combinations of preconditioner, linear solver,
Newton variant, smoothed-error and dense-predictor settings. Cubie times
each candidate over full-length solves and reports its runtime and
failed-run count. Cubie resizes your batch to a short timing run unless
you pass ``auto_size=False`` to time your exact batch instead. Cubie
ranks reliable candidates by speed ahead of candidates with frequent run
failures, and shows failure rates in the report. By default, cubie
applies the winning configuration to your solver in place. If you only
want the report, pass ``apply=False``.

Because ``calibrate`` compiles many kernels, allow up to half an hour
for a larger system.

Once you have settled on an algorithm, you can call
:meth:`Solver.optimize <cubie.batchsolving.solver.Solver.optimize>` to
have cubie benchmark memory placement, loop unrolling and GPU launch
settings for your system:

.. code-block:: python

   report = solver.optimize(
       {"x": x0_values},
       {"alpha": alpha_values},
       duration=10.0,
   )
   print(report.summary())

Cubie keeps any setting you gave explicitly, or any setting chosen by an
earlier ``optimize`` call, unless you pass ``force=True``. As with
``calibrate``, cubie applies the winning settings in place unless you
pass ``apply=False``, and resizes your batch to a short timing run
unless you pass ``auto_size=False``.
