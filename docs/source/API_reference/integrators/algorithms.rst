Algorithms
==========

``cubie.integrators.algorithms``
--------------------------------

.. currentmodule:: cubie.integrators.algorithms

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   algorithms/base_step_config
   algorithms/base_algorithm_step
   algorithms/step_cache
   algorithms/explicit_step_config
   algorithms/explicit_euler_step
   algorithms/implicit_step_config
   algorithms/backwards_euler_step
   algorithms/backwards_euler_pc_step
   algorithms/crank_nicolson_step
   algorithms/generic_erk_step
   algorithms/generic_erk_tableaus
   algorithms/generic_dirk_step
   algorithms/generic_dirk_tableaus
   algorithms/generic_firk_step
   algorithms/generic_firk_tableaus
   algorithms/generic_rosenbrock_step
   algorithms/generic_rosenbrock_tableaus
   algorithms/get_algorithm_step

Factories in :mod:`cubie.integrators.algorithms` assemble explicit and implicit
step implementations that plug into the CUDA-based integrator loop. Explicit
steps wrap direct right-hand-side evaluations, while implicit steps couple
user-supplied device callbacks with matrix-free Newton–Krylov helpers to
satisfy nonlinear solves. Precision handling is central: every factory
propagates the configured precision through compiled device helpers and the
shared linear and nonlinear solver stack.

.. _algorithm-defaults:

Default settings
----------------

When you request a general algorithm name such as ``algorithm="erk"``,
cubie uses the default method and step controller listed below. When you
request a specific tableau alias such as ``algorithm="radau"``, cubie
selects that method instead.

.. list-table::
   :header-rows: 1
   :widths: 20 36 10 34

   * - Name
     - Default method
     - Order
     - Default step control
   * - ``euler``
     - Forward Euler (explicit, single stage)
     - 1
     - Fixed step
   * - ``backwards_euler``
     - Backward Euler (implicit, single stage)
     - 1
     - Fixed step
   * - ``backwards_euler_pc``
     - Backward Euler with a forward-Euler predictor
     - 1
     - Fixed step
   * - ``crank_nicolson``
     - Crank–Nicolson with an embedded backward-Euler error
       estimate
     - 2
     - Gustafsson predictive: step-ratio clamp 0.2–8.0
   * - ``erk``
     - ``tsit5`` (explicit, seven stages)
     - 5(4)
     - Integral: ``integral_gain=1.2``, step-ratio clamp 0.2–10.0
   * - ``dirk``
     - ``l_stable_dirk_3`` (diagonally implicit, three stages)
     - 3
     - Fixed step — the default tableau has no error estimate
   * - ``firk``
     - ``firk_gauss_legendre_2`` (fully implicit, two coupled
       stages)
     - 4
     - Fixed step — the default tableau has no error estimate
   * - ``rosenbrock``
     - ``ros3p`` (linearly implicit, three stages)
     - 3(2)
     - Gustafsson predictive: step-ratio clamp 0.2–8.0

How the step controller is chosen
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Adaptive step control needs an embedded error estimate. When you name an
algorithm or tableau without setting ``step_controller``, cubie picks
the default controller for that method if it provides an error estimate
— an integral controller for explicit Runge–Kutta, a PI controller for
DIRK, and the Gustafsson predictive controller for FIRK, Rosenbrock-W,
and Crank–Nicolson — and a fixed-step controller if it does not. This
is why ``dirk`` and ``firk`` run fixed-step out of the box: their
default tableaus have no embedded error estimate, whereas aliases that
provide one (such as ``radau``) use adaptive stepping automatically. If
you pair an adaptive controller with a method that has no error
estimate, cubie falls back to fixed stepping and raises a
``UserWarning``. If you pass gains or ``filter_coefficients`` without a
``step_controller``, cubie selects the smallest of ``i``/``pi``/``pid``
that uses every nonzero gain you gave.

Cubie leaves the step-freeze deadband off by default. If you want cubie
to hold ``dt`` steady for step ratios inside a band, set
``deadband_min`` and ``deadband_max``. You can override any of these
defaults per solve — see
:doc:`/user_guide/using_the_solver/configuration` for the full parameter
list.

Implicit solver defaults
~~~~~~~~~~~~~~~~~~~~~~~~

For implicit algorithms (``backwards_euler``, ``backwards_euler_pc``,
``crank_nicolson``, ``dirk``, ``firk``), cubie solves the stage
equations with a matrix-free Newton–Krylov iteration. For ``rosenbrock``
methods, cubie performs one linear solve per stage instead of Newton
iteration, so only the Krylov and preconditioner settings below apply
and the ``newton_*`` parameters do not.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Parameter
     - Default
   * - ``newton_atol`` / ``newton_rtol``
     - step controller ``atol`` / ``rtol`` divided by 10 (``1e-7`` at
       default tolerances)
   * - ``newton_max_iters``
     - ``8``
   * - ``krylov_atol`` / ``krylov_rtol``
     - step controller ``atol`` / ``rtol`` (``1e-6`` by default)
   * - ``krylov_max_iters``
     - ``ceil(1.5 * solver width)``
   * - ``linear_correction_type``
     - ``"lu"`` for ``dirk``, ``firk``, ``rosenbrock``, and every DAE;
       ``"minimal_residual"`` otherwise
   * - ``inexact_newton`` / ``prefactored``
     - both ``True`` for ``dirk`` and ``firk`` when using ``"lu"``
       (a few tableaus default to exact Newton); ``inexact_newton``
       defaults to ``False`` with iterative linear solvers. Cubie always
       prefactors Rosenbrock-W methods.
   * - ``preconditioner_type``
     - ``"jacobi"``
   * - ``preconditioner_order``
     - the type's default: ``2`` for ``"neumann"``, ``0`` for
       ``"jacobi"``

Base infrastructure
-------------------

* :doc:`BaseStepConfig <algorithms/base_step_config>` – attrs configuration shared by explicit and implicit steps.
* :doc:`BaseAlgorithmStep <algorithms/base_algorithm_step>` – base class that wires precision and CUDA compilation helpers.
* :doc:`StepCache <algorithms/step_cache>` – container storing compiled kernels and loop scratch buffers.

Explicit steps
--------------

* :doc:`ExplicitStepConfig <algorithms/explicit_step_config>` – configuration for explicit step factories.
* :doc:`ExplicitEulerStep <algorithms/explicit_euler_step>` – Euler step that invokes the RHS device function.
* :doc:`ERKStep <algorithms/generic_erk_step>` – multistage explicit Runge–Kutta step with adaptive control defaults.
* :doc:`ERK tableau registry <algorithms/generic_erk_tableaus>` – named explicit Runge–Kutta tableaus and references.

Implicit steps
--------------

* :doc:`ImplicitStepConfig <algorithms/implicit_step_config>` – configuration for implicit step factories.
* :doc:`BackwardsEulerStep <algorithms/backwards_euler_step>` – backward Euler implicit algorithm.
* :doc:`BackwardsEulerPCStep <algorithms/backwards_euler_pc_step>` – predictor-corrector backward Euler variant.
* :doc:`CrankNicolsonStep <algorithms/crank_nicolson_step>` – Crank–Nicolson implicit algorithm.
* :doc:`DIRKStep <algorithms/generic_dirk_step>` – diagonally implicit Runge–Kutta methods with embedded error estimates.
* :doc:`DIRK tableau registry <algorithms/generic_dirk_tableaus>` – named diagonally implicit Runge–Kutta tableaus and references.
* :doc:`FIRKStep <algorithms/generic_firk_step>` – fully implicit Runge–Kutta methods (Gauss–Legendre, Radau IIA).
* :doc:`FIRK tableau registry <algorithms/generic_firk_tableaus>` – named fully implicit Runge–Kutta tableaus and references.
* :doc:`GenericRosenbrockWStep <algorithms/generic_rosenbrock_step>` – linearly implicit Rosenbrock-W methods.
* :doc:`Rosenbrock tableau registry <algorithms/generic_rosenbrock_tableaus>` – named Rosenbrock-W tableaus and references.

Factory helpers
---------------

* :doc:`get_algorithm_step <algorithms/get_algorithm_step>` – resolves step factories by enum or name.

Dependencies
------------

Implicit steps depend on :mod:`cubie.integrators.matrix_free_solvers` for the
linear and Newton–Krylov factories and reuse :class:`cubie.CUDAFactory`
utilities for JIT compilation and caching. All algorithms expect caller
supplied device callbacks for time derivatives, operator assembly, and
observable evaluation, operating on preallocated device buffers whose precision
matches the configured integration precision.
