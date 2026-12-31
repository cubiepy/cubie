Algorithms
==========

``cubie.integrators.algorithms``
--------------------------------

.. module:: cubie.integrators.algorithms

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   algorithms/butcher_tableau
   algorithms/algorithm_defaults
   algorithms/base_step_config
   algorithms/base_algorithm_step
   algorithms/step_cache
   algorithms/ode_explicit_step
   algorithms/explicit_step_config
   algorithms/explicit_euler_step
   algorithms/ode_implicit_step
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
   algorithms/algorithm_facts
   algorithms/resolve_algorithm

In :mod:`cubie.integrators.algorithms`, cubie builds the explicit and
implicit integration step functions that run on the GPU. For explicit
algorithms, cubie evaluates the right-hand side directly. For implicit
algorithms, cubie solves the nonlinear or linear stage equations with
the solvers in :mod:`cubie.integrators.matrix_free_solvers`. Cubie
compiles every step and helper in the floating-point precision you
configure.

.. _algorithm-defaults:

Default settings
----------------

When you select an algorithm by a bare group name (such as
``algorithm="erk"``), cubie uses the default method and step controller
shown below. When you pass a specific tableau name or alias (such as
``algorithm="radau"``) or a
:class:`~cubie.integrators.algorithms.base_algorithm_step.ButcherTableau`
instance, cubie uses that tableau with the matching step class.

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
     - Crank--Nicolson with an embedded backward-Euler error
       estimate
     - 2(1)
     - Gustafsson predictive: step-ratio clamp 0.2--8.0
   * - ``erk``
     - ``tsit5`` (explicit, seven stages)
     - 5(4)
     - Proportional--integral: ``integral_gain=0.3``,
       ``proportional_gain=0.4``, step-ratio clamp 0.2--10.0
   * - ``dirk``
     - ``l_stable_dirk_3`` (diagonally implicit, three stages)
     - 3
     - Fixed step (no error estimate)
   * - ``firk``
     - ``firk_gauss_legendre_2`` (fully implicit, two coupled stages)
     - 4
     - Fixed step (no error estimate)
   * - ``rosenbrock``
     - ``ros3p`` (linearly implicit, three stages)
     - 3(2)
     - Gustafsson predictive: step-ratio clamp 0.2--8.0

How cubie chooses the step controller
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Adaptive step control requires an embedded error estimate. When you
name an algorithm without setting ``step_controller``, cubie selects a
tuned adaptive controller if the method has an error estimate, and a
fixed-step controller if it does not. Because the default tableaus for
``dirk`` and ``firk`` have no embedded estimate, cubie runs them with
fixed steps unless you pick a tableau that has one (such as
``kvaerno3`` or ``radau``). If you pair an adaptive controller with a
method that has no error estimate, cubie warns with a ``UserWarning``
and switches to fixed stepping. When you pass controller gains or
``filter_coefficients`` without setting ``step_controller``, cubie
keeps the algorithm's default controller if it already supports those
gains, and otherwise switches to the simplest of ``"i"``, ``"pi"`` and
``"pid"`` that uses every nonzero gain you gave.

By default, cubie does not enable a step-freeze deadband. You can pass
``deadband_min`` and ``deadband_max`` so cubie holds ``dt`` unchanged
whenever it proposes a step-size ratio inside that band. You can
override every default per solve. See
:doc:`/user_guide/using_the_solver/configuration` for the full
parameter list.

Implicit solver defaults
~~~~~~~~~~~~~~~~~~~~~~~~

For nonlinear implicit algorithms (``backwards_euler``,
``backwards_euler_pc``, ``crank_nicolson``, ``dirk`` and ``firk``),
cubie solves the stage equations with Newton iterations and a linear
solver. For ``rosenbrock``, which is linearly implicit, cubie solves one
linear system per stage without Newton iteration, so only the
linear-solver and preconditioner settings apply and cubie ignores
``newton_*`` options.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Parameter
     - Default
   * - ``newton_atol`` / ``newton_rtol``
     - step controller's ``atol`` and ``rtol`` divided by 10
   * - ``newton_max_iters``
     - ``8``
   * - ``krylov_atol`` / ``krylov_rtol``
     - step controller's ``atol`` and ``rtol``
   * - ``krylov_max_iters``
     - ``ceil(1.5 * solver width)``
   * - ``linear_correction_type``
     - ``"lu"`` for every DAE. For ODEs, ``"bicgstab"`` for
       ``radau_iia_9``, ``"lu"`` for other ``dirk``, ``firk`` and
       ``rosenbrock`` methods, and ``"minimal_residual"`` otherwise
   * - ``inexact_newton`` / ``prefactored``
     - both ``True`` by default for most ``dirk`` and ``firk`` methods
       (for a few methods, cubie uses exact Newton instead). When you
       choose a different ``linear_correction_type``, cubie sets
       ``inexact_newton`` to ``False`` unless you enable it yourself.
       Cubie uses ``prefactored`` (default ``True``) whenever both
       ``inexact_newton`` and ``linear_correction_type="lu"`` are active
   * - ``preconditioner_type``
     - ``"jacobi"``
   * - ``preconditioner_order``
     - ``2`` for ``"neumann"``, ``0`` for ``"jacobi"``

Base infrastructure
-------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`ButcherTableau <algorithms/butcher_tableau>`
     - Base container for Butcher tableau coefficients.
   * - :doc:`AlgorithmDefaults <algorithms/algorithm_defaults>`
     - Container for algorithm default controller and solver settings.
   * - :doc:`BaseStepConfig <algorithms/base_step_config>`
     - Configuration shared by explicit and implicit steps.
   * - :doc:`BaseAlgorithmStep <algorithms/base_algorithm_step>`
     - Base class for algorithm step factories.
   * - :doc:`StepCache <algorithms/step_cache>`
     - Container for compiled step functions and metadata.

Explicit steps
--------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`ODEExplicitStep <algorithms/ode_explicit_step>`
     - Abstract base class for explicit steps.
   * - :doc:`ExplicitStepConfig <algorithms/explicit_step_config>`
     - Configuration for explicit step factories.
   * - :doc:`ExplicitEulerStep <algorithms/explicit_euler_step>`
     - Forward Euler explicit step.
   * - :doc:`ERKStep <algorithms/generic_erk_step>`
     - Explicit Runge--Kutta step.
   * - :doc:`ERK tableau registry <algorithms/generic_erk_tableaus>`
     - Named explicit Runge--Kutta tableaus and references.

Implicit steps
--------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`ODEImplicitStep <algorithms/ode_implicit_step>`
     - Abstract base class for implicit steps.
   * - :doc:`ImplicitStepConfig <algorithms/implicit_step_config>`
     - Configuration for implicit step factories.
   * - :doc:`BackwardsEulerStep <algorithms/backwards_euler_step>`
     - Backward Euler implicit step.
   * - :doc:`BackwardsEulerPCStep <algorithms/backwards_euler_pc_step>`
     - Predictor-corrector backward Euler step.
   * - :doc:`CrankNicolsonStep <algorithms/crank_nicolson_step>`
     - Crank--Nicolson implicit step.
   * - :doc:`DIRKStep <algorithms/generic_dirk_step>`
     - Diagonally implicit Runge--Kutta step.
   * - :doc:`DIRK tableau registry <algorithms/generic_dirk_tableaus>`
     - Named diagonally implicit Runge--Kutta tableaus and references.
   * - :doc:`FIRKStep <algorithms/generic_firk_step>`
     - Fully implicit Runge--Kutta step.
   * - :doc:`FIRK tableau registry <algorithms/generic_firk_tableaus>`
     - Named fully implicit Runge--Kutta tableaus and references.
   * - :doc:`GenericRosenbrockWStep <algorithms/generic_rosenbrock_step>`
     - Linearly implicit Rosenbrock-W step.
   * - :doc:`Rosenbrock tableau registry <algorithms/generic_rosenbrock_tableaus>`
     - Named Rosenbrock-W tableaus and references.

Factory helpers
---------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`get_algorithm_step <algorithms/get_algorithm_step>`
     - Step-factory resolver for an algorithm name or tableau.
   * - :doc:`AlgorithmFacts and algorithm_facts <algorithms/algorithm_facts>`
     - Algorithm default and capability inspection without building a
       step.
   * - :doc:`resolve_algorithm and algorithm_is_adaptive <algorithms/resolve_algorithm>`
     - Alias resolution and embedded error-estimate lookup.
