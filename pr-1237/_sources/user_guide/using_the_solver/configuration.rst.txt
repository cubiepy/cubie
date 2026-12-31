Solver Options
==============

You can pass any option on this page as a keyword argument to
:func:`~cubie.batchsolving.solver.solve_ivp`, to
:class:`~cubie.batchsolving.solver.Solver`, or to
:meth:`~cubie.batchsolving.solver.Solver.solve` or
:meth:`~cubie.batchsolving.solver.Solver.update`. A solver
keeps the options you give it for later solves. If you leave an option
out, or pass ``None``, cubie uses its default, and if you misspell an
option, cubie raises ``KeyError``.

You can also collect options in a dict and pass it as
``step_control_settings``, ``algorithm_settings``, ``system_settings``,
``output_settings``, ``memory_settings`` or ``loop_settings``, and cubie
treats each key as a keyword argument.

Arguments of one solve
----------------------

:meth:`~cubie.batchsolving.solver.Solver.solve` and
:func:`~cubie.batchsolving.solver.solve_ivp` also take the
arguments below. You need to pass them to each solve that uses them,
because the solver doesn't keep them for later solves.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Argument
     - Default
     - Effect
   * - ``initial_values`` (``y0`` in ``solve_ivp``)
     - ``None``
     - Initial values, as a dict or an array (see :doc:`inputs`).
       If you leave it out or pass ``None``, cubie starts every run from
       the system's default initial values.
   * - ``parameters``
     - ``None``
     - Parameter values, as a dict or an array (see :doc:`inputs`).
       If you leave it out or pass ``None``, cubie uses the system's
       default parameters for every run.
   * - ``grid_type``
     - ``"combinatorial"``
     - With ``"combinatorial"``, cubie solves every combination of the
       values in dict inputs. With ``"verbatim"``, cubie pairs them
       run-for-run (see :doc:`inputs`).
   * - ``fix_constant_parameters``
     - ``True``
     - When ``True``, cubie compiles parameters that have one value
       across the batch directly into the GPU code (see
       :ref:`parameter-inputs`).
   * - ``duration``
     - ``1.0``
     - Length of the recorded integration (see :doc:`timing`).
   * - ``settling_time``
     - ``0.0``
     - Time cubie integrates before it starts recording (see
       :doc:`timing`).
   * - ``t0``
     - ``0.0``
     - Time at the start of the integration (see :doc:`timing`).
   * - ``nan_error_trajectories``
     - ``True``
     - When ``True``, cubie overwrites the output of every run with a
       nonzero status code with NaN (see :doc:`results`).
   * - ``on_device``
     - ``False``
     - ``solve`` only. When ``True``, cubie returns the outputs as GPU
       device arrays without copying them to the host (see
       :doc:`results`).

Choosing the algorithm
----------------------

**algorithm** — the integration algorithm.
    You can pass an algorithm name (see
    :doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`) or a
    :class:`~cubie.integrators.algorithms.base_algorithm_step.ButcherTableau`.
    ``solve_ivp`` calls this option ``method``.

    - Default: ``"tsit5"``

**tableau** — the Butcher tableau for a bare algorithm group name.
    When you select an algorithm with ``"erk"``, ``"dirk"``, ``"firk"``
    or ``"rosenbrock"``, you can pass a matching tableau here to use it
    in place of that group's default tableau.

    - Default: the default tableau for the chosen algorithm group

Controlling accuracy
--------------------

With an adaptive algorithm, cubie chooses each step size to keep the
estimated error within ``atol + rtol * max(|this_state|, |last_state|)``
across the states.

**atol** — absolute error tolerance.
    This sets the error you accept when a state is near zero. You can
    pass a scalar for every state, or an array with one tolerance per
    state.

    - Default: ``1e-6``

**rtol** — relative error tolerance.
    Cubie scales this by the size of the state, so ``rtol=1e-6`` gives
    you roughly six correct digits. You can pass a scalar or an array
    with one tolerance per state.

    - Default: ``1e-6``

On DAE systems, cubie measures the error of the differential states
only.

Controlling the step size
-------------------------

See :doc:`timing` for how ``dt``, ``dt_min`` and ``dt_max`` work
together, and how cubie fills in the values you leave out.

**dt** — the fixed step, or the first step of an adaptive algorithm.
    If you give an adaptive algorithm no ``dt``, cubie estimates a
    starting step for each run.

    - Default: ``1e-3`` for fixed-step algorithms, or estimated per run
      for adaptive algorithms

**dt_min** / **dt_max** — bounds on the adaptive step size.
    If the error is still too large at ``dt_min``, cubie stops the run
    and sets ``STEP_TOO_SMALL`` in its status code.

    - Defaults: ``dt_min=1e-9``, ``dt_max=1.0``

**starting_step_state_fraction** / **starting_step_zero_norm** / **starting_step_target** / **starting_step_max_growth** — tuning constants for cubie's starting-step estimate.
    When you leave ``dt`` unset for an adaptive algorithm, cubie
    estimates a first step from the initial state and its derivative.
    Cubie first picks a step that changes the initial state by
    ``starting_step_state_fraction`` of its scaled norm. When the
    initial state or its derivative has a norm at or below
    ``starting_step_zero_norm``, cubie starts from the geometric mean
    of ``dt_min`` and ``dt_max`` instead. Cubie then refines that guess
    using one test Euler step, targeting a local error of
    ``starting_step_target``, and caps the returned step at
    ``starting_step_max_growth`` times the first guess. If you want a
    smaller starting-step estimate, you can lower
    ``starting_step_target``.

    - Defaults: ``starting_step_state_fraction=0.01``,
      ``starting_step_zero_norm=1e-5``, ``starting_step_target=0.01``,
      ``starting_step_max_growth=100``

Tuning the step controller
--------------------------

**step_controller** — the step-size controller.
    You can choose ``"fixed"``, ``"i"``, ``"pi"``, ``"pid"`` or
    ``"gustafsson"`` (see :ref:`choosing-a-controller`).

    - Default: cubie chooses a default controller tuned for each
      algorithm (and always uses ``"fixed"`` for methods without an
      error estimate)

Cubie tunes the options below for each algorithm, so you rarely need to
change them.

**min_step_shrink** / **max_step_growth** — bounds on how much cubie changes the step size from one step to the next.

    - Defaults: ``min_step_shrink=0.3``, ``max_step_growth=2.0``

**safety** — a safety factor on every proposed step.
    Cubie multiplies each proposed step by this factor. With a value
    below 1.0, cubie takes slightly smaller steps than its error
    estimate allows, giving you fewer rejected steps at a small cost in
    speed.

    - Default: ``0.9``

**deadband_min** / **deadband_max** — a band of step-size ratios that cubie ignores.
    If cubie would change the step size by a ratio inside this band, it
    keeps the current step. Setting both to ``1.0`` turns the band off.

    - Defaults: ``deadband_min=1.0``, ``deadband_max=1.0`` (off)

**integral_gain** / **proportional_gain** / **derivative_gain** — the gains of the ``i``, ``pi`` and ``pid`` controllers.
    See :ref:`choosing-a-controller` for what each gain does. Cubie
    divides each gain by ``order + 1``. If you pass a gain without
    setting ``step_controller``, cubie keeps the algorithm's default
    controller if it already supports that gain, and otherwise picks the
    simplest of ``"i"``, ``"pi"`` and ``"pid"`` that uses every nonzero
    gain you gave.

    - Defaults: cubie chooses gains tuned for your algorithm and
      controller (typically ``integral_gain=1.0`` for ``"i"``, and
      ``integral_gain=0.3``, ``proportional_gain=0.4`` and
      ``derivative_gain=0.0`` for ``"pi"`` and ``"pid"``).

**filter_coefficients** — the exponents of the step law.
    You can pass a ``(beta1, beta2, beta3)`` triple for the step law
    ``dt * error^-beta1 * error_prev^-beta2 * error_prev2^-beta3``, or
    the name of a published controller: ``"basic"``, ``"PI42"``,
    ``"PI33"``, ``"PI34"``, ``"H211PI"`` or ``"H312PID"``. Cubie
    divides the exponents by ``order + 1``. You can't combine
    ``filter_coefficients`` with the gains.

    - Default: the gains above (equivalent to ``"PI34"`` for ``pi`` and
      ``pid``)

**newton_target_iters** — reference Newton iteration count for the ``gustafsson`` controller.
    With the ``gustafsson`` controller, cubie scales down the proposed
    step as Newton iterations increase. Raising this value softens that
    reduction, and lowering it makes cubie shrink the step more strongly
    when Newton solves take many iterations. Cubie doesn't stop the
    Newton solve at this count. Give an integer from 0 to 32767.

    - Default: ``5``

Tuning the implicit solvers
---------------------------

For implicit algorithms (backward Euler, Crank--Nicolson, DIRK, FIRK),
cubie solves a nonlinear system at every step with Newton's method, and
a linear system for each Newton update. For Rosenbrock-W algorithms,
cubie solves only the linear systems, so the Newton options don't apply
to them.

Newton options:

**newton_atol** / **newton_rtol** — Newton convergence tolerances.
    Cubie accepts a Newton solve when the estimated error of the update
    drops below one percent of these tolerances.

    - Default: one tenth of the step controller's ``atol`` and ``rtol``

**newton_max_iters** — the Newton iteration limit.
    If the Newton solve doesn't converge within this many iterations,
    cubie rejects the step and, under an adaptive controller, retries it
    with a smaller step.

    - Default: ``8``

**inexact_newton** — freeze the Newton matrix at the start of each step.
    When ``True``, cubie evaluates the Jacobian once per step instead of
    once per Newton iteration. Cubie ignores this option for
    Rosenbrock-W algorithms.

    - Default: tuned per algorithm (``True`` for most DIRK and FIRK
      methods, and ``False`` for backward Euler, Crank--Nicolson, and
      tableaus marked as defaulting to exact Newton in
      :doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`)

**prefactored** — reuse the LU factors across each step.
    With ``inexact_newton=True`` and ``linear_correction_type="lu"``,
    cubie factorises the frozen matrix once per step for each distinct
    value on the tableau's diagonal and reuses the factors across the
    step. With ``False``, cubie factorises the matrix on every solve.
    Rosenbrock-W algorithms always prefactor.

    - Default: ``True``

**attempt_dense_prediction** — warm-start each Newton solve.
    For DIRK and FIRK algorithms, cubie starts each step's Newton
    solves from a prediction built from the previous step's stages.
    Cubie ignores this option for tableaus that don't support stage
    prediction.

    - Default: tuned per algorithm (``True`` for FIRK and DIRK tableaus
      without an error estimate, and ``False`` for DIRK tableaus with an
      error estimate)

Linear solver options:

**linear_correction_type** — the linear solver.
    With ``"lu"``, cubie factorises the matrix and solves it directly,
    which is usually faster for stiff problems and slower for easy
    problems.
    The iterative solvers are ``"minimal_residual"``,
    ``"steepest_descent"`` and ``"bicgstab"``. ``"minimal_residual"`` is
    usually the fastest iterative solver, but the least robust. With
    ``"bicgstab"``, cubie applies the Jacobian twice per iteration
    instead of once.

    - Default: tuned per algorithm (``"lu"`` for DIRK, FIRK,
      Rosenbrock-W and all DAEs, and ``"minimal_residual"`` for backward
      Euler and Crank--Nicolson)

**krylov_atol** / **krylov_rtol** — the tolerances cubie uses to weight the iterative linear solver's stopping test.

    - Default: the step controller's ``atol`` and ``rtol``

**krylov_max_iters** — the linear iteration limit for each Newton update.

    - Default: 1.5 times the linear system dimension, rounded up

**krylov_residual_reduction** / **krylov_residual_floor** — the stopping test of the iterative linear solver.
    Cubie stops each linear solve once its weighted residual falls
    below ``floor + reduction * ||b||``, where ``||b||`` is the weighted
    right-hand side at the start of the solve. With the relative term,
    cubie avoids solving early Newton updates more tightly than needed.

    - Defaults: ``krylov_residual_reduction`` matches the smallest
      ``rtol`` for an adaptive controller (or machine epsilon for a
      fixed controller), and ``krylov_residual_floor`` is the square
      root of machine epsilon

**preconditioner_type** — the preconditioner.
    You can choose ``"jacobi"``, ``"neumann"`` or ``"none"``. With no
    preconditioner, cubie is fastest on easy systems. Between
    ``"jacobi"`` and ``"neumann"``, the faster preconditioner depends on
    your system and algorithm. Cubie rejects ``"neumann"`` on DAE
    systems.

    - Default: ``"jacobi"``

**preconditioner_order** — the number of terms in the preconditioner's series.
    Cubie computes one Jacobian product per term each time it applies
    the preconditioner. Extra terms save linear iterations only while
    the series converges, so you should use a low order on a system with
    large off-diagonal Jacobian entries. If you choose ``"neumann"``,
    you need to set ``preconditioner_order`` to at least ``1``. With
    ``"jacobi"`` at order ``0``, cubie performs a plain diagonal solve.

    - Default: ``2`` for ``"neumann"``, ``0`` for ``"jacobi"``

Error smoothing options:

**use_smoothed_error** — smooth the error estimate.
    If the tableau supports it, cubie adds one linear solve per step to
    filter stiff components out of the error estimate. You usually gain
    more from the larger steps than you lose to the extra solve. If the
    tableau doesn't support smoothing, cubie warns and leaves it off.

    - Default: ``True`` for Radau IIA methods, ``False`` otherwise

**error_atol** / **error_rtol** / **error_max_iters** / **error_residual_reduction** / **error_residual_floor** — the settings of the smoothing solve.
    These work like their ``krylov_`` counterparts, applied to the extra
    linear solve enabled by ``use_smoothed_error``.

    - Default: the value of the matching ``krylov_`` option

DAE options:

**dae_initialisation** — make a DAE's initial values consistent.
    At the start of every run, before the first step and the initial
    save at ``t0``, cubie solves for consistent initial states
    starting from the values you gave. With ``"brown"``, cubie holds
    the differential states fixed and solves for the algebraic states.
    With ``"shampine"``, cubie takes one backward Euler step of the
    initial step size, which can adjust both differential and
    algebraic states. With ``"none"``, cubie skips initialisation. If
    initialisation fails, cubie ends the run at ``t0`` and sets
    ``DAE_INITIALISATION_FAILED`` in its status code. Cubie ignores
    this option on systems that aren't DAEs.

    - Default: ``"brown"``

Choosing what gets saved
------------------------

See :doc:`results` for each of these options.

**output_types** — what to record.
    You can pass any combination of ``"state"``, ``"observables"``,
    ``"time"``, ``"iteration_counters"`` and the summary metric names.

    - Default: ``["state"]``

**save_variables** / **summarise_variables** — the variables to save and summarise, by name.
    You can also select variables by index with
    ``saved_state_indices``, ``saved_observable_indices``,
    ``summarised_state_indices`` and ``summarised_observable_indices``.

    - Default: every state and observable. If you leave
      ``summarise_variables`` out, cubie summarises the saved variables

**save_every** / **summarise_every** / **sample_summaries_every** — how often to save, summarise and sample.
    See :doc:`timing` for each interval.

    - Defaults: without ``save_every``, cubie saves the first and last
      points. Without ``summarise_every``, cubie summarises once at the
      end. You must pass ``sample_summaries_every`` if you request any
      summary.

Drivers
-------

See :doc:`/user_guide/defining_systems/drivers` for each of these
options.

**drivers** — the forcing data, as a :class:`~cubie.array_interpolator.DriverSamples`.

**order** — the polynomial order of the spline cubie fits to the samples.

    - Default: ``3``

**wrap** — repeat the samples outside their time range.

    - Default: ``True``

**boundary_condition** — the end condition of the spline fit.

    - Default: ``"periodic"`` with ``wrap=True``, ``"clamped"`` with
      ``wrap=False``

Precision and compilation
-------------------------

**precision** — the floating-point type of the solve.
    You can pass ``numpy.float32`` or ``numpy.float64``.

    - Default: the precision you built the system with (``float32``
      unless you set it)

**operation_ordering** — the order of the operations in your system's generated code.
    You can choose ``"liveness_auto"``, ``"kahn"``, ``"greedy"`` or
    ``"dfs"``.

    - Default: the ``CUBIE_OPERATION_ORDERING`` environment variable,
      or ``"liveness_auto"`` if you haven't set it

**lineinfo** — compile source-line data for profilers such as Nsight Compute.
    If you change it, cubie rebuilds every kernel.

    - Default: the ``CUBIE_LINEINFO`` environment variable, or off if
      you haven't set it

**nsz** / **contract** / **arcp** / **afn** / **reassoc** / **ftz** — the compiler's fast-math flags.
    When enabled, ``nsz`` lets the compiler ignore the sign of zero,
    ``contract`` lets it fuse multiplies and adds, ``arcp`` lets it
    replace a division with a multiplication by the reciprocal, ``afn``
    lets it use approximate ``log``, ``exp`` and ``pow``, ``reassoc``
    lets it regroup chains of additions and multiplications, and ``ftz``
    lets it flush subnormal numbers to zero.

    - Defaults: ``reassoc=False``, and every other flag ``True``

**lto** — optimise across device functions when cubie links the kernel.

    - Default: ``True``

**kernel_name** — the name of the compiled kernel in profiler output.
    Cubie appends ``_ltoon`` or ``_ltooff`` to custom and default names.

    - Default: the algorithm name followed by the system name

Performance
-----------

**auto_performance** — choose buffer locations, loop unrolling and the launch shape for your system and GPU.
    Cubie never overrides a ``*_location``, ``unroll_*`` or
    ``blocksize`` option that you set explicitly.

    - Default: ``True``

**blocksize** — the number of threads in each CUDA block.
    You can also pass ``blocksize`` to
    :meth:`~cubie.batchsolving.solver.Solver.solve` to set it for a
    single launch.

    - Default: chosen by cubie

**max_registers** — the register limit for each thread.
    With a lower limit, you can run more threads at once, though the
    compiler spills more values to memory.

    - Default: no limit

**unroll_stage** / **unroll_step_element** / **unroll_accumulator** / **unroll_solver_element** / **unroll_norms** / **unroll_other_small** / **unroll_newton_exits** / **unroll_krylov_exits** — loop unrolling for each group of loops.
    You can pass ``True`` to unroll the loops fully, ``False`` to leave
    them to the compiler, ``UnrollChoice.ROLLED`` (import
    :class:`~cubie.CUDAFactory.UnrollChoice` from ``cubie.CUDAFactory``)
    to keep them rolled, or ``(True, k)`` to unroll them ``k`` times.
    The groups cover the loops over tableau
    stages, state elements in each step, the stage accumulator, solver
    elements, norms, small fills/saves/counters, Newton iterations, and
    linear-solver iterations.

    - Default: chosen by cubie under ``auto_performance``, and otherwise
      ``True`` (except ``UnrollChoice.ROLLED`` for
      ``unroll_krylov_exits``)

**\*_location** options (``state_location``, ``timestep_memory_location`` and about forty more) — where each working buffer lives.
    You can pass ``"local"`` for per-thread memory or ``"shared"`` for
    per-block memory. Cubie computes the same results with either
    location.

    - Default: chosen by cubie under ``auto_performance``, and otherwise
      ``"local"``

Memory and caching
------------------

See :doc:`/user_guide/advanced/memory` and
:doc:`/user_guide/advanced/caching` for these options.

**mem_proportion** — the share of VRAM this solver may use.
    You can pass a number between ``0.0`` and ``1.0``. Cubie enforces
    proportions when the memory manager is in ``"active"`` mode (you can
    switch modes with ``cubie.default_memmgr.set_limit_mode("active")``,
    which applies to every solver sharing ``default_memmgr``). With
    ``None``, cubie puts the solver in the automatic pool and divides
    the remaining VRAM equally between the solvers in that pool.

    - Default: ``None``

**stream_group** — the name of the stream group the solver runs on.
    Cubie runs every solver in a group on one CUDA stream.

    - Default: ``"solver"``

**memory_manager** — the :class:`~cubie.memory.mem_manager.MemoryManager` that cubie uses to allocate the solver's memory.

    - Default: ``cubie.default_memmgr``

**cache_enabled** — read compiled kernels from the disk cache and save new kernels to it.

    - Default: ``True``

**cache_dir** — the directory of the compiled-kernel cache.

    - Default: the ``CUBIE_KERNEL_CACHE_DIR`` environment variable, or
      the shared cache root if you haven't set it

**max_cache_entries** — the number of compiled kernels cubie keeps in each cache directory before it removes the least recently used kernel.
    When set to ``0``, cubie keeps every kernel.

    - Default: the ``CUBIE_MAX_CACHE_ENTRIES`` environment variable, or
      ``0`` if you haven't set it

Logging
-------

**time_logging_level** — how much timing information cubie prints.
    You can pass ``"default"``, ``"verbose"`` or ``"debug"`` to print
    more detail, ``"silent"`` to record GPU timings without printing
    them, or ``None`` to turn timing off.

    - Default: ``None``
