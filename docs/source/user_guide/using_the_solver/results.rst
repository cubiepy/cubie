Working with Results
====================

When you call :func:`~cubie.solve_ivp` or
:meth:`~cubie.batchsolving.solver.Solver.solve`, cubie returns a
:class:`~cubie.batchsolving.solveresult.SolveResult`.

When integrating large batches, you end up with large data. Unless you're
checking the method against a known reference as a sanity check, you probably
don't need the full time-domain series across the whole integration. To
cut down the output data and speed up the solver, you can save only certain
variables at only certain times, or skip time-domain trajectories altogether
and calculate summary metrics (such as averages or peaks) on the GPU while
cubie integrates.

You can run every example on this page with this Lotka--Volterra system
and one observable:

.. code-block:: python

   import numpy as np
   from cubie import create_ODE_system, solve_ivp

   LV = create_ODE_system(
       """
       predator_death_rate = c*y
       dx = a*x - b*x*y
       dy = -predator_death_rate + d*x*y
       """,
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},
       states={"x": 0.5, "y": 0.3},
       observables=["predator_death_rate"],
   )

Output types
------------

You can choose what cubie records with the ``output_types`` list. If you
leave it out, cubie records ``["state"]``.

``"state"``
   Time-domain state trajectories.

``"observables"``
   Time-domain observable trajectories.

``"time"``
   The time of each saved point.

``"iteration_counters"``
   The solver's work between saved points: Newton iterations, Krylov
   iterations, accepted steps and rejected steps.

You can add any summary metric name, such as ``"mean"`` or ``"max"``, to
record that metric. See `Summary metrics`_ below. You can set how often
cubie saves a time-domain point with ``save_every``. See :doc:`timing`.

.. code-block:: python

   result = solve_ivp(
       LV,
       parameters={"b": np.linspace(0.01, 0.05, 10000)},
       method="ode45",
       duration=100.0,
       save_every=1.0,
       output_types=["state", "observables", "time", "iteration_counters"],
   )

   counters = result.iteration_counters
   newton_iters = counters[:, 0, :]    # per save point, per run
   krylov_iters = counters[:, 1, :]
   accepted_steps = counters[:, 2, :]
   rejected_steps = counters[:, 3, :]

You can inspect the iteration counters to spot runs where cubie
struggles to converge with an implicit algorithm.

Summary metrics
---------------

With summary metrics, you can extract statistics such as the mean, the
maximum or the peaks of a variable without writing its full trajectory
to VRAM. Cubie updates each metric on the GPU as it integrates. You
control how often cubie samples the variables with
``sample_summaries_every`` (which you must pass whenever you ask for
summaries) and the length of each summary window with
``summarise_every``. If you leave ``summarise_every`` out, cubie
calculates one summary over the whole integration. See :doc:`timing` for
how the two intervals fit together.

.. code-block:: python

   result = solve_ivp(
       LV,
       parameters={"b": np.linspace(0.01, 0.05, 10000)},
       method="ode45",
       duration=100.0,
       sample_summaries_every=0.5,
       output_types=["mean", "max"],
   )

   per_summary = result.as_numpy_per_summary
   mean_prey = per_summary["mean"][0, 0, :]   # window 0, x, every run
   peak_prey = per_summary["max"][0, 0, :]

Cubie computes ``"mean"``, ``"std"`` (population standard deviation) and
``"rms"`` from the values sampled every ``sample_summaries_every`` time
units, and estimates first and second derivatives by finite differences
between consecutive samples.

For some summary metrics, such as peak locations inside a window, cubie
records multiple values per window. When you request one of these metrics,
you put the number of results per window in square brackets after the
name, like ``"peaks[5]"``, and cubie creates result rows with a numerical
suffix from ``peaks_1`` through ``peaks_5`` (or the bare name when you ask
for a single peak). Cubie fills unused slots with ``0``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Metric
     - Description
   * - ``"mean"``
     - Arithmetic mean of the sampled values.
   * - ``"std"``
     - Population standard deviation of the sampled values.
   * - ``"rms"``
     - Root-mean-square of the sampled values.
   * - ``"max"``
     - Maximum sampled value.
   * - ``"min"``
     - Minimum sampled value.
   * - ``"max_magnitude"``
     - Maximum absolute value.
   * - ``"peaks[n]"``
     - Sample indices of up to ``n`` positive peaks.
   * - ``"negative_peaks[n]"``
     - Sample indices of up to ``n`` negative peaks.
   * - ``"dxdt_max"``
     - Maximum first derivative (finite difference).
   * - ``"dxdt_min"``
     - Minimum first derivative (finite difference).
   * - ``"d2xdt2_max"``
     - Maximum second derivative (central finite difference).
   * - ``"d2xdt2_min"``
     - Minimum second derivative (central finite difference).

Selecting variables
-------------------

By default cubie saves and summarises every state and observable. To
reduce memory and improve speed, name only the variables you need with
``save_variables`` for the time-domain output and ``summarise_variables``
for the summaries:

.. code-block:: python

   result = solve_ivp(
       LV,
       parameters={"b": np.linspace(0.01, 0.05, 10000)},
       method="ode45",
       duration=100.0,
       save_every=1.0,
       sample_summaries_every=0.5,
       save_variables=["x"],
       summarise_variables=["x", "y"],
       output_types=["state", "mean", "max"],
   )

If you leave ``summarise_variables`` out, cubie summarises the variables
you save.

Result formats
--------------

Cubie returns each output in the ``SolveResult`` as a NumPy array, indexed
by time (or summary window) first, then variable, then run. When you do
not request an individual output—``state``, ``observables``, ``time``, or
``iteration_counters``—cubie returns ``None`` for that attribute. When no
time-domain or summary outputs are active, cubie returns an empty array
for ``time_domain_array`` or ``summaries_array``, and cubie always returns
``status_codes``:

``state`` and ``observables``
   The saved state trajectories and saved observable trajectories. Even
   when you save time as well, cubie puts only the saved state variables
   in ``state``.

``time``
   The time of each saved point as a 2-D array indexed by time and run,
   with no variable axis.

``time_domain_array``
   All active time-domain outputs in one array: cubie places saved states
   first, then saved times when you include ``"time"`` in
   ``output_types``, and then saved observables. You can read
   ``time_domain_legend`` for the label of each column index, including
   ``"time"`` between the saved states and saved observables when you save
   time.

``summaries_array``
   Every summary metric, one row per summary window. You can read
   ``summaries_legend`` for the label of each summary index, such as
   ``"x mean"``, and ``summarised_variable_legend`` for the label of
   each summarised variable index (used in the per-metric arrays from
   ``as_numpy_per_summary``).

``iteration_counters``
   The solver work between saved points, as described above.

``status_codes`` and ``status_messages``
   One status word per run, ``0`` for success. You can look up a failed
   run's index in ``status_messages`` to see the names of its status
   codes. See :doc:`/troubleshooting`.

``parameter_legend`` and ``fixed_parameter_values``
   Cubie sorts the swept parameters by name. You can read
   ``parameter_legend`` for the name of the parameter in each row, and
   ``fixed_parameter_values`` for the value of each parameter that cubie
   held constant across the batch.

As long as you keep a ``SolveResult``, cubie leaves its host arrays intact
when you call ``solver.solve()`` again on the same solver.

You can also convert the result:

- With ``result.as_numpy``, you get a dictionary of in-RAM NumPy copies
  of the arrays, legends, and ``fixed_parameter_values``.
- With ``result.as_numpy_per_summary``, you get a dictionary with the
  time-domain arrays, one separate array per summary metric, and a
  ``"summary_legend"`` entry matching
  ``result.summarised_variable_legend``.
- With ``result.as_pandas``, you get pandas DataFrames for
  ``"time_domain"`` and ``"summaries"`` (empty when you did not request
  that output) and a Series for ``"fixed_parameter_values"``.

Device-resident results
~~~~~~~~~~~~~~~~~~~~~~~

In a normal solve, cubie copies the outputs from the GPU to the host
before it returns. If you want to feed the outputs straight into more GPU
work, you can pass ``on_device=True`` to ``Solver.solve`` to skip that
copy. Cubie returns a
:class:`~cubie.batchsolving.solveresult.DeviceSolveResult` with device
views of the outputs you requested—including ``state`` (only the saved
states, or ``None`` if you did not save states), ``time`` (a 2-D
``(time, run)`` view of the saved times, or ``None`` if you did not save
time), ``observables``, ``state_summaries``, ``observable_summaries``,
``iteration_counters``, and ``status_codes``:

.. code-block:: python

   from cubie import Solver

   solver = Solver(LV, algorithm="ode45")
   result = solver.solve(
       parameters={"b": np.linspace(0.01, 0.05, 10000)},
       duration=100.0,
       output_types=["state", "time"],
       on_device=True,
   )
   result.stream.synchronize()      # the outputs are ready after this
   device_state = result.state      # GPU view of states, no host copy made
   device_time = result.time        # GPU view of times, shape (time, run)

A few points to keep in mind:

- Cubie returns from the solve without waiting for the GPU. You can
  queue more work on ``result.stream`` straight away. To read the
  outputs on the host, synchronise that stream first and then copy them,
  for example with ``result.state.copy_to_host()``.
- Cubie overwrites these device arrays on the next ``solve()`` call on
  the same solver, so copy any device array you want to keep.
- Cubie skips the host-side work, so you get no time-domain or summary
  legends and no NaN masking of failed runs.
- When you pass ``on_device=True``, cubie raises ``ValueError`` if it
  cannot fit your batch on the GPU in one chunk.
- You can use ``on_device=True`` only with ``Solver.solve``, not with
  ``solve_ivp``.
