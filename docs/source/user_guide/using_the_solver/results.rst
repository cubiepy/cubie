Working with Results
====================

Every call to :func:`~cubie.solve_ivp` or
:meth:`~cubie.batchsolving.solver.Solver.solve` returns a
:class:`~cubie.batchsolving.solveresult.SolveResult`.

When integrating large batches, you end up with large data. Unless you're
checking the method against a known reference as a sanity check, you probably
don't need the full time-domain series across the whole integration. To
cut down the output data and speed up the solver, you can save only certain
variables at only certain times, or skip time-domain trajectories altogether
and calculate summary metrics (such as averages or peaks) on the GPU while
cubie integrates.

We use the Lotka-Volterra system with one observable in the examples on
this page:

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

Choose what cubie records with the ``output_types`` list. If you leave it
out, cubie records ``["state"]``.

``"state"``
   Time-domain state trajectories.

``"observables"``
   Time-domain observable trajectories.

``"time"``
   The time of each saved point.

``"iteration_counters"``
   The solver's work between saved points: Newton iterations, Krylov
   iterations, accepted steps and rejected steps.

Add any summary metric name, such as ``"mean"`` or ``"max"``, to record
that metric; see `Summary metrics`_ below. Set how often cubie saves a
time-domain point with ``save_every``; see :doc:`timing`.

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

Use the iteration counters to spot runs where an implicit algorithm is
struggling.

Summary metrics
---------------

With summary metrics, you can extract statistics such as the mean, the
maximum or the peaks of a variable without writing its full trajectory
to VRAM. Cubie updates each metric on the GPU as it integrates. Set how
often cubie samples the variables with ``sample_summaries_every`` (which
you must set whenever you ask for summaries) and the length of each
summary window with ``summarise_every``. If you leave ``summarise_every``
out, cubie calculates one summary over the whole integration. See
:doc:`timing` for how the two intervals fit together.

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

For ``"peaks[n]"`` and ``"negative_peaks[n]"``, replace ``n`` with the
maximum number of peaks to record per window—for example, ``"peaks[5]"``.
Cubie returns ``n`` columns per variable, each holding the 0-based sample
index of a detected local extremum (or ``0`` if fewer than ``n`` peaks
occurred). In ``as_numpy_per_summary``, cubie keys a single peak
(``n=1``) as ``"peaks"`` or ``"negative_peaks"``, and multiple peaks
(``n > 1``) as ``peaks_1`` through ``peaks_n`` (or ``negative_peaks_1``
through ``negative_peaks_n``).

You can request combined metrics directly (such as ``"extrema"`` or
``"mean_std_rms"``) or list their individual names (such as
``["max", "min"]``). Cubie automatically combines matching individual
metrics into one pass, and always labels the output columns by their
individual names (``"max"`` and ``"min"``).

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
   * - ``"extrema"``
     - Maximum and minimum (``max``, ``min``).
   * - ``"max_magnitude"``
     - Maximum absolute value.
   * - ``"peaks[n]"``
     - Sample indices of up to ``n`` local maxima.
   * - ``"negative_peaks[n]"``
     - Sample indices of up to ``n`` local minima.
   * - ``"dxdt_max"``
     - Maximum first derivative (finite difference).
   * - ``"dxdt_min"``
     - Minimum first derivative (finite difference).
   * - ``"dxdt_extrema"``
     - Maximum and minimum first derivative (``dxdt_max``, ``dxdt_min``).
   * - ``"d2xdt2_max"``
     - Maximum second derivative (central finite difference).
   * - ``"d2xdt2_min"``
     - Minimum second derivative (central finite difference).
   * - ``"d2xdt2_extrema"``
     - Maximum and minimum second derivative (``d2xdt2_max``, ``d2xdt2_min``).
   * - ``"mean_std"``
     - Mean and standard deviation (``mean``, ``std``).
   * - ``"std_rms"``
     - Standard deviation and RMS (``std``, ``rms``).
   * - ``"mean_std_rms"``
     - Mean, standard deviation and RMS (``mean``, ``std``, ``rms``).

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
by time (or summary window) first, then variable, then run:

``state`` and ``observables``
   The state and observable trajectories.

``time_domain_array``
   The states followed by the observables, in one array. Read
   ``time_domain_legend`` for the name of each column.

``time``
   The time of each saved point, one column per run.

``summaries_array``
   Every summary metric, one row per summary window. Read
   ``summaries_legend`` for the name of each column, such as ``"x mean"``.

``iteration_counters``
   The solver work between saved points, as described above.

``status_codes`` and ``status_messages``
   One status word per run, ``0`` for success. Look up a failed run's
   index in ``status_messages`` to see the names of its status codes; see
   :doc:`/troubleshooting`.

``parameter_legend`` and ``fixed_parameter_values``
   Cubie sorts the swept parameters by name, so the same row number can
   belong to different parameters in two batches. Read
   ``parameter_legend`` for the name of the parameter in each row, and
   ``fixed_parameter_values`` for the value of each parameter that cubie
   held constant across the batch.

You can also convert the result:

- ``result.as_numpy`` returns a dict of the arrays and legends.
- ``result.as_numpy_per_summary`` returns the same, with the summaries
  split into one array per metric.
- ``result.as_pandas`` returns pandas DataFrames of the time-domain output
  and the summaries.

Device-resident results
~~~~~~~~~~~~~~~~~~~~~~~

In a normal solve, cubie copies the outputs from the GPU to the host
before it returns. If you feed the outputs straight into more GPU work, pass
``on_device=True`` to ``Solver.solve`` to skip that copy. You get a
:class:`~cubie.batchsolving.solveresult.DeviceSolveResult` of device
arrays instead:

.. code-block:: python

   from cubie import Solver

   solver = Solver(LV, algorithm="ode45")
   result = solver.solve(
       parameters={"b": np.linspace(0.01, 0.05, 10000)},
       duration=100.0,
       on_device=True,
   )
   result.stream.synchronize()      # the outputs are ready after this
   device_state = result.state      # GPU array, no host copy made

Keep these points in mind:

- Cubie returns from the solve without waiting for the GPU. You can queue more work
  on ``result.stream`` straight away; to read the outputs on the host,
  synchronise that stream first and then copy them, for example with
  ``result.state.copy_to_host()``.
- Cubie overwrites the arrays on the next ``solve()`` on the same solver.
- Cubie skips the host-side work, so you get no output legends and no NaN
  masking of failed runs.
- Keep the batch small enough to fit on the GPU in one chunk; otherwise
  cubie raises ``ValueError``.
- ``solve_ivp`` closes its solver before it returns, so it has no
  ``on_device`` option.
