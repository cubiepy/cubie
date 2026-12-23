Timing Parameters
=================

You control timing in cubie with three groups of parameters:
**integration bounds** for the overall time span, **output timing** for
when cubie records results, and **step size** parameters for how cubie
steps through time.

Every example on this page uses this Lotka--Volterra system:

.. code-block:: python

   import numpy as np
   from cubie import Solver, create_ODE_system, solve_ivp

   LV = create_ODE_system(
       """
       dx = a*x - b*x*y
       dy = -c*y + d*x*y
       """,
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},
       states={"x": 0.5, "y": 0.3},
   )
   b_values = np.linspace(0.01, 0.05, 10000)

Integration Bounds
------------------

You set the time span of a solve with three arguments:

duration
~~~~~~~~

The length of the recorded integration in simulation time units. Cubie
saves outputs across this span.

- **Default**: ``1.0``
- **Type**: ``float``

.. code-block:: python

   # Integrate for 100 time units
   result = solve_ivp(
       LV, parameters={"b": b_values}, method="ode45", duration=100.0
   )

t0
~~

The starting time of the integration. Cubie uses ``t0`` when evaluating
time-dependent equations or drivers and when recording output timestamps.

- **Default**: ``0.0``
- **Type**: ``float``

.. code-block:: python

   # Start integration at t=5.0
   result = solve_ivp(
       LV,
       parameters={"b": b_values},
       method="ode45",
       t0=5.0,
       duration=10.0,
   )
   # Cubie records output from t=5.0 to t=15.0

settling_time
~~~~~~~~~~~~~

A lead-in period before cubie begins recording. Cubie integrates for
``settling_time`` starting from ``t0`` without saving any output, so you
can let initial transients decay before collecting data.

- **Default**: ``0.0``
- **Type**: ``float`` (non-negative)

.. code-block:: python

   # Let the system settle for 50 time units, then record 100
   result = solve_ivp(
       LV,
       parameters={"b": b_values},
       method="ode45",
       settling_time=50.0,
       duration=100.0,
   )
   # Cubie integrates from t=0 to t=150 and records from t=50 to t=150

Cubie integrates for a total time of ``settling_time + duration``,
running from ``t0`` to ``t0 + settling_time + duration``.

.. code-block:: text

   Example: t0=5, settling_time=20, duration=50

   t=5                 t=25                                    t=75
   |                    |                                       |
   |<-- settling_time ->|<------------ duration --------------->|
   |       (20)         |                 (50)                  |
   |                    |                                       |
   +--------------------+---------------------------------------+
   ^                    ^                                       ^
   |                    |                                       |
   Integration      Recording                            Integration
   starts           starts                               ends
   (no output)      (output saved)

Output Timing Parameters
------------------------

You control how often cubie saves trajectories and updates summary
metrics with three intervals:

save_every
~~~~~~~~~~

The interval in simulation time units between saved state and observable
snapshots. At each saved point, cubie records the requested time-domain
outputs (states, observables, timestamps and iteration counters).

- **Default**: If you leave ``save_every`` out, cubie saves only the
  start (``t0 + settling_time``) and end of the recorded period.
- **Type**: ``float`` (simulation time units)

.. code-block:: python

   # Save state every 0.1 simulation time units
   result = solve_ivp(
       LV,
       parameters={"b": b_values},
       method="ode45",
       save_every=0.1,
       duration=10.0,
   )
   # Cubie saves 101 points, including t=0

   # Without save_every, cubie saves only the first and last points
   result = solve_ivp(
       LV,
       parameters={"b": b_values},
       method="ode45",
       duration=10.0,
       output_types=["state"],
   )

Cubie saves row ``k`` at ``t0 + settling_time + k * save_every``, to
within one unit of roundoff in the precision of the system. If
``duration`` is not a whole number of ``save_every`` intervals, the last
row is the last one that fits inside ``duration``.

summarise_every
~~~~~~~~~~~~~~~

The length of each summary window. Cubie splits the recorded integration
into **fixed, non-overlapping windows**. At the end of each window, cubie
computes the requested metrics from the samples taken during that window,
writes them to the output, and resets the window statistics for the next
window.

- **Default**: If you leave ``summarise_every`` out when requesting
  summaries, cubie computes and saves one summary at the end of the
  integration.
- **Type**: ``float`` (simulation time units)

.. code-block:: python

   # Summarise over 10 windows, each 1 time unit long
   result = solve_ivp(
       LV,
       parameters={"b": b_values},
       method="ode45",
       summarise_every=1.0,
       sample_summaries_every=0.1,
       duration=10.0,
       output_types=["mean"],
   )

   # Without summarise_every, cubie saves one summary at the end
   result = solve_ivp(
       LV,
       parameters={"b": b_values},
       method="ode45",
       sample_summaries_every=0.1,
       duration=10.0,
       output_types=["mean"],
   )

sample_summaries_every
~~~~~~~~~~~~~~~~~~~~~~

The spacing between samples within each summary window. At each sample
time, cubie reads the summarised states and observables and updates every
requested metric (for example, adding to a running sum for ``"mean"`` or
updating the running maximum for ``"max"``).

- **Required** whenever you request summary outputs. Cubie raises
  ``ValueError`` if you omit it.
- **Type**: ``float`` (simulation time units)
- **Constraint**: When you set ``summarise_every``, it must be an integer
  multiple of ``sample_summaries_every``, and ``sample_summaries_every``
  must fit inside ``duration``.

.. code-block:: python

   # Take 100 samples in each 1-unit window
   result = solve_ivp(
       LV,
       parameters={"b": b_values},
       method="ode45",
       sample_summaries_every=0.01,
       summarise_every=1.0,
       duration=10.0,
       output_types=["mean", "max"],
   )

When you use a smaller ``sample_summaries_every``, you get finer
summaries and more accurate finite-difference derivatives, at the cost of
extra stops during integration.

Summary Window Behaviour
~~~~~~~~~~~~~~~~~~~~~~~~

Cubie computes summaries over fixed, non-overlapping windows rather than
sliding windows:

1. Every ``sample_summaries_every`` time units, cubie samples the
   variables and updates each metric. The first sample is one
   ``sample_summaries_every`` after the start of the recorded period
   (``t0 + settling_time``), so each window ends on a sample.
2. Every ``summarise_every`` time units, cubie finalises the metrics for
   the completed window, writes the results, and resets each window's
   statistics. For derivative and peak metrics, cubie continues tracking
   slopes and peaks across window boundaries rather than starting over
   in each window.

.. code-block:: text

   Timeline with summarise_every=1.0, sample_summaries_every=0.25 (t0=0):

   t=0.0   t=0.25  t=0.5   t=0.75  t=1.0   t=1.25  ...
     |       |       |       |       |       |
             S       S       S      S+W      S      ...

   S = sample taken, W = window closes (summary written, window reset)

You can set ``save_every`` independently of the summary intervals, so
you can save states often while you summarise over long windows, or the
reverse.

Step Size Parameters
--------------------

With an adaptive controller, you can configure three step-size
parameters:

- ``dt``: the first step size.
- ``dt_min``: the smallest step size cubie is allowed to take.
- ``dt_max``: the largest step size cubie is allowed to take.

With a fixed-step controller, cubie uses only ``dt``, taking constant
steps of that size throughout the integration.

If you use a fixed-step controller, set ``dt`` 10 to 100 times smaller
than the sharpest corner in your system's solution. If you use an
adaptive controller, set ``dt_max`` shorter than any quasi-periodic
cycle in the solution, so cubie can't step straight over a cycle and
land back near where it started. If cubie reports ``STEP_TOO_SMALL`` in
a run's status code and ``dt_min`` is not much smaller than the sharpest
feature in the solution, lower ``dt_min``. If ``dt_min`` is already very
small, try an algorithm designed for stiff systems (see
:doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`). When you
give an adaptive controller no ``dt``, cubie estimates a starting step
for each run with Hairer's method, which is the best choice in most
cases. You only need to set ``dt`` if you run many short integrations
and already know a starting step that suits them better than cubie's
estimate.

Defaults and derived bounds
~~~~~~~~~~~~~~~~~~~~~~~~~~~

When you don't specify step-size parameters, cubie uses ``dt_min=1e-9``
and ``dt_max=1.0`` for adaptive controllers (estimating ``dt`` for each
run), and ``dt=1e-3`` for fixed-step controllers.

If you give an adaptive controller only some of ``dt``, ``dt_min`` and
``dt_max``, cubie derives the missing bounds to stay consistent with the
values you set:

- If you give ``dt`` without one or both bounds, cubie sets a wide
  window around ``dt`` for the missing bounds.
- If you give only ``dt_min`` or only ``dt_max``, cubie keeps the
  default for the other bound unless your value crosses it, in which
  case cubie widens the other bound to stay clear of yours.

You can inspect the resolved step sizes on a
:class:`~cubie.batchsolving.solver.Solver`:

.. code-block:: python

   # When you give an adaptive controller dt, cubie derives the bounds
   solver = Solver(LV, algorithm="ode45", dt=0.01)
   print(solver.dt_min, solver.dt, solver.dt_max)

   # When you give only the bounds, cubie estimates each run's starting step
   solver = Solver(LV, algorithm="ode45", dt_min=1e-5, dt_max=0.1)
   print(solver.dt_min, solver.dt_max)

   # Set a fixed step of dt=0.005
   solver = Solver(LV, algorithm="ode45", step_controller="fixed", dt=0.005)
   print(solver.dt)

Update Behaviour
~~~~~~~~~~~~~~~~

When you call :meth:`~cubie.batchsolving.solver.Solver.update` to change step parameters
mid-session, cubie remembers which values you set explicitly and which
values it derived for you. Cubie never overrides a value you set, and
recalculates only derived values if they become inconsistent with your
changes. For example, if you set only ``dt=0.01`` and later update
``dt=0.001``, cubie recalculates both bounds around the new ``dt``. If
you had also set ``dt_min=1e-4`` explicitly, cubie keeps ``dt_min`` at
``1e-4`` and recalculates only ``dt_max``.

Complete Example
----------------

This example uses all three groups of timing parameters together:

.. code-block:: python

   solver = Solver(LV, algorithm="ode45")

   result = solver.solve(
       initial_values={"x": np.linspace(0.1, 2.0, 100)},
       parameters={"b": np.linspace(0.01, 0.05, 100)},

       # Integration bounds
       t0=0.0,
       settling_time=10.0,    # Discard first 10 time units
       duration=100.0,        # Record 100 time units after settling

       # Output timing
       save_every=0.1,        # Save states every 0.1 time units
       summarise_every=10.0,  # Compute summaries every 10 time units
       sample_summaries_every=0.05,  # Sample for summaries every 0.05 units

       # Step size (adaptive controller)
       dt=0.01,               # Start at 0.01 (cubie derives dt_min and dt_max)

       # What to save
       output_types=["state", "mean", "max"],
   )

   # Timeline:
   # t=0 to t=10: settling (no output saved)
   # t=10 to t=110: recording period
   #   - 1001 state saves (every 0.1 from t=10 to t=110)
   #   - 10 summary windows (every 10.0 from t=10 to t=110)
   #   - 200 samples per summary window (every 0.05 over 10.0)
