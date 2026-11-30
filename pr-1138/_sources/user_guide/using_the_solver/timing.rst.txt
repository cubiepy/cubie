Timing Parameters
=================

CuBIE has three groups of timing parameters: **integration bounds** define
the overall time span, **output timing** parameters control when results
are saved, and **step size** parameters control how the integrator advances
through time.

We use this system in the examples on this page:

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

Three parameters define the time span of integration:

duration
~~~~~~~~

Total length of the recorded integration in simulation time units.
This is the time span over which outputs are saved.

- **Default**: ``1.0``
- **Type**: ``float``

.. code-block:: python

   # Integrate for 100 time units
   result = solve_ivp(
       LV, parameters={"b": b_values}, method="ode45", duration=100.0
   )

t0
~~

Starting time of the integration. Affects time-dependent drivers and
the timestamps in output arrays.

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

Lead-in period before recording begins. The integrator runs for this
duration starting from ``t0``, but no output is saved. This is useful
for allowing transients to decay before collecting data.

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

The total integration time is ``settling_time + duration``. The
integration starts at ``t0`` and runs until ``t0 + settling_time + duration``.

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

Output timing controls how often CuBIE records results during integration.

save_every
~~~~~~~~~~

Time interval between saved state and observable snapshots. Each saved
point includes the current time, state values, and observable values
(depending on your ``output_types`` setting).

- **Default**: If you leave ``save_every`` out when requesting states or
  observables, cubie saves at the end of the recording period, and also
  saves the initial state at ``t0`` when ``settling_time=0``.
- **Type**: ``float`` (simulation time units)

.. code-block:: python

   # Save state every 0.1 seconds of simulation time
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

summarise_every
~~~~~~~~~~~~~~~

Length of each summary window. Cubie splits the recorded integration into
**fixed, non-overlapping windows**. At the end of each window, cubie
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

Spacing between samples within each summary window. At each sample time,
cubie reads the summarised states and observables and updates every
requested metric (for example, adding to a running sum for ``"mean"`` or
updating the running maximum for ``"max"``).

- **Required** whenever you request summary outputs; cubie raises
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

Smaller values of ``sample_summaries_every`` give finer summaries and
more accurate finite-difference derivatives, at the cost of extra solver
stops and updates.

Summary Window Behaviour
~~~~~~~~~~~~~~~~~~~~~~~~

Cubie computes summaries over fixed, non-overlapping windows rather than
sliding windows:

1. Every ``sample_summaries_every`` time units, cubie samples the
   variables and updates each metric.
2. Every ``summarise_every`` time units, cubie finalises the metrics for
   the completed window, writes the results, and resets each window's
   statistics. Derivative and peak metrics keep the last one or two
   samples across the boundary so finite differences and peak checks stay
   continuous between windows.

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

Adaptive controllers use three related parameters to control step sizes:

- ``dt``: Initial step size (starting point for adaptation)
- ``dt_min``: Minimum allowable step size (floor)
- ``dt_max``: Maximum allowable step size (ceiling)

Fixed-step controllers use only ``dt``, which becomes the constant step
size throughout integration.

If you use a fixed-step controller, set ``dt`` 10 to 100 times smaller
than the sharpest corner in your system's solution. If you use an
adaptive controller, set ``dt_max`` shorter than any quasi-periodic
cycle in the solution, so that cubie can't step straight over a cycle
and land back near where it started. If cubie reports
``STEP_TOO_SMALL`` in a run's status code and ``dt_min`` is not much
smaller than the sharpest feature in the solution, decrease ``dt_min``.
If ``dt_min`` is already very small, try an algorithm designed for
stiff systems (see
:doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`). When you
give an adaptive controller no ``dt``, cubie estimates a starting step
for each run. You only need to set ``dt`` if you run many short
integrations and you know a starting step that suits them better than
cubie's estimate.

Default Behaviour
~~~~~~~~~~~~~~~~~

When you leave out the step size parameters, cubie uses ``dt_min=1e-9``
and ``dt_max=1.0`` for adaptive controllers, and estimates a starting
``dt`` for each run automatically. Fixed-step controllers default to
``dt=1e-3``.

When you give only some of the adaptive step parameters, cubie fills in
the rest: if you give ``dt`` without bounds, cubie derives wide
``dt_min`` and ``dt_max`` bounds around it; if you give only one bound,
cubie uses the default for the other (or shifts it so that
``dt_min <= dt_max``) and still estimates each run's starting step. You
can inspect the resulting values on a ``Solver``:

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

When you call ``solver.update()`` to change step parameters mid-session,
cubie tracks which values you set yourself and which it derived:

- **User-set values** stay fixed and are never adjusted automatically.
- **Derived values** are re-derived if you update the parameters they
  depend on.

For example, if you set only ``dt=0.01`` and later update to
``dt=0.001``, cubie derives ``dt_min`` and ``dt_max`` again around your
new ``dt``. If you had also set ``dt_min=1e-4`` yourself, cubie keeps it
at ``1e-4`` and re-derives only ``dt_max``.

Complete Example
----------------

This example shows all timing parameters working together:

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
       dt=0.01,               # Start at 0.01; cubie derives dt_min and dt_max

       # What to save
       output_types=["state", "mean", "max"],
   )

   # Timeline:
   # t=0 to t=10: settling (no output saved)
   # t=10 to t=110: recording period
   #   - 1001 state saves (every 0.1 from t=10 to t=110)
   #   - 10 summary windows (every 10.0 from t=10 to t=110)
   #   - 200 samples per summary window (every 0.05 over 10.0)
