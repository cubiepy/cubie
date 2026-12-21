Tutorial 2: Summaries Instead of Trajectories
=============================================

If you save full trajectories for a million runs, you will fill your
GPU's memory long before compute time becomes the limit.  Usually you
don't want the full time series anyway.  Instead, you want a few numbers
per run, such as the mean, the maximum, or the peak locations.  In this
tutorial, you'll compute those statistics on the GPU as cubie
integrates, so cubie never stores the full trajectories.

Step 1: A system worth summarising
----------------------------------

You'll use the same Lotka--Volterra system from :doc:`first_sweep`.
Both populations oscillate, which makes per-run statistics useful:

.. code-block:: python

   import numpy as np
   from cubie import create_ODE_system, solve_ivp

   LV = create_ODE_system(
       """
       dx = a*x - b*x*y
       dy = -c*y + d*x*y
       """,
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},
       states={"x": 0.5, "y": 0.3},
       name="LotkaVolterra",
   )

Step 2: Ask for statistics, not trajectories
--------------------------------------------

When you list summary metrics in ``output_types`` and leave ``"state"``
out, cubie skips saving the trajectories:

.. code-block:: python

   result = solve_ivp(
       LV,
       y0={"x": 0.5, "y": 0.3},
       parameters={
           "b": np.linspace(0.01, 0.05, 20),
           "d": np.linspace(0.005, 0.02, 20),
       },
       method="ode45",
       duration=50.0,
       output_types=["mean", "max"],
       sample_summaries_every=0.5,
   )

Cubie samples the variables every ``sample_summaries_every`` time
units, and computes and saves the summaries at the end of each
``summarise_every`` window.  You can think of ``summarise_every`` as
the width of each summary window and ``sample_summaries_every`` as the
spacing between samples.  With ``summarise_every=10.0`` and
``sample_summaries_every=1.0``, cubie computes the first ``"mean"``
from the samples at t = 1, 2, ..., 10, the second from t = 11 through
20, and so on.

If you leave ``summarise_every`` out, cubie computes a single summary
over the whole integration.  You still need to pass
``sample_summaries_every`` whenever you ask for summaries, so cubie
knows how often to sample.  If you want one statistic per window—for
example, to track slow drift—you can set a shorter ``summarise_every``.

Cubie provides 12 built-in metrics, including ``"rms"``, ``"std"``,
``"peaks[n]"``, and first- and second-derivative extrema.  See
:doc:`/user_guide/using_the_solver/results` for the full list.

Step 3: Read the summaries
--------------------------

Cubie returns the summaries as a 3-D array indexed
``[window, summary, run]``.  If you want to work with one metric at a
time, you can read ``result.as_numpy_per_summary``, which gives you a
dict with one ``[window, variable, run]`` array per metric:

.. code-block:: python

   per_metric = result.as_numpy_per_summary
   print(per_metric["max"].shape)           # (1, 2, 400)
   peak_prey = per_metric["max"][0, 0, :]   # window 0, x, all runs
   mean_prey = per_metric["mean"][0, 0, :]

Step 4: Trim what you don't need
--------------------------------

You can cut memory and run time further by summarising only the
variables you care about and skipping the initial transient:

.. code-block:: python

   result = solve_ivp(
       LV,
       y0={"x": 0.5, "y": 0.3},
       parameters={
           "b": np.linspace(0.01, 0.05, 20),
           "d": np.linspace(0.005, 0.02, 20),
       },
       method="ode45",
       duration=50.0,
       settling_time=20.0,                # discard the transient
       output_types=["mean", "max"],
       sample_summaries_every=0.5,
       summarise_variables=["x"],         # only summarise prey
   )

When you pass ``summarise_variables`` (or ``save_variables`` for
time-domain trajectories), cubie records only the variables you name.
With ``settling_time=20.0``, cubie integrates for 20 time units before
it starts sampling, so start-up transients don't affect your statistics.
Cubie adds ``settling_time`` onto ``duration``—here it integrates for
70 time units in total and computes the summary over t = 20 to 70.

When to use which output
------------------------

- **Full trajectories** (``"state"``): best when you're exploring,
  debugging, or plotting a handful of runs.
- **Summaries**: best for large sweeps, likelihood-free inference,
  or any problem where you reduce each run to a few features.  You
  store a handful of values per run instead of
  ``n_saves x n_variables``.
- **Both at once**: you can ask for trajectories and summaries in the
  same solve with separate ``save_every`` and ``summarise_every``
  intervals (see :doc:`/user_guide/using_the_solver/timing`).

In the next tutorial, :doc:`stiff_systems`, you'll work with systems
that need implicit methods and time-dependent forcing.
