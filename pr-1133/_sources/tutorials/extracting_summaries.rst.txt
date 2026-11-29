Tutorial 2: Summaries Instead of Trajectories
=============================================

If you save full trajectories for a million runs, you will fill your
GPU's memory long before compute time becomes the limit.  Usually you
don't want the full time series anyway; you want a few numbers per run,
such as the mean, the peak count, or the oscillation amplitude.  This
tutorial shows you how to compute those statistics on the GPU as cubie
integrates, so cubie never stores the full trajectories.

Step 1: A system worth summarising
----------------------------------

Start with the same Lotka--Volterra system from :doc:`first_sweep`.
Both populations oscillate, which makes per-run statistics useful:

.. code-block:: python

   import numpy as np
   import cubie as qb

   LV = qb.create_ODE_system(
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

List the summary metrics you want in ``output_types`` and leave
``"state"`` out, so cubie skips saving the trajectories:

.. code-block:: python

   result = qb.solve_ivp(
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
``summarise_every`` window.  Think of ``summarise_every`` as the width
of each summary window and ``sample_summaries_every`` as the spacing
between samples.  With ``summarise_every=10.0`` and
``sample_summaries_every=1.0``, cubie computes the first ``"mean"``
from the samples at t = 1, 2, ..., 10, the second from t = 11 through
20, and so on.

If you leave ``summarise_every`` out, cubie computes a single summary
over the whole integration.  You still need to pass
``sample_summaries_every`` whenever you ask for summaries, so cubie
knows how often to sample.  Set a shorter ``summarise_every`` when you
want one statistic per window—for example, to track slow drift.

Cubie provides 18 built-in metrics, including ``"rms"``, ``"std"``,
``"peaks[n]"``, and first- and second-derivative extrema.  See
:doc:`/user_guide/using_the_solver/results` for the full list.

Step 3: Read the summaries
--------------------------

Cubie returns the summaries as a 3-D array indexed
``[window, summary, run]``.  To work with one metric at a time, read
``result.as_numpy_per_summary``, which gives you a dict with one
``[window, variable, run]`` array per metric:

.. code-block:: python

   per_metric = result.as_numpy_per_summary
   print(per_metric["max"].shape)           # (1, 2, 400)
   peak_prey = per_metric["max"][0, 0, :]   # window 0, x, all runs
   mean_prey = per_metric["mean"][0, 0, :]

Cubie computes related metrics together in one pass—asking for both
``"max"`` and ``"min"``, or ``"mean"`` and ``"std"``, costs no extra
work, and you still read each result under the name you requested.

Step 4: Trim what you don't need
--------------------------------

You can cut memory and run time further by summarising only the
variables you care about and skipping the initial transient:

.. code-block:: python

   result = qb.solve_ivp(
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

Pass ``summarise_variables`` (or ``save_variables`` for time-domain
trajectories) to record only the variables you name.  With
``settling_time=20.0``, cubie integrates for 20 time units before it
starts sampling, so start-up transients don't affect your statistics.
Cubie adds ``settling_time`` onto ``duration``—here it integrates for
70 time units in total and computes the summary over t = 20 to 70.

When to use which output
------------------------

- **Full trajectories** (``"state"``): use these when exploring,
  debugging, or plotting a handful of runs.
- **Summaries**: use these for large sweeps, likelihood-free inference,
  or any problem where you reduce each run to a few features.  You
  store a handful of values per run instead of
  ``n_saves x n_variables``.
- **Both at once**: you can ask for trajectories and summaries in the
  same solve with separate ``save_every`` and ``summarise_every``
  intervals (see :doc:`/user_guide/using_the_solver/timing`).

The next tutorial, :doc:`stiff_systems`, covers systems that need
implicit methods and time-dependent forcing.
