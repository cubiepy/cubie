:orphan:

Making it Faster (basic)
========================

TL/DR
-----
To get the best performance from cubie:

- Solve many problems at once (thousands if possible).
- Reduce the number of variables and samples you save or summarise.
- Reuse existing :class:`~cubie.batchsolving.solver.Solver` instances.

Parallelism
-----------

For a single IVP, cubie is slower than an optimised CPU library like
SciPy. That is expected: GPUs are built to run thousands of tasks in
parallel rather than one task quickly. Aside from transferring data to
and from the GPU, increasing the number of problems you solve at once by
a factor :math:`n` adds very little to the total time—you get
:math:`n - 1` extra problems solved *almost* for free. The single best
way to speed up cubie is to solve larger batches at once.

Memory
------
The main bottleneck on a GPU is memory traffic. When you run 32,000
integrations at the same time and save a sample of every state, all of
those threads compete for memory bandwidth. The more data you save, the
slower the solve runs. You have three main levers to cut memory traffic:

1. Save fewer variables. If you have a 10-state system and only care
   about one state, save only that state with ``save_variables``.
2. Save fewer time points. If you integrate for 1000 time units and only
   need the end state, leave ``save_every`` unset.
3. Use summary metrics. If you want the mean, standard deviation or
   peaks of a variable, let cubie calculate them on the GPU during the
   solve instead of saving full trajectories and post-processing them on
   the CPU.

Fixed parameters
----------------
Every parameter whose value stays constant across a batch is compiled
directly into the GPU code. That avoids reading it from memory and lets
cubie fit more runs on the GPU at once. See :ref:`parameter-inputs` for
how cubie decides which parameters are fixed.

Profiling with TimeLogger
-------------------------

Cubie includes a built-in profiler that logs the time spent in each
phase of a solve. You can enable it with ``time_logging_level`` on
:func:`~cubie.batchsolving.solver.solve_ivp` or
:class:`~cubie.batchsolving.solver.Solver`:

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
   )

   result = solve_ivp(
       LV,
       parameters={"b": np.linspace(0.01, 0.05, 10000)},
       method="ode45",
       duration=10.0,
       time_logging_level="default",
   )

You can set ``time_logging_level`` to ``"default"`` (high-level phases),
``"verbose"`` (sub-phases), ``"debug"`` (everything), ``"silent"``
(record without printing), or ``None`` (off). After the solve, cubie
prints a summary table. You can also print it yourself at any time:

.. code-block:: python

   from cubie.time_logger import default_timelogger

   default_timelogger.print_summary()

Precision Trade-offs
--------------------

Cubie supports ``float32`` and ``float64``. In single precision
(``float32``) you get about 7 significant figures, and in double
precision (``float64``) about 15. On recent consumer GPUs, such as the
RTX series, single-precision arithmetic is 32 to 64 times faster than
double-precision arithmetic. A ``float64`` value is also twice the size
of a ``float32`` value, so cubie can run fewer systems on the GPU at
once. If you solve to a tight relative tolerance (about ``5e-7`` or
below), a ``float64`` solve can be faster than a ``float32`` solve. At
looser tolerances, a ``float64`` solve is about 2 to 35 times slower,
depending on the system and algorithm.

Buffer Location Tuning
----------------------

Cubie places working arrays either in local memory (fast while registers
hold them, slower once they spill) or in shared memory (a limited
resource per block). With ``auto_performance=True`` (the default), cubie
picks buffer locations, loop unrolling and launch size from your system
and GPU. You can measure the fastest combination directly with
:meth:`~cubie.batchsolving.solver.Solver.optimize`, or set any buffer's location yourself
with its ``*_location`` option (see
:doc:`/user_guide/using_the_solver/configuration`).

Reusing Solvers
---------------
On your first solve, cubie compiles your ODE system and chosen algorithm
into GPU code. Cubie caches compiled kernels on disk so later solves
with the same settings skip compilation (see
:doc:`/user_guide/advanced/caching`). Even with the disk cache, if you
plan to run multiple batches with the same system, create one
:class:`~cubie.batchsolving.solver.Solver` and call
:meth:`~cubie.batchsolving.solver.Solver.solve` repeatedly
instead of calling :func:`~cubie.batchsolving.solver.solve_ivp`.
Reusing the solver keeps the compiled kernel and GPU buffers ready
between batches.
