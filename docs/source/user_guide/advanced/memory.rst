GPU Memory Management
=====================

Cubie manages GPU memory (VRAM) automatically, so you rarely need to
configure it yourself. You only need the options below when you share a
GPU with other work or run several solvers side by side.

Every example on this page uses this Lotka--Volterra system:

.. code-block:: python

   from cubie import Solver, create_ODE_system, default_memmgr

   LV = create_ODE_system(
       """
       dx = a*x - b*x*y
       dy = -c*y + d*x*y
       """,
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},
       states={"x": 0.5, "y": 0.3},
   )

Default Behaviour
-----------------

Between calls to :meth:`~cubie.batchsolving.solver.Solver.solve`, cubie
keeps a :class:`~cubie.batchsolving.solver.Solver`'s GPU buffers allocated
and reuses them for batches of the same size or smaller. When VRAM is tight
and you run another solver while an earlier solver is idle, cubie frees the
idle solver's completed device buffers and reallocates them the next time
you run that solver. When you finish with a solver, call
:meth:`~cubie.batchsolving.solver.Solver.close` (or use the solver in a
``with`` block) to free its GPU and host memory immediately.

When you pass your own GPU arrays in a loop with ``on_device=True``, you
can reuse the same device arrays across iterations with
``copy_to_device`` instead of allocating new arrays on every iteration.
If you allocate new Numba device arrays in a loop, Numba waits for all
work on the GPU whenever it frees an old array.

VRAM Limits
-----------

By default, cubie runs its memory manager in ``"passive"`` mode, where
it checks how much VRAM is free and splits a batch into chunks only when
the batch doesn't fit. If other processes share the GPU and you want to
cap the share of VRAM a solver may use, you can switch the shared memory
manager to ``"active"`` mode and set ``mem_proportion``:

.. code-block:: python

   default_memmgr.set_limit_mode("active")
   solver = Solver(LV, algorithm="ode45", mem_proportion=0.7)

When you call ``default_memmgr.set_limit_mode("active")``, cubie
enforces VRAM limits for every solver that uses ``default_memmgr``. In
``"active"`` mode, when you leave ``mem_proportion=None`` (the default),
cubie divides the remaining VRAM equally among every solver without a
``mem_proportion`` of its own.

Automatic Chunking
------------------

If your batch is too large to fit on the GPU at once, cubie splits it
into smaller chunks along the run axis automatically, runs them in
sequence, and combines the results into a single
:class:`~cubie.batchsolving.solveresult.SolveResult`. If the combined
host outputs are too large to fit comfortably in RAM, cubie stores them
in temporary files in the cache directory. You can call
:meth:`~cubie.batchsolving.solveresult.SolveResult.close` (or use the
result in a ``with`` block) to delete those files immediately.

Stream Groups
-------------

Cubie runs every solver in the same ``stream_group`` on a single CUDA
stream, so cubie executes their GPU work in order. By default, cubie
places every solver in the ``"solver"`` group. If you run independent
solvers that you want to overlap on the GPU, you can give them different
``stream_group`` names:

.. code-block:: python

   solver_a = Solver(LV, algorithm="ode45", stream_group="group_a")
   solver_b = Solver(LV, algorithm="ode45", stream_group="group_b")
