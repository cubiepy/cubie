GPU Memory Management
=====================

Cubie manages GPU memory (VRAM) automatically, so you rarely need to
configure it yourself. These options help when you share a GPU with
other work or run several solvers side by side.

Default Behaviour
-----------------

A :class:`~cubie.Solver` keeps its GPU buffers between calls to
:meth:`~cubie.batchsolving.solver.Solver.solve` and reuses them for
batches of the same size or smaller. When you finish with a solver, call
:meth:`~cubie.batchsolving.solver.Solver.close` (or use the solver in a
``with`` block) to return its GPU and host memory immediately.

When you pass device arrays with ``on_device=True`` in a loop, write
each new batch into the same device arrays with ``copy_to_device``
rather than allocating fresh arrays each iteration, because freeing a
Numba device array waits for all work on the GPU.

VRAM Limits
-----------

By default, cubie runs its memory manager in ``"passive"`` mode: it
checks how much VRAM is free and chunks a batch only when it doesn't fit.
If other processes share the GPU and you want to cap the share of VRAM
a solver may use, switch the shared memory manager to ``"active"`` mode
and set ``mem_proportion``:

.. code-block:: python

   import cubie as qb

   LV = qb.create_ODE_system(
       """
       dx = a*x - b*x*y
       dy = -c*y + d*x*y
       """,
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},
       states={"x": 0.5, "y": 0.3},
   )

   qb.default_memmgr.set_limit_mode("active")
   solver = qb.Solver(LV, algorithm="ode45", mem_proportion=0.7)

Calling ``qb.default_memmgr.set_limit_mode("active")`` affects every
solver registered with ``default_memmgr``. In ``"active"`` mode, when
you leave ``mem_proportion=None`` (the default), cubie divides the
remaining VRAM equally among every solver that doesn't set its own
proportion. If another solver needs VRAM while an older solver is idle,
cubie frees the idle solver's completed device buffers and reallocates
them the next time that solver runs.

Automatic Chunking
------------------

If your batch is too large to fit on the GPU at once, cubie splits it
into smaller chunks along the run axis automatically, runs them in
sequence, and combines the results into a single
:class:`~cubie.batchsolving.solveresult.SolveResult`. If the combined
host outputs are too large to fit comfortably in RAM, cubie backs them
with temporary files in the cache directory; call
:meth:`~cubie.batchsolving.solveresult.SolveResult.close` (or use the
result in a ``with`` block) when you want to release those files
immediately.

Stream Groups
-------------

Cubie runs every solver in the same ``stream_group`` on a single CUDA
stream, so their GPU work executes in order. By default, cubie places
every solver in the ``"solver"`` group. If you run independent solvers
that you want to overlap on the GPU, give them different
``stream_group`` names:

.. code-block:: python

   solver_a = qb.Solver(LV, algorithm="ode45", stream_group="group_a")
   solver_b = qb.Solver(LV, algorithm="ode45", stream_group="group_b")
