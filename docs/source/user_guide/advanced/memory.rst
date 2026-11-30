GPU Memory Management
=====================

CuBIE manages GPU memory (VRAM) automatically, but understanding the
available options lets you run larger batches and avoid out-of-memory
errors.

Default Behaviour
-----------------

A solver keeps its device and pinned host buffers between calls to
:meth:`~cubie.batchsolving.solver.Solver.solve`. A batch of the same
size or smaller reuses them; a larger batch replaces them. Closing the
solver returns its memory to the device and the operating system.

When you pass device arrays and ``on_device=True`` in a loop, write
each batch into the same arrays with ``copy_to_device`` rather than
allocating new ones: freeing a Numba device array waits for all work
on the GPU.

VRAM Limits
-----------

Cubie estimates the available VRAM and sizes the batch accordingly. You
can set the share of VRAM a solver may use with ``mem_proportion``.
Because ``cubie.default_memmgr`` runs in ``"passive"`` mode by default
(computing limits without enforcing them), call
``default_memmgr.set_limit_mode("active")`` when you want cubie to
enforce ``mem_proportion`` across every solver sharing the default
memory manager:

.. code-block:: python

   import cubie as qb

   qb.default_memmgr.set_limit_mode("active")

   system = qb.create_ODE_system(
       "dx = -k * x",
       states={"x": 1.0},
       parameters={"k": 0.5},
   )
   solver = qb.Solver(system, mem_proportion=0.7)

If other processes share the GPU, you can choose a lower proportion.

Automatic Chunking
------------------

When a batch is too large to fit in VRAM in one go, cubie automatically
splits it into *chunks* and processes them sequentially. You always get
a single :class:`~cubie.batchsolving.solveresult.SolveResult` back.

Stream Groups
-------------

Cubie runs a solver's launches and memory transfers on the CUDA stream
assigned to its ``stream_group`` (default ``"solver"``). When two
solvers share a ``stream_group``, cubie runs their GPU work in order on
that stream; if you want two solvers to overlap their GPU work, you can
give them different ``stream_group`` names when you create them.
