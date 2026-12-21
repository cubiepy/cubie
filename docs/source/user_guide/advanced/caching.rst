Caching and Recompilation
=========================

The first time you solve a system with a given configuration, cubie
generates Python code for your equations and compiles it into GPU code.
Cubie caches both on disk so it can skip compilation on later solves,
even in a new Python session.

Where Cubie Stores Caches
-------------------------

Cubie writes generated system code into a ``generated/`` directory and
stores compiled GPU kernels inside ``CUDA_cache_<hash>/`` subdirectories
under each system folder.

To relocate every cache cubie writes at once, set the
``CUBIE_CACHE_DIR`` environment variable before starting Python, or call
:func:`cubie.cache_root.set_cache_root` at runtime. If you call
``set_cache_root``, cubie uses that directory instead of
``CUBIE_CACHE_DIR``:

.. code-block:: python

   from cubie.cache_root import set_cache_root

   set_cache_root("/data/cubie_caches")

When Recompilation Happens
--------------------------

Cubie recompiles the GPU code when you change any of the following:

- The ODE or DAE equations.
- Which parameters are swept, or the value of any fixed parameter
  (cubie compiles fixed parameter values directly into the GPU code).
- Floating-point precision (``float32`` vs ``float64``).
- The integration algorithm or its settings.
- Output configuration (output types, saved or summarised variables, and
  whether cubie saves outputs regularly or only at the end).

When you change the values of swept parameters, initial values,
``duration``, ``settling_time`` or ``t0``, cubie reuses the compiled GPU
code without recompiling.

Cache Settings
--------------

You can configure the compiled-kernel cache with keyword arguments on
:class:`~cubie.batchsolving.solver.Solver`,
:func:`~cubie.batchsolving.solver.solve_ivp`, or
:meth:`~cubie.batchsolving.solver.Solver.update`:

``cache_enabled=True`` (default)
   By default, cubie loads compiled kernels from the disk cache and
   saves new kernels there. When you set ``cache_enabled=False``, cubie
   compiles the solver without reading or writing the disk cache.

``cache_dir="path/to/dir"``
   When you set ``cache_dir``, cubie stores compiled kernels in that
   directory instead of the default cache location.

``max_cache_entries=N``
   When you set ``max_cache_entries``, cubie keeps at most ``N``
   compiled kernels in each cache directory and removes the least
   recently used entry when the cache is full. When you pass ``0`` (the
   default when ``CUBIE_MAX_CACHE_ENTRIES`` is unset), cubie keeps every
   kernel.

.. code-block:: python

   from cubie import Solver, create_ODE_system

   LV = create_ODE_system(
       """
       dx = a*x - b*x*y
       dy = -c*y + d*x*y
       """,
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},
       states={"x": 0.5, "y": 0.3},
   )

   solver = Solver(LV, algorithm="ode45", cache_dir="./cubie_cache")

Clearing Caches
---------------

You can clear both caches by deleting the ``generated/`` directory (or
your custom cache directory), where cubie stores both the generated
source files and the ``CUDA_cache_*`` kernel subdirectories. If you want
cubie to skip the kernel cache for a single solver without deleting
files, pass ``cache_enabled=False``.
