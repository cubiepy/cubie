Caching and Recompilation
=========================

The first time you solve a system with a given configuration, cubie
generates Python code for your equations and compiles it into GPU code.
Cubie caches both on disk so later runs—including in new Python
sessions—skip compilation.

Where Cubie Stores Caches
-------------------------

Cubie writes generated system code into a ``generated/`` directory and
stores compiled GPU kernels inside ``CUDA_cache_<hash>/`` subdirectories
under each system folder.

To relocate every cache cubie writes at once, set the
``CUBIE_CACHE_DIR`` environment variable before starting Python, or call
:func:`cubie.cache_root.set_cache_root` at runtime (which takes
precedence over the environment variable):

.. code-block:: python

   from cubie.cache_root import set_cache_root

   set_cache_root("/data/cubie_caches")

When Recompilation Happens
--------------------------

Cubie recompiles the GPU code when any of the following change:

- The ODE or DAE equations.
- Which parameters are swept, or the value of any fixed parameter
  (cubie compiles fixed parameter values directly into the GPU code).
- Floating-point precision (``float32`` vs ``float64``).
- The integration algorithm or its settings.
- Output configuration (output types, saved or summarised variables, and
  whether outputs are saved regularly or only at the end).

Changing the values of swept parameters, initial values, ``duration``,
``settling_time`` or ``t0`` does **not** trigger recompilation.

Cache Settings
--------------

You can configure the compiled-kernel cache with keyword arguments on
:class:`~cubie.batchsolving.solver.Solver`,
:func:`~cubie.batchsolving.solver.solve_ivp`, or
:meth:`~cubie.batchsolving.solver.Solver.update`:

``cache_enabled=True`` (default)
   Load compiled kernels from the disk cache and save new ones to it.
   Set ``cache_enabled=False`` to compile without reading or writing the
   disk cache.

``cache_dir="path/to/dir"``
   Store compiled kernels in this directory instead of the default cache
   location.

``max_cache_entries=N``
   Keep at most ``N`` compiled kernels in each cache directory, removing
   the least recently used entry first. Set ``0`` to keep every kernel.
   If you leave this out, cubie reads ``CUBIE_MAX_CACHE_ENTRIES`` from
   the environment and defaults to ``0``.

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

   solver = qb.Solver(LV, algorithm="ode45", cache_dir="/tmp/cubie_cache")

Clearing Caches
---------------

You can clear both caches by deleting the ``generated/`` directory (or
your custom cache directory), which holds the generated source files and,
in its ``CUDA_cache_*`` subdirectories, the compiled kernels. If you want
to skip the kernel cache for a single solver without deleting files, pass
``cache_enabled=False``.
