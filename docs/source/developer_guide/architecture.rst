Architecture Overview
=====================

Here you'll find cubie's internal design patterns so you can add new
algorithms, metrics, or other components cleanly.

Component Ownership Tree
------------------------

When you construct a :class:`~cubie.batchsolving.solver.Solver`, cubie
builds the following ownership hierarchy::

   Solver
   ├── SystemInterface
   ├── BatchInputHandler
   └── BatchSolverKernel  (CUDAFactory)
       ├── ArrayInterpolator  (CUDAFactory)
       ├── InputArrays / OutputArrays
       └── SingleIntegratorRun  (CUDAFactory)
           ├── IVPLoop  (CUDAFactory)
           ├── OutputFunctions  (CUDAFactory)
           ├── Algorithm step (e.g. ERKStep, FIRKStep)  (CUDAFactory)
           ├── Controller (I, PI, PID, Gustafsson, fixed)  (CUDAFactory)
           ├── DAEInitialiser  (CUDAFactory)
           └── StartingStepEstimator  (CUDAFactory)

You interact with cubie through :class:`~cubie.batchsolving.solver.Solver`,
where cubie resolves your settings, builds input grids, and returns results.
Every CUDA-generating component underneath subclasses
:class:`~cubie.CUDAFactory.CUDAFactory`.

The CUDAFactory Lifecycle
-------------------------

When you implement a CUDA-generating component, follow this four-step
lifecycle:

1. **Configuration.** Define a frozen ``attrs`` config class (subclassing
   ``CUDAFactoryConfig``) that holds compile-time settings, and register it
   with ``setup_compile_settings()``.

2. **Build.** Override ``build()`` to generate and return the compiled
   device functions inside a ``CUDADispatcherCache`` subclass.

3. **Cache.** Read compiled functions through cached properties (such as
   ``device_function`` or ``kernel``) rather than calling ``build()``
   yourself. Cubie caches the build result automatically.

4. **Invalidation.** When you call ``update_compile_settings()`` with
   changed values, cubie invalidates the cache so the next property
   access rebuilds it.

.. important::

   Never call ``build()`` directly. Always access compiled functions
   through cached properties (such as ``device_function``), so cubie
   handles caching for you.

Config Hashing and Change Detection
-----------------------------------

Cubie hashes compile-critical config fields into a hex digest
(``values_hash``) and compares post-conversion field values to detect
changes. When you call ``update()`` or ``update_compile_settings()`` on
a factory, cubie returns the names of recognised fields and invalidates
the build cache whenever any field changes, including ``eq=False``
device-function slots that cubie excludes from ``values_hash``.

``MultipleInstanceCUDAFactory``
-------------------------------

When a component appears more than once in the tree (for example,
several linear solvers inside one step), subclass
``MultipleInstanceCUDAFactory`` so cubie gives each instance a distinct
prefix and keeps its buffers and settings separate.

Attrs Conventions
-----------------

- Store float attributes with an underscore prefix (for example,
  ``_atol``) and expose them through a property that casts to
  ``self.precision``.
- Use the public name (no underscore) in ``__init__`` signatures.
- Use validators from ``cubie._utils`` so fields accept both Python
  floats and NumPy scalar dtypes.
- Never add ``alias`` to underscored fields.
