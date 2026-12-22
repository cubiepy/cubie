Batch Inputs
============

Each run is defined by the initial values of its states and its parameter
values. You can provide these in several ways. Every example on this page
uses the Lotka--Volterra system defined here:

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
       name="LotkaVolterra",
   )

.. _parameter-inputs:

Input formats
-------------

Dicts
~~~~~

The simplest way to give cubie your values is a dict for each input,
keyed by name:

.. code-block:: python

   solver = Solver(LV, algorithm="ode45")
   result = solver.solve(
       initial_values={"x": np.linspace(0.1, 2.0, 100)},
       parameters={"a": 0.2, "b": np.linspace(0.01, 0.05, 100)},
       duration=100.0,
   )

You can give a single value for anything that stays the same across
every run, and a list or array of values for anything you want to vary. If you already
gave a default value when you created the system and don't want to change
it, you can leave it out, like ``y`` above. If you want to start every
trajectory from the system's defaults, you can omit ``initial_values`` or
``parameters`` completely. If you didn't set defaults when you built the
system, you can set them afterwards with
``LV.set_default_parameters({"a": 0.2})`` for parameters and
``LV.set_initial_values({"y": 0.3})`` for states.

When you pass a single value for a parameter or initial state that
differs from the default, cubie uses it for that solve only and leaves
the system's default unchanged.

Arrays
~~~~~~

If you want to skip the overhead of building grids from dicts or are
generating values programmatically, you can pass NumPy arrays instead.
You lay out each array with shape ``(n_variables, n_runs)`` and its rows
in alphabetical order by variable name. If you build the array with
``dtype=solver.precision``, cubie uses it without converting its data
type first.

.. note::

   Cubie sorts states and parameters alphabetically by name rather than
   keeping the order you declared them in, so variable indexing stays
   predictable when you tear a DAE or save a subset of variables.

When you pass a dict, cubie compiles every non-varying parameter directly
into the GPU code so the solve runs faster. Under the default
``fix_constant_parameters=True``, cubie does the same for a full-height
parameter array by checking whether any row holds a single repeated
value. Scanning rows takes a little time on the host, and cubie
recompiles the GPU code when a constant value changes. You have two
alternatives:

- You can pass ``fix_constant_parameters=False``. Cubie then treats every
  parameter as swept and skips the scan. Because cubie loads every
  parameter from GPU memory during the solve, it fits fewer runs on the
  GPU at once and runs slightly slower, but avoids recompiling when a
  single constant value changes between batches.
- You can tell the solver which parameters vary with
  ``solver.set_swept_parameters(names)``, where ``names`` is a sequence
  of parameter names. Afterwards, you can pass a smaller array with rows
  for those parameters only, in alphabetical order by name. Cubie
  compiles the remaining parameters at their defaults and skips scanning
  your array. This is especially handy for large models with hundreds of
  parameters when you are only sweeping a couple of them. When you sweep
  a single parameter, you can pass its values as a 1D array:

.. code-block:: python

   inits = np.array(
       [np.linspace(0.1, 2.0, 10000), np.full(10000, 0.3)], dtype=np.float32
   )
   solver.set_swept_parameters(["b"])
   result = solver.solve(
       inits,
       np.linspace(0.01, 0.05, 10000, dtype=np.float32),
       duration=100.0,
   )

You can also pre-build input arrays from dicts with
:meth:`~cubie.batchsolving.solver.Solver.prepare_grid_arrays` so cubie
doesn't rebuild the grid on every solve. Cubie sets the swept parameters
to the keys in your dict and gives each parameter a row. If you give a
parameter a single value, cubie fills its entire row with that value. To
compile a value into the code instead, set it as the parameter's default
and leave it out of the dict:

.. code-block:: python

   LV.set_default_parameters({"a": 0.2})
   inits, params = solver.prepare_grid_arrays(
       {"x": np.linspace(0.1, 2.0, 100), "y": 0.3},
       {"b": np.linspace(0.01, 0.05, 100)},
   )
   result = solver.solve(inits, params, duration=100.0)

Device arrays
~~~~~~~~~~~~~

If you are already working on the GPU and want to skip copying inputs
from host memory, you can pass GPU arrays (Numba or CuPy device arrays)
directly. You give them the same ``(n_variables, n_runs)`` layout as host
arrays and match ``solver.precision``. Your batch must fit on the GPU in
one chunk when you pass device inputs. You can pair device inputs with
``on_device=True`` to keep an entire solve and post-processing pipeline
on the GPU (see :doc:`results`):

.. code-block:: python

   from numba_cuda_mlir import cuda

   d_inits = cuda.to_device(inits)
   d_params = cuda.to_device(params)
   result = solver.solve(d_inits, d_params, duration=100.0, on_device=True)
   result.stream.synchronize()

Combining values into runs
--------------------------

When you pass arrays of values in dicts, cubie builds the batch of runs
in one of two ways, controlled by ``grid_type``. When you pass NumPy
arrays directly instead of dicts, cubie always pairs their columns run
for run regardless of ``grid_type``, and repeats a single-column array
across every run.

Combinatorial grids
~~~~~~~~~~~~~~~~~~~

With ``grid_type="combinatorial"``, the default, cubie solves every
combination of the values you supply:

.. code-block:: python

   result = solve_ivp(
       LV,
       parameters={
           "b": np.linspace(0.01, 0.05, 500),
           "d": np.linspace(0.005, 0.02, 400),
       },
       method="ode45",
       duration=100.0,
   )

Here cubie creates a run for every ``b`` value paired with every ``d``
value: :math:`500 \times 400 = 200{,}000` runs in total.

Verbatim grids
~~~~~~~~~~~~~~

With ``grid_type="verbatim"``, cubie pairs your values run by run, so
every swept array must have the same length:

.. code-block:: python

   rng = np.random.default_rng()
   b_values = rng.uniform(0.01, 0.05, 10000)
   d_values = rng.uniform(0.005, 0.02, 10000)

   result = Solver(LV, algorithm="ode45").solve(
       parameters={"b": b_values, "d": d_values},
       duration=100.0,
       grid_type="verbatim",
   )

This creates 10,000 runs, one for each same-index pair of ``b`` and ``d``
values.

Example: heatmap from a two-parameter sweep
-------------------------------------------

Because cubie lays combinatorial runs out in C order—with swept
parameters sorted alphabetically so ``d`` varies fastest—you can reshape
the results of the combinatorial sweep above straight back into a 2D
grid:

.. code-block:: python

   import matplotlib.pyplot as plt

   result = solve_ivp(
       LV,
       parameters={
           "b": np.linspace(0.01, 0.05, 500),
           "d": np.linspace(0.005, 0.02, 400),
       },
       method="ode45",
       duration=100.0,
   )
   final_x_grid = result.time_domain_array[-1, 0, :].reshape(500, 400)

   fig, ax = plt.subplots()
   ax.imshow(
       final_x_grid,
       origin="lower",
       extent=[0.005, 0.02, 0.01, 0.05],
       aspect="auto",
   )
   ax.set_xlabel("d")
   ax.set_ylabel("b")
   ax.set_title("Final prey population")
   plt.show()
