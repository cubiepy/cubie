Tutorial 1: Your First Parameter Sweep
======================================

This tutorial walks from an ODE definition to a heatmap showing how
the system's behaviour varies across a grid of parameter values.  The
whole workflow is about 30 lines of code.

The example system is the Lotka--Volterra predator--prey model, in
which prey ``x`` grows and gets eaten while predators ``y`` eat and
die off.

Step 1: Define the system
-------------------------

You can pass either a plain Python function or a string of equations to
:func:`~cubie.odesystems.create_ODE_system`. The
function form will feel familiar if you have used
``scipy.integrate.solve_ivp``: your function takes time, a state
container, and a container of named parameters, and returns the
derivatives in state order. You can access states and parameters by
attribute (``y.x``), by name (``y["x"]``), or by index (``y[0]``):

.. code-block:: python

   import numpy as np
   from cubie import create_ODE_system, solve_ivp

   def lotka_volterra(t, y, p):
       dx = p.a * y.x - p.b * y.x * y.y
       dy = -p.c * y.y + p.d * y.x * y.y
       return [dx, dy]

   LV = create_ODE_system(
       lotka_volterra,
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},  # default values
       states={"x": 0.5, "y": 0.3},  # initial values
       name="LotkaVolterra",
   )

Cubie reads your function's source code to build the GPU kernel, so the
function needs to live somewhere Python can read it back: a script, a
module, or a notebook cell all work, while a string passed to ``exec``
or ``python -c`` does not.

You can write the same system as equation strings, which is handy when
the model already exists as equations on paper. Anything of the form
``dx = ...`` defines a state variable ``x``:

.. code-block:: python

   LV = create_ODE_system(
       """
       dx = a*x - b*x*y
       dy = -c*y + d*x*y
       """,
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},
       states={"x": 0.5, "y": 0.3},
       name="LotkaVolterra",
   )

You sort your symbols into roles with keyword arguments:

- ``states`` are the variables cubie integrates. The dict values are
  default initial conditions, which you can override per run with the
  ``y0`` argument of :func:`~cubie.batchsolving.solver.solve_ivp`. For
  the string form, cubie can infer the state names from the
  ``dx = ...`` left-hand sides. For the function form, you must pass
  ``states`` so cubie knows what the returned derivatives refer to.
- ``parameters`` are the non-state constants in the model. Alongside
  initial values, you can batch over them: cubie runs one integration
  per set of parameters and initial conditions. Cubie compiles every
  parameter that stays constant across a batch directly into the GPU
  code instead of loading it from memory, which speeds up large
  systems.
- If you leave a right-hand-side symbol undeclared, cubie treats it as
  a parameter with a default value of ``0.0`` and emits a warning
  naming it. Declaring every symbol explicitly keeps the warning noise
  down and catches typos early.

Step 2: Sweep two parameters
----------------------------

You pass an array for each parameter you want to sweep. With the default
``grid_type="combinatorial"``, cubie solves every combination. Here
that is 1000 x 1000 = 1,000,000 initial value problems, a batch size
that a GPU handles comfortably:

.. code-block:: python

   b_values = np.linspace(0.01, 0.05, 1000)
   d_values = np.linspace(0.005, 0.02, 1000)

   result = solve_ivp(
       LV,
       y0={"x": 0.5, "y": 0.3},
       parameters={"b": b_values, "d": d_values},
       method="ode45",
       duration=50.0,
       save_every=0.5,
   )

You can pass plain floats for initial values, and pass an array only
when you want to sweep an initial state as well. With ``method="ode45"``
you select the adaptive 5th-order Dormand--Prince pair, the same method
behind MATLAB's ``ode45`` and a good default for non-stiff problems.
With ``save_every=0.5``, cubie records a snapshot every half time-unit.
If your batch is too large to fit on the GPU at once, cubie splits it
into smaller chunks automatically and combines the outputs into a single
result.

Step 3: Look at the results
---------------------------

Cubie returns a :class:`~cubie.batchsolving.solveresult.SolveResult`
with a 3-D array indexed ``[time, variable, run]``:

.. code-block:: python

   trajectories = result.time_domain_array
   print(trajectories.shape)        # (101, 2, 1000000)
   print(result.time_domain_legend) # which variable is which index

   # Trajectory of prey (variable 0) in the first run:
   prey_run0 = trajectories[:, 0, 0]

Before trusting the numbers, check that every run integrated cleanly:

.. code-block:: python

   assert np.all(result.status_codes == 0), result.status_messages

Step 4: Map runs back to parameters
-----------------------------------

Cubie lays combinatorial runs out in C-order with swept parameters
sorted alphabetically, so ``d`` varies fastest. You can reshape the
results straight back into the 2-D parameter grid:

.. code-block:: python

   final_prey = trajectories[-1, 0, :]              # final x, per run
   final_prey_grid = final_prey.reshape(1000, 1000)  # rows: b, cols: d

Step 5: Plot
------------

.. code-block:: python

   import matplotlib.pyplot as plt

   fig, ax = plt.subplots()
   im = ax.imshow(
       final_prey_grid,
       origin="lower",
       extent=[d_values[0], d_values[-1], b_values[0], b_values[-1]],
       aspect="auto",
   )
   ax.set_xlabel("d (predator growth per prey eaten)")
   ax.set_ylabel("b (predation rate)")
   ax.set_title("Final prey population")
   fig.colorbar(im)
   fig.savefig("lv_sweep.png", dpi=150)

That is the whole workflow: define the system once, sweep it in a
single call, reshape, and plot.

Where to go next
----------------

- Sweep initial values too by passing arrays in ``y0`` exactly like
  parameters (:doc:`/user_guide/using_the_solver/inputs`).
- Record statistics (mean, peaks, ...) instead of full trajectories
  to save memory: :doc:`extracting_summaries`.
- :doc:`stiff_systems` covers implicit methods for systems that
  mix fast and slow dynamics.
