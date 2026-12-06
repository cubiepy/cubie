User functions and derivatives
==============================

You can call your own functions inside your equations. When you build a
system, pass a ``user_functions`` dict whose keys are the names you call
in your equations and whose values are your functions. You can do this
with both Python-function and equation-string systems. If you give one
of your functions the same name as a built-in maths function such as
``exp``, cubie uses yours.

You can pass either a plain Python function or a CUDA device function.

Python functions
----------------

When you pass a plain Python function, cubie calls it once with symbolic
inputs and substitutes the resulting expression directly into your
equations. Because cubie turns that expression into GPU code alongside
the rest of your system, write the function using the same arithmetic
and maths operations that cubie accepts when you define a system (see
:doc:`systems`). If you need control flow such as ``if`` branches on the
argument values, write a CUDA device function instead (see
:ref:`device-functions`).

.. code-block:: python

   import numpy as np
   from cubie import create_ODE_system, solve_ivp

   def squared(x):
       return x ** 2

   system = create_ODE_system(
       "dx = -squared(x)",
       states={"x": 2.0},
       user_functions={"squared": squared},
   )

   result = solve_ivp(
       system,
       y0={"x": np.linspace(0.5, 2.0, 10000)},
       method="backwards_euler",
       duration=0.5,
       dt=0.01,
   )

Because cubie writes ``x ** 2`` straight into the equations, cubie can
differentiate it for an implicit algorithm such as ``backwards_euler``
without any help from you.

.. _device-functions:

CUDA device functions
---------------------

Write a CUDA device function with ``@cuda.jit(device=True)``, importing
``cuda`` from ``numba_cuda_mlir``, the CUDA backend that pip installs
with cubie. Cubie calls your device function directly from the GPU code.

.. code-block:: python

   import numpy as np
   from numba_cuda_mlir import cuda
   from cubie import create_ODE_system, solve_ivp

   @cuda.jit(device=True)
   def cubed(x):
       return x * x * x

   system = create_ODE_system(
       "dx = -cubed(x)",
       states={"x": 2.0},
       user_functions={"cubed": cubed},
   )

   result = solve_ivp(
       system,
       y0={"x": np.linspace(0.5, 2.0, 10000)},
       method="ode45",
       duration=0.5,
   )

Function derivatives
--------------------

When you pass a device function and solve with an implicit algorithm,
you also need to provide a derivative function for it. If you are
solving a DAE, you might also need higher-order derivatives if cubie
differentiates the algebraic equations during structural simplification.
If you leave out a derivative cubie needs, cubie raises an error and
names the orders you must provide.

Pass your derivatives in ``user_function_derivatives``, using the same
keys as ``user_functions``:

- Write each derivative as a CUDA device function too. Write the first
  derivative to accept your function's arguments followed by the 0-based
  index of the argument with respect to which cubie differentiates.
- For higher orders, pass a list of functions, lowest order first. Write
  each order-``n`` derivative to accept your function's arguments
  followed by ``n`` argument indices.
- Give each derivative function its own Python name, different from
  every user function and every other derivative, because cubie looks up
  each function by its ``__name__`` in the code it generates.

.. code-block:: python

   import numpy as np
   from numba_cuda_mlir import cuda
   from cubie import create_ODE_system, solve_ivp

   @cuda.jit(device=True)
   def cubed(x):
       return x * x * x

   @cuda.jit(device=True)
   def d_cubed(x, index):
       return 3.0 * x * x

   system = create_ODE_system(
       "dx = -cubed(x)",
       states={"x": 2.0},
       user_functions={"cubed": cubed},
       user_function_derivatives={"cubed": d_cubed},
   )

   result = solve_ivp(
       system,
       y0={"x": np.linspace(0.5, 2.0, 10000)},
       method="backwards_euler",
       duration=0.5,
       dt=0.01,
   )

For plain ODEs, cubie doesn't need derivatives with explicit algorithms
such as ``ode45``, so you only need ``user_function_derivatives`` when
you solve with an implicit algorithm or a DAE that requires
differentiation.
