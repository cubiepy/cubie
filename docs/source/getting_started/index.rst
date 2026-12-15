Getting Started with Cubie
==========================

Cubie is a GPU-accelerated numerical integration engine with a wide range of
integration algorithms. You can run cubie on Windows and Linux with an NVIDIA
GPU, and its interface closely follows SciPy and MATLAB. If you want fine
control, you can tune algorithm details or supply your own Butcher tableau.
Otherwise, you give cubie a system and starting values and watch it finish a
full night's batch of solves in seconds.

Installation
------------

Install cubie with pip:

.. code-block:: bash

   pip install cubie[cuda13]

With the ``[cuda13]`` extra, pip installs a CUDA 13 toolkit along with cubie.
If you already have a CUDA toolkit installed, leave the extra out and run
``pip install cubie``. Use ``cubie[cuda12]`` instead to install a CUDA 12
toolkit.

Basic Usage
-----------

To use cubie, you:

1. Define a system of ODEs.
2. Solve it from starting states and parameters.

.. code-block:: python
   :caption: Defining and solving a system of ODEs.

   import numpy as np
   from cubie import solve_ivp

   def lotka_volterra(t, y, p):
       dx = p.a * y.x - p.b * y.x * y.y
       dy = -p.c * y.y + p.d * y.x * y.y
       return [dx, dy]

   result = solve_ivp(
       lotka_volterra,
       y0={"x": np.linspace(1.0, 50.0, 100), "y": np.linspace(1.0, 50.0, 100)},
       parameters={"a": 0.1, "b": 0.02, "c": 0.3, "d": 0.01},
       method="ode45",
       duration=100.0,
   )

Here cubie solves 10,000 initial value problems of the Lotka-Volterra
equations, one for every combination of the 100 starting values of ``x`` and
the 100 starting values of ``y``.

Coming from another ecosystem? See
:doc:`Coming from SciPy <coming_from_scipy>` and
:doc:`Coming from MATLAB <coming_from_matlab>` for direct,
line-by-line ports.

.. toctree::
   :hidden:

   coming_from_scipy
   coming_from_matlab
