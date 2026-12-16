Coming from SciPy
=================

If you have a right-hand-side function written for
``scipy.integrate.solve_ivp``, cubie can usually run it unchanged. The main
differences are in how you pass the parameters and the time span, and in
what comes back.

Porting a loop of solves
------------------------

Cubie directly replaces a loop of ``solve_ivp`` calls. You pass all of the
input values to one solve call, and cubie solves every run in parallel on
the GPU. You can usually use the same function in both libraries. SciPy
passes the values in ``args=`` to your function's extra arguments in order.
Cubie passes them by matching each argument's name to a key in
``parameters=``.

.. code-block:: python
   :caption: SciPy

   import numpy as np
   from scipy.integrate import solve_ivp

   def van_der_pol(t, y, mu):
       return [y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]]

   mus = np.linspace(0.5, 4.0, 10000)
   t_eval = np.linspace(0.0, 20.0, 201)
   t = np.empty((201, 10000))
   y = np.empty((201, 2, 10000))
   for i in range(10000):
       sol = solve_ivp(
           van_der_pol,
           (0.0, 20.0),
           [1.0, 0.0],
           args=(mus[i],),
           method="RK45",
           t_eval=t_eval,
       )
       t[:, i] = sol.t
       y[:, :, i] = sol.y.T

.. code-block:: python
   :caption: cubie, with the same function

   from cubie import solve_ivp

   result = solve_ivp(
       van_der_pol,
       y0={"y1": 1.0, "y2": 0.0},
       parameters={"mu": mus},
       method="ode45",
       duration=20.0,
       save_every=0.1,
       output_types=["state", "time"],
   )
   t = result.time
   y = result.time_domain_array

Key changes:

- Parameters by name: you pass parameter values in a dict in
  ``parameters=``, keyed by your function's argument names, instead of in
  ``args=``. Cubie runs once for each value in the array.
- Named starting values: you pass ``y0`` as a dict with an entry for each
  state. Cubie sorts the state columns by name, so you can name the states
  ``y1`` and ``y2`` to keep SciPy's order.
- Time: instead of ``t_span``, you give the total integration time as
  ``duration``, and a start time as ``t0`` if it isn't 0. Instead of
  ``t_eval``, you give the time between saved points as ``save_every``.
  Without ``save_every``, cubie saves only the first and last points.
- Results: cubie returns every run's results in one array, inside a
  ``SolveResult``. You index the array by time first, then state, then run
  (see :doc:`/user_guide/using_the_solver/results`). You can add ``"time"``
  to ``output_types`` to record the time points.
- Grid expansion: if you supply arrays for several parameters or initial
  values, cubie runs every combination of the supplied values by default
  (see :doc:`/user_guide/using_the_solver/inputs` for the other options).

.. note::

   SciPy's default relative tolerance is 1e-3, and cubie's is 1e-6. Your
   results won't match unless you use the same tolerances. Even when the
   tolerances match, you'll see small differences from numerical precision
   (``float32`` vs ``float64``) and how GPUs and CPUs round floating-point
   arithmetic. If you compare each solution to a tighter-tolerance
   reference, you'll see that cubie's and SciPy's results are *equally
   accurate*.

What your function can contain
------------------------------

SciPy calls your function, so you can use anything Python allows in it.
Cubie reads your function and turns it into GPU code instead, so you can
only use arithmetic, maths functions such as ``np.sin`` or ``math.exp``,
``if``/``else``, and ``for`` loops over a fixed ``range(...)``. You can't
use:

- ``while`` loops or list comprehensions.
- NumPy array functions such as ``np.array`` or ``np.zeros``. Your
  function should return the derivatives as a list or a tuple.
- Variables defined outside your function. Instead, you add them as
  arguments and pass their values in ``parameters=``.
- Anything that isn't maths, such as printing or reading files.

Method names
------------

===================== ==============================================
SciPy ``method=``     cubie ``method=``
===================== ==============================================
``RK45``              ``"ode45"`` (also ``"rk45"``, ``"dopri54"``)
``RK23``              ``"ode23"`` (also ``"rk23"``)
``DOP853``            ``"dop853"``
``Radau``             ``"radau"``
``BDF``, ``LSODA``    no direct equivalent. Pick a stiff method from
                      :doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`
===================== ==============================================

See :doc:`/user_guide/algorithms_and_tuning/choosing_algorithms` for every method cubie offers.

Not supported
-------------

* Cubie has no equivalent of ``dense_output`` or event functions.
* Cubie saves solutions at a regular interval set by ``save_every``, not
  at arbitrary ``t_eval`` points.
