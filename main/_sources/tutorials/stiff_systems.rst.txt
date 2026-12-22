Tutorial 3: Stiff Systems, Implicit Methods, and Drivers
========================================================

A *stiff* system mixes fast and slow dynamics. The difficulty is about
stability rather than accuracy. If you use an explicit method, you have
to keep the step size small enough for the fastest timescale even after
that fast component has decayed, because larger steps become unstable.
With an implicit method, cubie stays stable at large steps and chooses
the step size for the accuracy you asked for instead. In this tutorial,
you solve a stiff oscillator with an implicit method, inspect and fix a
failed solve, and add a forcing signal.

Step 1: A stiff test problem
----------------------------

You can build a classic stiff benchmark with the Van der Pol oscillator
at large damping ``mu``, where the trajectory moves slowly along one
branch and then switches almost instantaneously:

.. code-block:: python

   import numpy as np
   from cubie import DriverSamples, create_ODE_system, solve_ivp

   vdp = create_ODE_system(
       """
       dx = v
       dv = mu * (1 - x*x) * v - x
       """,
       parameters={"mu": 50.0},
       states={"x": 2.0, "v": 0.0},
       name="VanDerPol",
   )

Step 2: Solve with an implicit method
-------------------------------------

You select a stiff solver through the same ``method`` keyword as any
other algorithm. When you pass ``method="radau"``, cubie uses fifth-order
Radau IIA, a fully implicit method that handles the stiffest problems
you are likely to meet:

.. code-block:: python

   result = solve_ivp(
       vdp,
       y0={"x": 2.0, "v": 0.0},
       parameters={"mu": np.linspace(20.0, 80.0, 16)},
       method="radau",
       duration=20.0,
       save_every=0.05,
       rtol=1e-5,
       atol=1e-8,
   )
   assert np.all(result.status_codes == 0), result.status_messages

Cubie derives the Jacobian symbolically from your equations, so you do
not need to supply one.

Radau IIA is cubie's heaviest stiff solver, because cubie solves a
coupled nonlinear system on every step. For mildly stiff problems, you
can often run faster with a linearly implicit Rosenbrock-W method (pass
``method="rosenbrock"`` so cubie solves linear stage systems without
Newton iteration), ``"crank_nicolson"`` or a DIRK method (see
:doc:`/user_guide/algorithms_and_tuning/choosing_algorithms`).

Step 3: When the solver gives up
--------------------------------

With an adaptive controller, cubie shrinks the step size until the local
error estimate meets your tolerances. If cubie cannot meet your
tolerances at any allowed step size, it hits the ``dt_min`` floor and
stops the run early with the ``STEP_TOO_SMALL`` status. You can provoke
this by setting a ``dt_min`` floor too large to resolve the sharp
switching spikes:

.. code-block:: python

   result = solve_ivp(
       vdp,
       y0={"x": 2.0, "v": 0.0},
       parameters={"mu": np.linspace(20.0, 80.0, 16)},
       method="radau",
       duration=20.0,
       save_every=0.05,
       rtol=1e-5,
       atol=1e-8,
       dt_min=5e-2,
   )
   print(result.status_codes.max())  # nonzero: runs bailed out
   print(result.status_messages[0])  # decoded flags for run 0

Because cubie stores status codes as bit flags, it can report several
conditions for a failing run (for example, a Newton failure together
with the ``STEP_TOO_SMALL`` exit it caused). Look for ``STEP_TOO_SMALL``
in ``result.status_messages``.

You have two levers to fix a ``STEP_TOO_SMALL`` exit:

1. Loosen ``atol`` and ``rtol`` to values that fit your problem and
   chosen precision. If your states span different magnitude scales,
   pass a vector-valued ``atol`` with one entry per state
   (``atol=np.array([1e-6, 1e-2])``) rather than tightening every state
   to suit the smallest state.
2. Lower ``dt_min`` when your system genuinely needs smaller steps, for
   example to resolve a sharp spike at high ``mu``.

Cubie reports failures per run in ``result.status_codes`` and decodes
them in ``result.status_messages``. When only the stiffest runs in a
batch fail, you can read those messages to see which parameter values
need attention.

Step 4: Add a forcing signal (driver)
-------------------------------------

In many models you need a time-dependent forcing signal, which cubie
calls a *driver*. Here you drive the oscillator with a sampled signal,
as if replaying a measurement. You package the sampled values in a
:class:`~cubie.array_interpolator.DriverSamples` object, passing a dict
keyed by driver name together with the matching sample timestamps in
``time``:

.. code-block:: python

   forced = create_ODE_system(
       """
       dx = v
       dv = mu * (1 - x*x) * v - x + forcing
       """,
       parameters={"mu": 50.0},
       states={"x": 2.0, "v": 0.0},
       drivers=["forcing"],
       name="ForcedVanDerPol",
   )

   t_samples = np.linspace(0.0, 20.0, 400)
   signal = 5.0 * np.sin(2.0 * np.pi * 0.25 * t_samples)
   forcing = DriverSamples({"forcing": signal}, time=t_samples)

   result = solve_ivp(
       forced,
       y0={"x": 2.0, "v": 0.0},
       parameters={"mu": np.linspace(20.0, 80.0, 16)},
       drivers=forcing,
       method="rosenbrock",
       duration=20.0,
       save_every=0.05,
       rtol=1e-5,
       atol=1e-8,
   )
   assert np.all(result.status_codes == 0), result.status_messages

Here you use a linearly implicit Rosenbrock-W method, which is often
faster on moderately stiff problems, together with explicit tolerances.
Stating your tolerances explicitly is a good habit because you always
know what accuracy you asked for when diagnosing a failed solve.

Cubie fits a cubic spline through your samples so it can evaluate the
forcing at any intermediate time during an adaptive step, not only at
your sample times. You can configure polynomial order, periodic wrapping and boundary
conditions. See :doc:`/user_guide/defining_systems/drivers`.

If your forcing has a closed-form expression, you can write it directly
into the equations using the time symbol ``t``, and cubie substitutes
the current simulation time as it integrates. When you write the forcing
in the equations, you need no driver arrays and introduce no
interpolation error:

.. code-block:: python

   driven = create_ODE_system(
       """
       dx = v
       dv = mu * (1 - x*x) * v - x + amp * sin(omega * t)
       """,
       parameters={"mu": 50.0, "amp": 5.0, "omega": 2.0 * np.pi * 0.25},
       states={"x": 2.0, "v": 0.0},
       name="SineDrivenVanDerPol",
   )

Use sampled drivers for signals that only exist as data, such as
recorded measurements or stochastic inputs.

Recap
-----

- Pass ``method="radau"`` to solve a very stiff system. Try
  ``method="rosenbrock"`` or a DIRK method if you want a faster solve on
  a mildly stiff problem.
- When runs fail with ``STEP_TOO_SMALL``, loosen ``atol`` and ``rtol``
  (or pass a per-state ``atol`` vector), or lower ``dt_min`` if the
  dynamics genuinely require smaller steps.
- Pass sampled forcing data in a ``DriverSamples`` object as a dict of
  ``driver_name: samples`` pairs with either a ``time`` array or ``t0``
  and ``driver_sample_period``. When you can write your forcing as a
  function of time, include ``t`` directly in your equations and cubie
  will evaluate it directly.
