Drivers (Time-dependent functions)
==================================

When your rates of change depend directly on time, you can write ``t`` in
your equations and cubie evaluates it as the integration advances. You do
not need to add an extra clock state variable. When you can express a
forcing term in closed form, writing ``t`` directly is the cleanest way to
drive your system.

For example, consider a self-actuated atomic force microscopy cantilever
driven by a piezoelectric actuator under its base. You measure how much the
cantilever bends and feed a filtered copy of that signal back into a heater
on the cantilever so it bends in response. You can model and sweep that
system in cubie like this:

.. code-block:: python

    import numpy as np
    from cubie import solve_ivp

    cantilever = """
    reference = min(max(rhat*cos(omega_forcing*t), -clip), clip)
    control = min(max(a*h + b, -clip), clip)
    dx = v
    dv = -x - delta*v + alpha*T + pz_sign*reference
    dT = -beta*T + gamma*u**2
    du = omega_l*(control - u)
    dh = -omega_h*h + hpf_sign*v
    """

    result = solve_ivp(
        cantilever,
        y0={"x": 0.0, "v": 0.0, "T": 0.0, "u": 0.0, "h": 0.0},
        parameters={
            "alpha": 0.52,
            "beta": 0.0133,
            "gamma": 0.0624,
            "delta": 0.012,
            "omega_h": 1 / 114,
            "omega_l": 2.0,
            "pz_sign": 1.0,
            "hpf_sign": -1.0,
            "rhat": 0.01,
            "clip": 1.0,
            "omega_forcing": 1.0,
            "a": np.linspace(0.0, 4.0, 200),
            "b": np.linspace(-1.0, 1.0, 200),
        },
        method="ode45",
        duration=500.0,
    )

Here ``x`` and ``v`` are the cantilever's deflection and velocity, ``T`` is
the heater's temperature, ``u`` is the filtered control signal sent to the
heater, and ``h`` is a high-pass-filtered copy of the deflection fed back to
the controller. Both the piezo reference and the control signal are clipped
to ``±clip`` to match the hardware. By supplying 200 values each for the
controller gain ``a`` and offset ``b``, you ask cubie to solve all 40,000
combinations in one batch.

You write ``t`` in your equations just as you would in maths, and cubie
evaluates it at every step. This gives you a simple way to parameterise a
forcing term and sweep how your system responds to it.

Measured and Arbitrary Signals
------------------------------

When you cannot write your forcing term in closed form—for example, when you
want to drive a model with measured data or a random signal—you can pass
sampled arrays instead. Cubie fits a spline to your samples and interpolates
between them at any time point, so you can use adaptive-step methods and
store only as many samples as you need to capture a smooth signal:

.. code-block:: python

    import numpy as np
    from cubie import DriverSamples, solve_ivp

    t_samples = np.linspace(0.0, 1.0, 1000)
    signal = np.sin(2 * np.pi * 5 * t_samples) * np.exp(-t_samples)
    drive = DriverSamples({"drive_signal": signal}, time=t_samples)

    def driven(t, y, p, d):
        return [-p.k * y.x + p.amplitude * d.drive_signal]

    result = solve_ivp(
        driven,
        y0={"x": 0.0},
        parameters={"k": 1.0, "amplitude": np.linspace(0.1, 2.0, 10000)},
        drivers=drive,
        method="ode45",
        duration=1.0,
    )

Read your driver by name from the argument after the parameters, here ``d``.
Keep the parameter argument ``p`` in your function even if your system has
no parameters. Then pass your samples as ``drivers=`` when you solve. If you
build the system yourself with ``create_ODE_system``, list the driver names
there as well with ``drivers=["drive_signal"]``.

You package sampled forcing data in a
:class:`~cubie.array_interpolator.DriverSamples` object. Pass a ``dict``
mapping each driver name to its sampled array, together with either a sample
time vector (``time``) or a start time and sample spacing (``t0`` and
``driver_sample_period``).

Interpolation Options
---------------------

You can control how cubie interpolates between your samples with three
solver settings:

**order** (default ``3``)
   Polynomial degree of the spline cubie fits over each sample segment. The
   default cubic spline is smooth enough for most signals.

**wrap** (default ``True``)
   How cubie evaluates the driver outside the sampled time range. With
   ``wrap=True``, cubie repeats the signal periodically, which works well
   for periodic forcing. With ``wrap=False`` and the default ``"clamped"``
   boundary condition, cubie adds a smooth spline segment one sample
   period before the first sample and after the last sample, and returns
   zero beyond those ramps so the forcing does not jump discontinuously.
   With any other boundary condition, cubie returns zero immediately
   outside the sampled range.

**boundary_condition**
   End-point condition for the spline fit: one of ``"natural"``,
   ``"periodic"``, ``"clamped"``, or ``"not-a-knot"`` (matching SciPy's
   ``CubicSpline`` conventions). If you don't set it, cubie picks
   ``"periodic"`` when ``wrap=True`` and ``"clamped"`` when ``wrap=False``.
   Cubie requires ``wrap=True`` and matching first and last samples for
   a ``"periodic"`` spline. When your first and last samples differ, set
   ``wrap=False`` or pass a different ``boundary_condition``.

You can pass these settings to ``solve_ivp`` alongside ``drivers=``. Here
you reuse ``driven`` and ``drive`` from the example above and run past the
end of the samples with wrapping turned off:

.. code-block:: python

    result = solve_ivp(
        driven,
        y0={"x": 0.0},
        parameters={"k": 1.0, "amplitude": np.linspace(0.1, 2.0, 10000)},
        drivers=drive,
        order=3,
        wrap=False,
        method="ode45",
        duration=2.0,
    )

If you have Matplotlib installed and want to inspect the fitted spline
against your samples before solving, build the system with
:func:`~cubie.odesystems.create_ODE_system`, construct a
:class:`~cubie.batchsolving.solver.Solver` with your drivers, and call
:meth:`solver.driver_interpolator.plot_interpolated(eval_times) <cubie.array_interpolator.ArrayInterpolator.plot_interpolated>`
with a 1-D array of query times.
