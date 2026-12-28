Driver interpolation
====================

.. module:: cubie.array_interpolator

In :mod:`cubie.array_interpolator`, cubie holds sampled forcing series and
builds device evaluators for time-varying drivers. You pass sampled forcing
data to a solver with :class:`DriverSamples`, and inspect fitted splines on
a solver through its :class:`ArrayInterpolator`.

.. autoclass:: DriverSamples
   :members:
   :show-inheritance:

.. autoclass:: ArrayInterpolator
   :members:
   :show-inheritance:
