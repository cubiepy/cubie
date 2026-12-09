Step control
============

``cubie.integrators.step_control``
----------------------------------

.. currentmodule:: cubie.integrators.step_control

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   step_control/get_controller
   step_control/base_step_controller
   step_control/controller_cache
   step_control/base_adaptive_step_controller
   step_control/fixed_step_controller
   step_control/adaptive_i_controller
   step_control/adaptive_pi_controller
   step_control/adaptive_pid_controller
   step_control/gustafsson_controller
   step_control/base_step_controller_config
   step_control/adaptive_step_control_config
   step_control/fixed_step_control_config
   step_control/i_step_control_config
   step_control/pi_step_control_config
   step_control/pid_step_control_config
   step_control/gustafsson_step_control_config
   step_control/filter_and_gain_helpers

In :mod:`cubie.integrators.step_control`, cubie builds the CUDA device
functions that decide whether to accept each integration step and choose
the next step size. You normally select a controller through the
``step_controller`` option on :class:`~cubie.batchsolving.solver.Solver`
or :func:`~cubie.batchsolving.solver.solve_ivp` (see
:ref:`choosing-a-controller` and
:doc:`/user_guide/using_the_solver/configuration`).

Cubie provides fixed-step control alongside four adaptive controllers:
integral (``"i"``), proportional--integral (``"pi"``),
proportional--integral--derivative (``"pid"``) and Gustafsson predictive
control (``"gustafsson"``).

Controller interfaces
---------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`get_controller <step_control/get_controller>`
     - Factory function for building a step controller from settings.
   * - :doc:`BaseStepController <step_control/base_step_controller>`
     - Abstract base class shared by all step controllers.
   * - :doc:`ControllerCache <step_control/controller_cache>`
     - Container holding a compiled controller device function and its
       settings.
   * - :doc:`BaseAdaptiveStepController <step_control/base_adaptive_step_controller>`
     - Abstract base class for adaptive step controllers.
   * - :doc:`FixedStepController <step_control/fixed_step_controller>`
     - Fixed-step controller for integrating at a constant step size.
   * - :doc:`AdaptiveIController <step_control/adaptive_i_controller>`
     - Integral adaptive step controller.
   * - :doc:`AdaptivePIController <step_control/adaptive_pi_controller>`
     - Proportional--integral adaptive step controller.
   * - :doc:`AdaptivePIDController <step_control/adaptive_pid_controller>`
     - Proportional--integral--derivative adaptive step controller.
   * - :doc:`GustafssonController <step_control/gustafsson_controller>`
     - Gustafsson predictive adaptive step controller.

Configuration objects
---------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Page
     - Description
   * - :doc:`BaseStepControllerConfig <step_control/base_step_controller_config>`
     - Base configuration shared by all step controllers.
   * - :doc:`AdaptiveStepControlConfig <step_control/adaptive_step_control_config>`
     - Shared configuration for adaptive controllers.
   * - :doc:`FixedStepControlConfig <step_control/fixed_step_control_config>`
     - Configuration for fixed-step control.
   * - :doc:`IStepControlConfig <step_control/i_step_control_config>`
     - Configuration for integral control.
   * - :doc:`PIStepControlConfig <step_control/pi_step_control_config>`
     - Configuration for proportional--integral control.
   * - :doc:`PIDStepControlConfig <step_control/pid_step_control_config>`
     - Configuration for proportional--integral--derivative control.
   * - :doc:`GustafssonStepControlConfig <step_control/gustafsson_step_control_config>`
     - Configuration for Gustafsson predictive control.
   * - :doc:`Filter and gain helpers <step_control/filter_and_gain_helpers>`
     - Filter-coefficient presets and gain-resolution helpers.

Controller gains and filter presets
-----------------------------------

For the ``"i"``, ``"pi"`` and ``"pid"`` controllers, you normally tune
how cubie adjusts the step size by passing ``integral_gain``,
``proportional_gain`` and ``derivative_gain`` directly to
:class:`~cubie.batchsolving.solver.Solver` or
:func:`~cubie.batchsolving.solver.solve_ivp`. For each gain, you can
pass a float or a callable of algorithm order, and cubie divides each
gain by ``order + 1`` when compiling the controller.

If you want one of the standard digital-filter presets from Söderlind
and Wang (as in
`OrdinaryDiffEq.jl <https://github.com/SciML/OrdinaryDiffEq.jl>`_), or
you already have filter exponents ``(beta1, beta2, beta3)``, you can
pass a preset name from the table below or a ``(beta1, beta2, beta3)``
tuple as ``filter_coefficients`` instead. Cubie converts those
exponents into ``integral_gain``, ``proportional_gain`` and
``derivative_gain`` before dividing by ``order + 1``.

.. list-table::
   :header-rows: 1

   * - Preset
     - ``beta1``
     - ``beta2``
     - ``beta3``
   * - ``"basic"``
     - 1.00
     - 0.00
     - 0
   * - ``"PI42"``
     - 0.60
     - -0.20
     - 0
   * - ``"PI33"``
     - 2/3
     - -1/3
     - 0
   * - ``"PI34"``
     - 0.70
     - -0.40
     - 0
   * - ``"H211PI"``
     - 1/6
     - 1/6
     - 0
   * - ``"H312PID"``
     - 1/18
     - 1/9
     - 1/18
