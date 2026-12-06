BaseStepController
==================

.. currentmodule:: cubie.integrators.step_control.base_step_controller

.. autoclass:: BaseStepController
    :members:
    :show-inheritance:

.. py:data:: ALL_STEP_CONTROLLER_PARAMETERS
   :type: set[str]

   All keyword arguments accepted across cubie's step controllers.

   You can pass these options to
   :class:`~cubie.batchsolving.solver.Solver`,
   :func:`~cubie.batchsolving.solver.solve_ivp`,
   :func:`~cubie.integrators.step_control.get_controller`, or a specific
   controller constructor.

   .. list-table:: Parameter Summary
      :header-rows: 1

      * - Parameter
        - Accepted By
        - Description
      * - ``precision``
        - :class:`BaseStepControllerConfig`
        - Floating-point dtype for controller calculations.
      * - ``n_states``
        - :class:`BaseStepControllerConfig`
        - Number of state variables controlled per step.
      * - ``step_controller``
        - :func:`~cubie.integrators.step_control.get_controller`
        - Controller name (``'fixed'``, ``'i'``, ``'pi'``, ``'pid'`` or
          ``'gustafsson'``).
      * - ``dt``
        - :class:`BaseStepControllerConfig`
        - Constant step size for fixed control, or initial step size for
          adaptive control.
      * - ``dt_min``
        - :class:`~.adaptive_step_controller.AdaptiveStepControlConfig`
        - Minimum allowed step size.
      * - ``dt_max``
        - :class:`~.adaptive_step_controller.AdaptiveStepControlConfig`
        - Maximum allowed step size.
      * - ``atol``
        - :class:`BaseStepControllerConfig`
        - Absolute error tolerance per state.
      * - ``rtol``
        - :class:`BaseStepControllerConfig`
        - Relative error tolerance per state.
      * - ``algorithm_order``
        - :class:`~.adaptive_step_controller.AdaptiveStepControlConfig`
        - Order of the integration algorithm.
      * - ``min_step_shrink``
        - :class:`~.adaptive_step_controller.AdaptiveStepControlConfig`
        - Smallest factor by which cubie may shrink the step on one
          adjustment.
      * - ``max_step_growth``
        - :class:`~.adaptive_step_controller.AdaptiveStepControlConfig`
        - Largest factor by which cubie may grow the step on one
          adjustment.
      * - ``safety``
        - :class:`~.adaptive_step_controller.AdaptiveStepControlConfig`
        - Safety factor multiplying every proposed step-size ratio.
      * - ``integral_gain``
        - :class:`~.adaptive_I_controller.IStepControlConfig`
        - Integral gain on the current error ratio.
      * - ``proportional_gain``
        - :class:`~.adaptive_PI_controller.PIStepControlConfig`
        - Proportional gain on the change in error ratio.
      * - ``derivative_gain``
        - :class:`~.adaptive_PID_controller.PIDStepControlConfig`
        - Derivative gain damping rapid changes in error ratio.
      * - ``filter_coefficients``
        - :class:`BaseStepController`
        - Filter exponents ``(beta1, beta2, beta3)`` or a preset name,
          converted to gains with :func:`filter_coefficients_to_gains`.
      * - ``deadband_min``
        - :class:`~.adaptive_step_controller.AdaptiveStepControlConfig`
        - Lower bound of the step-size ratio band cubie ignores.
      * - ``deadband_max``
        - :class:`~.adaptive_step_controller.AdaptiveStepControlConfig`
        - Upper bound of the step-size ratio band cubie ignores.
      * - ``newton_target_iters``
        - :class:`~.gustafsson_controller.GustafssonStepControlConfig`
        - Reference Newton iteration count for the Gustafsson controller.
      * - ``timestep_memory_location``
        - :class:`BaseStepControllerConfig`
        - Memory location for the step history buffer (``'local'`` or
          ``'shared'``).
      * - ``mass_flags``
        - :class:`BaseStepControllerConfig`
        - Per-state mass-matrix flags. Cubie excludes algebraic
          (``False``) states from the adaptive error norm.
