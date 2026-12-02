"""Adaptive proportional--integral--derivative step-size controller.

Published Classes
-----------------
:class:`PIDStepControlConfig`
    Configuration for PID adaptive step controllers, extending
    :class:`~cubie.integrators.step_control.adaptive_PI_controller.PIStepControlConfig`
    with ``derivative_gain``.

    >>> from numpy import float32
    >>> config = PIDStepControlConfig(
    ...     precision=float32, derivative_gain=0.125
    ... )
    >>> float(config.derivative_gain)
    0.125

:class:`AdaptivePIDController`
    Proportional--integral--derivative adaptive step-size controller.

    >>> from numpy import float32
    >>> ctrl = AdaptivePIDController(
    ...     precision=float32, n_states=4, derivative_gain=0.125
    ... )
    >>> ctrl.is_adaptive
    True

See Also
--------
:class:`~cubie.integrators.step_control.adaptive_PI_controller.AdaptivePIController`
    PI controller without a derivative term.
:class:`~cubie.integrators.step_control.adaptive_PI_controller.PIStepControlConfig`
    Parent configuration class.
"""

from typing import Any, Callable

from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda
from attrs import field, frozen
from cubie._utils import PrecisionDType
from cubie.buffer_registry import buffer_registry
from cubie.integrators.step_control.adaptive_step_controller import (
    BaseAdaptiveStepController,
    gain_converter,
)
from cubie.integrators.step_control.adaptive_PI_controller import (
    PIStepControlConfig,
)
from cubie.result_codes import CUBIE_RESULT_CODES
from cubie.integrators.step_control.base_step_controller import ControllerCache


@frozen
class PIDStepControlConfig(PIStepControlConfig):
    """Configuration for proportional--integral--derivative control.

    Parameters
    ----------
    derivative_gain
        Gain damping rapid changes in the error ratio across two
        previous steps. You can pass a float or a callable of algorithm
        order. Cubie divides this gain by ``algorithm_order + 1`` at
        build time. Defaults to ``0.0``.
    """

    _derivative_gain: Any = field(default=0.0, converter=gain_converter)

    @property
    def derivative_gain(self) -> float:
        """Return the unscaled derivative gain.

        Cubie divides this gain by ``algorithm_order + 1`` at build
        time.
        """
        return self._resolve_gain(self._derivative_gain)


class AdaptivePIDController(BaseAdaptiveStepController):
    """Proportional--integral--derivative adaptive step-size controller.

    Cubie uses the current and two previous accepted error ratios to
    damp sharp step-size oscillations. You can select this controller
    with ``step_controller="pid"``.
    """

    _config_class = PIDStepControlConfig

    @property
    def integral_gain(self) -> float:
        """Return the integral gain."""
        return self.compile_settings.integral_gain

    @property
    def proportional_gain(self) -> float:
        """Return the proportional gain."""
        return self.compile_settings.proportional_gain

    @property
    def derivative_gain(self) -> float:
        """Return the derivative gain."""
        return self.compile_settings.derivative_gain

    _timestep_buffer_elements = 2  # previous two error norms

    def build_controller(
        self,
        precision: PrecisionDType,
        clamp: Callable,
        min_step_shrink: float,
        max_step_growth: float,
        dt_min: float,
        dt_max: float,
        algorithm_order: int,
        safety: float,
        error_norm: Callable,
    ) -> ControllerCache:
        """Build the CUDA device function for PID step control.

        Parameters
        ----------
        precision
            Floating-point dtype callable used to cast device constants.
        clamp
            Device helper clamping a value between lower and upper
            bounds.
        min_step_shrink
            Smallest factor by which cubie may shrink ``dt`` on one
            adjustment.
        max_step_growth
            Largest factor by which cubie may grow ``dt`` on one
            adjustment.
        dt_min
            Minimum allowed step size.
        dt_max
            Maximum allowed step size.
        algorithm_order
            Order of the integration algorithm.
        safety
            Safety factor multiplying proposed step-size ratios.
        error_norm
            Device function returning the mean-squared scaled error.

        Returns
        -------
        ControllerCache
            Cache holding the compiled PID controller device function.
        """
        alloc_timestep_buffer = buffer_registry.get_allocator(
            "timestep_buffer", self
        )

        integral_gain = self.integral_gain
        proportional_gain = self.proportional_gain
        derivative_gain = self.derivative_gain
        beta1 = integral_gain + proportional_gain + derivative_gain
        beta2 = -(proportional_gain + 2 * derivative_gain)
        beta3 = derivative_gain
        expo1 = precision(beta1 / (2 * (algorithm_order + 1)))
        expo2 = precision(beta2 / (2 * (algorithm_order + 1)))
        expo3 = precision(beta3 / (2 * (algorithm_order + 1)))
        safety = precision(safety)
        typed_one = precision(1.0)
        typed_zero = precision(0.0)
        min_step_shrink = precision(min_step_shrink)
        max_step_growth = precision(max_step_growth)
        dt_min = precision(dt_min)
        dt_max = precision(dt_max)
        deadband_min = precision(self.deadband_min)
        deadband_max = precision(self.deadband_max)
        deadband_disabled = (deadband_min == typed_one) and (
            deadband_max == typed_one
        )
        precision = self.compile_settings.numba_precision
        success = int32(CUBIE_RESULT_CODES.SUCCESS)
        step_too_small = int32(CUBIE_RESULT_CODES.STEP_TOO_SMALL)
        # step sizes and norms can be approximate - fastmath is fine
        # no cover: start

        @cuda.jit(
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def controller_PID(
            dt,
            state,
            state_prev,
            error,
            niters,
            truncated,
            accept_out,
            shared_scratch,
            persistent_local,
        ):  # pragma: no cover - CUDA
            """Proportional–integral–derivative accept/step controller.

            Parameters
            ----------
            dt : device array
                Current integration step size.
            state : device array
                Current state vector.
            state_prev : device array
                Previous state vector.
            error : device array
                Estimated local error vector.
            niters : int32
                Newton iteration count for the current step.
            truncated : bool
                True when the loop forced the step onto an output
                boundary.
            accept_out : device array
                Output flag indicating acceptance of the step.
            shared_scratch : device array
                Shared memory scratch space.
            persistent_local : device array
                Persistent local memory for controller state.

            Returns
            -------
            int32
                ``SUCCESS`` (zero), or ``STEP_TOO_SMALL`` when the
                proposed step falls at or below ``dt_min``.
            """
            timestep_buffer = alloc_timestep_buffer(
                shared_scratch, persistent_local
            )

            err_prev = timestep_buffer[0]
            err_prev_prev = timestep_buffer[1]
            nrm2 = error_norm(error, state, state_prev)

            accept = nrm2 <= typed_one
            accept_out[0] = int32(1) if accept else int32(0)
            err_prev_safe = err_prev if err_prev > typed_zero else nrm2
            err_prev_prev_safe = (
                err_prev_prev if err_prev_prev > typed_zero else err_prev_safe
            )

            gain_current = precision(nrm2 ** (-expo1))
            gain_new = precision(
                safety
                * gain_current
                * (err_prev_safe ** (-expo2))
                * (err_prev_prev_safe ** (-expo3))
            )
            gain = clamp(gain_new, min_step_shrink, max_step_growth)
            if not deadband_disabled:
                within_deadband = (gain >= deadband_min) and (
                    gain <= deadband_max
                )
                gain = cuda.selp(within_deadband, typed_one, gain)

            # On a rejected step, shrink using the current error alone.
            gain_reject = max(min_step_shrink, safety * gain_current)
            gain = cuda.selp(accept, gain, gain_reject)

            # When the loop truncates a step onto an output boundary
            # and accepts it, keep dt unchanged and report success.
            # Update the error history only after ordinary accepted
            # steps so rejected or truncated attempts leave it intact.
            freeze = accept and truncated
            commit_history = accept and not truncated
            dt_new_raw = dt[0] * gain
            dt[0] = cuda.selp(freeze, dt[0], clamp(dt_new_raw, dt_min, dt_max))
            timestep_buffer[1] = cuda.selp(
                commit_history, err_prev, err_prev_prev
            )
            timestep_buffer[0] = cuda.selp(commit_history, nrm2, err_prev)

            ret = (
                success
                if (freeze or dt_new_raw > dt_min)
                else step_too_small
            )
            return ret

        # no cover: end
        return ControllerCache(step_controller_fn=controller_PID)
