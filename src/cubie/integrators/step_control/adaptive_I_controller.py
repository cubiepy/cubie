"""Adaptive integral step-size controller.

Published Classes
-----------------
:class:`IStepControlConfig`
    Configuration for integral adaptive step controllers.

:class:`AdaptiveIController`
    Integral adaptive step-size controller.

    >>> from numpy import float32
    >>> ctrl = AdaptiveIController(precision=float32, n_states=4)
    >>> ctrl.is_adaptive
    True

See Also
--------
:class:`~cubie.integrators.step_control.adaptive_step_controller.BaseAdaptiveStepController`
    Abstract base class for adaptive controllers.
:class:`~cubie.integrators.step_control.adaptive_step_controller.AdaptiveStepControlConfig`
    Parent configuration class.
"""
from typing import Any, Callable

from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda
from attrs import field, frozen

from cubie._utils import PrecisionDType
from cubie.integrators.step_control.adaptive_step_controller import (
    AdaptiveStepControlConfig,
    BaseAdaptiveStepController,
    gain_converter,
)
from cubie.result_codes import CUBIE_RESULT_CODES

from cubie.integrators.step_control.base_step_controller import ControllerCache


@frozen
class IStepControlConfig(AdaptiveStepControlConfig):
    """Configuration for integral adaptive step-size control.

    Parameters
    ----------
    integral_gain
        Gain applied to the current step's scaled error ratio. You can
        pass a float or a callable of algorithm order. Cubie divides
        this gain by ``algorithm_order + 1`` when compiling the
        controller. Defaults to ``1.0``.
    """

    _integral_gain: Any = field(default=1.0, converter=gain_converter)

    @property
    def integral_gain(self) -> float:
        """Return the integral gain before dividing by ``order + 1``."""
        return self._resolve_gain(self._integral_gain)


class AdaptiveIController(BaseAdaptiveStepController):
    """Integral adaptive step-size controller.

    Cubie proposes the next step size from the current step's scaled
    error ratio alone, without storing history across steps. You can
    select this controller with ``step_controller="i"``.
    """

    _config_class = IStepControlConfig

    @property
    def integral_gain(self) -> float:
        """Return the integral gain."""
        return self.compile_settings.integral_gain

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
        """Build the CUDA device function for integral step control.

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
            Cache holding the compiled integral controller device
            function.
        """
        # Divide by 2 because error_norm returns a squared mean norm.
        order_exponent = precision(
            self.integral_gain / (2 * (1 + algorithm_order))
        )
        typed_one = precision(1.0)
        deadband_min = precision(self.deadband_min)
        deadband_max = precision(self.deadband_max)
        safety = precision(safety)
        min_step_shrink = precision(min_step_shrink)
        max_step_growth = precision(max_step_growth)
        deadband_disabled = (
            (deadband_min == typed_one)
            and (deadband_max == typed_one)
        )
        success = int32(CUBIE_RESULT_CODES.SUCCESS)
        step_too_small = int32(CUBIE_RESULT_CODES.STEP_TOO_SMALL)

        precision = self.compile_settings.numba_precision
        # step sizes and norms can be approximate - fastmath is fine
        # no cover: start

        @cuda.jit(
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def controller_I(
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
            """Integral accept/step-size controller.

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
            nrm2 = error_norm(error, state, state_prev)

            accept = nrm2 <= typed_one
            accept_out[0] = int32(1) if accept else int32(0)

            gaintmp = precision(safety * nrm2 ** (-order_exponent))
            gain = clamp(gaintmp, min_step_shrink, max_step_growth)
            if not deadband_disabled:
                within_deadband = (
                    (gain >= deadband_min)
                    and (gain <= deadband_max)
                )
                gain = cuda.selp(within_deadband, typed_one, gain)

            # On a rejected step, skip the deadband and shrink from
            # gaintmp alone.
            gain_reject = max(min_step_shrink, gaintmp)
            gain = cuda.selp(accept, gain, gain_reject)

            # When the loop truncates a step onto an output boundary
            # and accepts it, keep dt unchanged and report success.
            freeze = accept and truncated
            dt_new_raw = dt[0] * gain
            dt[0] = cuda.selp(freeze, dt[0], clamp(dt_new_raw, dt_min, dt_max))

            ret = (
                success
                if (freeze or dt_new_raw > dt_min)
                else step_too_small
            )
            return ret

        # no cover: end
        return ControllerCache(step_controller_fn=controller_I)
