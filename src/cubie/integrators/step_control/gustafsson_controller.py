"""Gustafsson predictive step-size controller.

Published Classes
-----------------
:class:`GustafssonStepControlConfig`
    Configuration for the Gustafsson predictive controller, extending
    :class:`~cubie.integrators.step_control.adaptive_step_controller.AdaptiveStepControlConfig`
    with ``newton_target_iters``.

    >>> from numpy import float32
    >>> config = GustafssonStepControlConfig(precision=float32)
    >>> config.newton_target_iters
    5

:class:`GustafssonController`
    Gustafsson predictive adaptive step-size controller.

    >>> from numpy import float32
    >>> ctrl = GustafssonController(precision=float32, n_states=4)
    >>> ctrl.is_adaptive
    True

See Also
--------
:class:`~cubie.integrators.step_control.adaptive_step_controller.BaseAdaptiveStepController`
    Abstract base class for adaptive controllers.
:class:`~cubie.integrators.step_control.adaptive_step_controller.AdaptiveStepControlConfig`
    Parent configuration class.
"""

from typing import Callable

from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda
from attrs import field, frozen

from cubie.buffer_registry import buffer_registry
from cubie.integrators.step_control.adaptive_step_controller import (
    BaseAdaptiveStepController,
    AdaptiveStepControlConfig,
)
from cubie._utils import (
    PrecisionDType,
    getype_validator,
)
from cubie.result_codes import CUBIE_RESULT_CODES
from cubie.integrators.step_control.base_step_controller import ControllerCache


@frozen
class GustafssonStepControlConfig(AdaptiveStepControlConfig):
    """Configuration for the Gustafsson predictive step controller.

    Parameters
    ----------
    newton_target_iters
        Reference Newton iteration count used to scale down proposed
        step sizes as Newton iterations increase. Raising this value
        softens the reduction, and lowering it strengthens the
        reduction. Defaults to ``5``.
    """

    _newton_target_iters: int = field(
        default=5,
        validator=getype_validator(int, 0),
    )

    def __attrs_post_init__(self):
        """Run parent step-bound validation."""
        super().__attrs_post_init__()

    @property
    def newton_target_iters(self) -> int:
        """Return the reference Newton iteration count."""
        return int(self._newton_target_iters)


class GustafssonController(BaseAdaptiveStepController):
    """Gustafsson predictive adaptive step-size controller.

    Cubie proposes the smaller of a Newton-iteration-damped basic step
    factor and a predictive factor built from the previous step size
    and error ratio. You can select this controller with
    ``step_controller="gustafsson"``.
    """

    _config_class = GustafssonStepControlConfig

    @property
    def newton_target_iters(self) -> int:
        """Return the reference Newton iteration count."""

        return self.compile_settings.newton_target_iters

    _timestep_buffer_elements = 2  # previous dt and error norm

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
        """Build the CUDA device function for Gustafsson step control.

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
            Cache holding the compiled Gustafsson controller device
            function.
        """
        alloc_timestep_buffer = buffer_registry.get_allocator(
            "timestep_buffer", self
        )

        expo = precision(1.0 / (2 * (algorithm_order + 1)))
        safety = precision(safety)
        newton_target_iters = int(self.newton_target_iters)
        gain_numerator = precision((1 + 2 * newton_target_iters)) * safety
        typed_one = precision(1.0)
        typed_large = precision(1e16)
        deadband_min = precision(self.deadband_min)
        deadband_max = precision(self.deadband_max)
        min_step_shrink = precision(min_step_shrink)
        max_step_growth = precision(max_step_growth)
        deadband_disabled = (deadband_min == typed_one) and (
            deadband_max == typed_one
        )
        success = int32(CUBIE_RESULT_CODES.SUCCESS)
        step_too_small = int32(CUBIE_RESULT_CODES.STEP_TOO_SMALL)

        # step sizes and norms can be approximate - fastmath is fine
        # no cover: start
        @cuda.jit(
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def controller_gustafsson(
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
            """Gustafsson accept/step controller.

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

            current_dt = dt[0]
            dt_prev = max(timestep_buffer[0], precision(1e-16))
            err_prev = max(timestep_buffer[1], precision(1e-16))

            nrm2 = error_norm(error, state, state_prev)
            # Cap non-finite norms so clamp selects min_step_shrink
            # instead of dropping NaN to max_step_growth.
            nrm2 = cuda.selp(nrm2 <= typed_large, nrm2, typed_large)

            accept = nrm2 <= typed_one
            accept_out[0] = int32(1) if accept else int32(0)

            denom = precision(niters + 2 * newton_target_iters)
            tmp = gain_numerator / denom
            fac = safety if safety < tmp else tmp
            gain_basic = precision(fac * (nrm2 ** (-expo)))

            ratio = nrm2 * nrm2 / err_prev
            gain_gus = precision(
                safety * (dt[0] / dt_prev) * (ratio**-expo)
            )
            gain = gain_gus if gain_gus < gain_basic else gain_basic
            gain = (
                gain
                if (accept and dt_prev > precision(1e-16))
                else (gain_basic)
            )

            gain = clamp(gain, min_step_shrink, max_step_growth)
            if not deadband_disabled:
                within_deadband = (gain >= deadband_min) and (
                    gain <= deadband_max
                )
                gain = cuda.selp(within_deadband, typed_one, gain)

            # On a rejected step, shrink using the basic gain alone.
            gain_reject = clamp(gain_basic, min_step_shrink, max_step_growth)
            gain = cuda.selp(accept, gain, gain_reject)

            # When the loop truncates a step onto an output boundary
            # and accepts it, keep dt unchanged and report success.
            # Update the error history only after ordinary accepted
            # steps so rejected or truncated attempts leave it intact.
            freeze = accept and truncated
            commit_history = accept and not truncated
            dt_new_raw = current_dt * gain
            dt[0] = cuda.selp(
                freeze, current_dt, clamp(dt_new_raw, dt_min, dt_max)
            )

            timestep_buffer[0] = cuda.selp(
                commit_history, current_dt, timestep_buffer[0]
            )
            timestep_buffer[1] = cuda.selp(
                commit_history, nrm2, timestep_buffer[1]
            )

            ret = (
                success
                if (freeze or dt_new_raw > dt_min)
                else step_too_small
            )
            return ret

        # no cover: end
        return ControllerCache(step_controller_fn=controller_gustafsson)
