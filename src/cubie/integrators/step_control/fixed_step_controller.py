"""Fixed step-size controller.

Published Classes
-----------------
:class:`FixedStepControlConfig`
    Configuration for fixed-step control.

    >>> from numpy import float32
    >>> config = FixedStepControlConfig(precision=float32, dt=0.25)
    >>> float(config.dt)
    0.25

:class:`FixedStepController`
    Controller that advances at a constant time step.

    >>> from numpy import float32
    >>> ctrl = FixedStepController(precision=float32, dt=0.01)
    >>> ctrl.is_adaptive
    False

See Also
--------
:class:`~cubie.integrators.step_control.base_step_controller.BaseStepController`
    Abstract base class shared by all controllers.
:class:`~cubie.integrators.step_control.base_step_controller.BaseStepControllerConfig`
    Base configuration class shared by all controllers.
"""

from attrs import field, frozen
from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda
from cubie.result_codes import CUBIE_RESULT_CODES

from cubie._utils import getype_validator
from cubie.integrators.step_control.base_step_controller import (
    BaseStepControllerConfig,
    BaseStepController,
    ControllerCache,
)

DEFAULT_FIXED_DT = 1e-3
"""Default fixed step size used when you leave ``dt`` unset."""


@frozen
class FixedStepControlConfig(BaseStepControllerConfig):
    """Configuration for fixed-step integration.

    Parameters
    ----------
    precision
        Floating-point dtype used for controller calculations.
    n_states
        Number of state variables controlled per step.
    dt
        Constant step size to advance on every step. Defaults to
        :data:`DEFAULT_FIXED_DT`.
    atol
        Absolute tolerance vector. A fixed-step controller never
        rejects steps, though implicit algorithms derive their
        inner-solver tolerances from ``atol``.
    rtol
        Relative tolerance vector, used on the same terms as ``atol``.
    mass_flags
        Per-state mass-matrix flags, ``True`` for a differential state.
        Defaults to all ``True``.
    timestep_memory_location
        Memory location for the controller history buffer (``"local"``
        or ``"shared"``). Unused by fixed-step control.
    """

    _dt: float = field(
        default=DEFAULT_FIXED_DT, validator=getype_validator(float, 0)
    )

    @property
    def dt(self) -> float:
        """Return the constant step size."""
        return self.precision(self._dt)

    @property
    def dt_min(self) -> float:
        """Return the minimum step size, equal to ``dt``."""
        return self.dt

    @property
    def dt_max(self) -> float:
        """Return the maximum step size, equal to ``dt``."""
        return self.dt

    @property
    def is_adaptive(self) -> bool:
        """Return ``False`` because fixed-step control never adapts."""
        return False



class FixedStepController(BaseStepController):
    """Step controller that accepts every step at a constant ``dt``.

    Cubie uses this controller when you pass ``step_controller="fixed"``
    or select an integration method without an embedded error estimate.
    """

    _config_class = FixedStepControlConfig

    def compile_controller(self) -> ControllerCache:
        """Compile a fixed-step device function that accepts every step.

        Returns
        -------
        ControllerCache
            Cache holding the compiled fixed-step device function.
        """
        success = int32(CUBIE_RESULT_CODES.SUCCESS)

        # no cover: start
        @cuda.jit(
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def controller_fixed_step(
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
            """Fixed-step controller device function.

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
                Iteration counters from the integrator loop.
            truncated : bool
                True when the loop forced the step onto an output
                boundary. Unused.
            accept_out : device array
                Output flag indicating acceptance of the step.
            shared_scratch : device array
                Shared memory scratch space.
            persistent_local : device array
                Persistent local memory for controller state.

            Returns
            -------
            int32
                ``SUCCESS`` (zero), keeping the current step size.
            """
            accept_out[0] = int32(1)
            return success

        # no cover: end
        return ControllerCache(step_controller_fn=controller_fixed_step)
