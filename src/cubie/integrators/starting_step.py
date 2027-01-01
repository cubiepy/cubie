"""Starting-step estimation for adaptive integrations.

:class:`StartingStepEstimator` compiles a device function that
estimates a run's initial step size with Hairer's method. The compiled
function evaluates the step controller's scaled error norm on the
initial state, its derivative, and the derivative change across one
test explicit Euler step, then computes a starting step from those
norms and the algorithm's order. On a mass-matrix system, norms are
evaluated over differential rows only.

Thresholds are compared against an RMS norm, matching SciPy's
``select_initial_step``. Because Hairer's Fortran code uses an
unnormalised root-sum-of-squares norm, the thresholds differ by a
factor of ``sqrt(n)`` from the Fortran implementation.

Published Classes
-----------------
:class:`StartingStepConfig`
    Frozen compile settings for the estimator factory.

:class:`StartingStepCache`
    Cache container holding the compiled starting-step function.

:class:`StartingStepEstimator`
    CUDAFactory compiling the starting-step device function.

Constants
---------
:data:`ALL_STARTING_STEP_PARAMETERS`
    Solver setting names accepted by :class:`StartingStepEstimator`.
"""

from math import sqrt as math_sqrt
from typing import Any, Callable, Dict, Optional, Set, Tuple

from attrs import define, field, frozen, validators
from numpy import array as np_array
from numpy import bool_ as np_bool

from numba_cuda_mlir.types import uint32

from cubie._cudasim_extensions import cuda, fmax, fmin
from cubie._utils import (
    PrecisionDType,
    clamp_factory,
    device_function_field,
    getype_validator,
    gttype_validator,
    opt_getype_validator,
)
from cubie.backend.intrinsics import unroll_if
from cubie.buffer_registry import buffer_registry
from cubie.integrators.step_control.adaptive_step_controller import (
    default_starting_step,
)
from cubie.CUDAFactory import (
    ALL_JIT_PARAMETERS,
    ALL_UNROLL_PARAMETERS,
    CUDADispatcherCache,
    CUDAFactory,
    CUDAFactoryConfig,
    build_config,
)

ALL_STARTING_STEP_PARAMETERS = (
    {
        "dt",
        "initial_derivative_location",
        "starting_step_state_fraction",
        "starting_step_zero_norm",
        "starting_step_target",
        "starting_step_max_growth",
    }
    | ALL_UNROLL_PARAMETERS
    | ALL_JIT_PARAMETERS
)
"""Solver setting names accepted by :class:`StartingStepEstimator`."""


@frozen
class StartingStepConfig(CUDAFactoryConfig):
    """Compile settings for the starting-step estimate.

    Parameters
    ----------
    n_states
        Number of state variables.
    mass_flags
        Per-state mass-diagonal flags, ``True`` for a differential row.
    is_adaptive
        Whether the step controller adapts the step.
    algorithm_order
        Order the step controller assumes for the algorithm.
    dt_min
        Lower bound on the estimate.
    dt_max
        Upper bound on the estimate.
    n_drivers
        Number of driver variables.
    dt
        Initial step the user gave, or ``None`` when not given.
    starting_step_state_fraction
        Fraction of the state's norm to change the state by over the
        first guess.
    starting_step_zero_norm
        Norm at or below which to treat the state or its derivative as
        zero.
    starting_step_target
        Target for the largest derivative norm times the estimate
        raised to the order plus one.
    starting_step_max_growth
        Largest ratio of the estimate to the first guess.
    initial_derivative_location
        Memory location (``'local'`` or ``'shared'``) of the buffer for
        the derivative at the initial state.
    dxdt_fn
        System right-hand-side device function.
    observables_fn
        System observables device function.
    drivers_fn
        Driver evaluation device function, or ``None`` without drivers.
    norm_fn
        Step controller's error-norm device function.
    """

    n_states: int = field(validator=getype_validator(int, 1))
    mass_flags: Tuple[bool, ...] = field(
        converter=tuple,
        validator=validators.deep_iterable(
            validators.instance_of(bool),
            validators.instance_of(tuple),
        ),
    )
    is_adaptive: bool = field(validator=validators.instance_of(bool))
    algorithm_order: int = field(validator=getype_validator(int, 1))
    _dt_min: float = field(validator=getype_validator(float, 0))
    _dt_max: float = field(validator=getype_validator(float, 0))
    n_drivers: int = field(default=0, validator=getype_validator(int, 0))
    _dt: Optional[float] = field(
        default=None, validator=opt_getype_validator(float, 0)
    )
    _starting_step_state_fraction: float = field(
        default=0.01, validator=gttype_validator(float, 0)
    )
    _starting_step_zero_norm: float = field(
        default=1e-5, validator=getype_validator(float, 0)
    )
    _starting_step_target: float = field(
        default=0.01, validator=gttype_validator(float, 0)
    )
    _starting_step_max_growth: float = field(
        default=100.0, validator=getype_validator(float, 1)
    )
    initial_derivative_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    dxdt_fn: Optional[Callable] = device_function_field()
    observables_fn: Optional[Callable] = device_function_field()
    drivers_fn: Optional[Callable] = device_function_field()
    norm_fn: Optional[Callable] = device_function_field()

    @property
    def estimates_dt(self) -> bool:
        """Return ``True`` for an adaptive controller given no ``dt``."""
        return self.is_adaptive and self._dt is None

    @property
    def initial_derivative_size(self) -> int:
        """Return the derivative buffer's length, or zero when no
        estimate is required."""
        return self.n_states if self.estimates_dt else 0

    @property
    def dt_min(self) -> float:
        """Return the lower bound on the estimate."""
        return self.precision(self._dt_min)

    @property
    def dt_max(self) -> float:
        """Return the upper bound on the estimate."""
        return self.precision(self._dt_max)

    @property
    def fallback_step(self) -> float:
        """Return the first guess for a zero state or derivative."""
        return self.precision(
            default_starting_step(self._dt_min, self._dt_max)
        )

    @property
    def starting_step_state_fraction(self) -> float:
        """Return the state fraction of the first guess."""
        return self.precision(self._starting_step_state_fraction)

    @property
    def starting_step_zero_norm(self) -> float:
        """Return the norm at or below which a vector counts as zero."""
        return self.precision(self._starting_step_zero_norm)

    @property
    def starting_step_target(self) -> float:
        """Return the target of the second guess."""
        return self.precision(self._starting_step_target)

    @property
    def starting_step_max_growth(self) -> float:
        """Return the max ratio of the estimate to the first guess."""
        return self.precision(self._starting_step_max_growth)


@define
class StartingStepCache(CUDADispatcherCache):
    """Hold the compiled starting-step device function.

    Parameters
    ----------
    starting_step_fn
        Compiled device function returning the starting step, or
        ``None`` when no estimate is required.
    estimates_dt
        ``True`` when the starting step is estimated for each run.
    """

    starting_step_fn: Optional[Callable] = field(default=None, eq=False)
    estimates_dt: bool = field(default=False)


class StartingStepEstimator(CUDAFactory):
    """Factory for the starting-step device function.

    Parameters
    ----------
    precision
        Numerical precision for computations.
    n_states
        Number of state variables.
    mass_flags
        Per-state mass-diagonal flags, ``True`` for a differential row.
    **kwargs
        Config fields of :class:`StartingStepConfig`; unrecognised keys
        are ignored.
    """

    settings_keys = frozenset(ALL_STARTING_STEP_PARAMETERS)

    @classmethod
    def system_inputs(cls, system: Any) -> Dict[str, Any]:
        """Return the estimator settings read from a system object."""
        return dict(
            precision=system.precision,
            n_states=system.sizes.states,
            n_drivers=system.sizes.drivers,
            mass_flags=system.mass_diagonal_flags,
            dxdt_fn=system.dxdt_fn,
            observables_fn=system.observables_fn,
        )

    def __init__(
        self,
        precision: PrecisionDType,
        n_states: int,
        mass_flags: Tuple[bool, ...],
        **kwargs,
    ) -> None:
        super().__init__()
        config = build_config(
            StartingStepConfig,
            required={
                "precision": precision,
                "n_states": n_states,
                "mass_flags": mass_flags,
            },
            **kwargs,
        )
        self.setup_compile_settings(config)
        self.register_buffers()

    def register_buffers(self) -> None:
        """Register the buffer for the derivative at the initial state."""
        config = self.compile_settings
        buffer_registry.register(
            "initial_derivative",
            self,
            config.initial_derivative_size,
            config.initial_derivative_location,
        )

    def build(self) -> StartingStepCache:
        """Compile the starting-step device function.

        Returns
        -------
        StartingStepCache
            Cache whose ``starting_step_fn`` holds the compiled device
            function, or is ``None`` when the controller is fixed-step
            or ``dt`` is set.
        """
        config = self.compile_settings
        if not config.estimates_dt:
            return StartingStepCache(starting_step_fn=None, estimates_dt=False)

        precision = config.numba_precision
        dxdt_fn = config.dxdt_fn
        observables_fn = config.observables_fn
        drivers_fn = config.drivers_fn
        norm_fn = config.norm_fn
        clamp = clamp_factory(config.precision)
        n_states = uint32(config.n_states)
        has_drivers = drivers_fn is not None and config.n_drivers > 0
        unroll_step_element = config.unroll.unroll_step_element

        differential = np_array(config.mass_flags, dtype=np_bool)
        all_differential = bool(differential.all())

        dt_min = config.dt_min
        dt_max = config.dt_max
        fallback_step = config.fallback_step
        one = precision(1.0)
        guess_fraction = precision(config.starting_step_state_fraction)
        guess_growth = precision(config.starting_step_max_growth)
        # norm_fn returns a mean square, so square each threshold and
        # halve the order exponent to compensate.
        zero_norm2 = precision(config.starting_step_zero_norm**2)
        inverse_target_norm2 = precision(
            1.0 / config.starting_step_target**2
        )
        negative_half_inverse_order = precision(
            -0.5 / (config.algorithm_order + 1)
        )

        alloc_derivative = buffer_registry.get_allocator(
            "initial_derivative", self
        )

        # no cover: start
        @cuda.jit(device=True, inline=True, **self.jit_kwargs)
        def starting_step_fn(
            state,
            proposed_state,
            parameters,
            driver_coefficients,
            drivers_buffer,
            proposed_drivers,
            observables,
            proposed_observables,
            error,
            time_scalar,
            shared,
            persistent_local,
        ):
            """Return the starting step estimated at ``state``.

            Overwrite ``proposed_state``, ``proposed_drivers``,
            ``proposed_observables``, and ``error`` in place.
            """
            derivative = alloc_derivative(shared, persistent_local)
            dxdt_fn(
                state,
                parameters,
                drivers_buffer,
                observables,
                derivative,
                time_scalar,
            )
            state_norm2 = norm_fn(state, state, state)
            derivative_norm2 = norm_fn(derivative, state, state)

            # Guess the step that changes the state by guess_fraction
            # of its norm.
            no_scale = (state_norm2 <= zero_norm2) | (
                derivative_norm2 <= zero_norm2
            )
            first_guess = cuda.selp(
                no_scale,
                fallback_step,
                precision(
                    guess_fraction * math_sqrt(state_norm2 / derivative_norm2)
                ),
            )
            first_guess = fmin(first_guess, dt_max)

            # Take one explicit Euler step of the first guess. Hold the
            # algebraic rows, because dxdt_fn returns their residuals.
            for i in unroll_if(range(n_states), unroll_step_element):
                euler_value = state[i] + first_guess * derivative[i]
                if all_differential:
                    proposed_state[i] = euler_value
                else:
                    proposed_state[i] = cuda.selp(
                        differential[i], euler_value, state[i]
                    )

            end_time = time_scalar + first_guess
            if has_drivers:
                drivers_fn(end_time, driver_coefficients, proposed_drivers)
            observables_fn(
                proposed_state,
                parameters,
                proposed_drivers,
                proposed_observables,
                end_time,
            )
            dxdt_fn(
                proposed_state,
                parameters,
                proposed_drivers,
                proposed_observables,
                error,
                end_time,
            )
            for i in unroll_if(range(n_states), unroll_step_element):
                error[i] = error[i] - derivative[i]

            # Estimate the second derivative from the derivative's change
            # per unit step.
            inverse_guess = one / first_guess
            second_derivative_norm2 = (
                norm_fn(error, state, state) * inverse_guess * inverse_guess
            )

            # Solve h^(order + 1) * norm = target for the second guess h,
            # with the larger of the two derivative norms. Let fmin
            # return the grown first guess for a system at rest, where
            # the second guess is infinite.
            largest_norm2 = fmax(derivative_norm2, second_derivative_norm2)
            second_guess = precision(
                (largest_norm2 * inverse_target_norm2)
                ** negative_half_inverse_order
            )
            estimate = fmin(guess_growth * first_guess, second_guess)
            return clamp(estimate, dt_min, dt_max)

        # no cover: end
        return StartingStepCache(
            starting_step_fn=starting_step_fn, estimates_dt=True
        )

    def _update(self, updates: Dict[str, Any], silent: bool) -> Set[str]:
        """Apply the estimator settings and the buffer location.

        Parameters
        ----------
        updates
            Setting names to new values.
        silent
            Whether :meth:`~cubie.CUDAFactory.CUDAFactory.update`
            ignores unrecognised names.

        Returns
        -------
        set[str]
            Recognised setting names.
        """
        recognised = self.update_compile_settings(updates, silent=True)
        recognised |= buffer_registry.update(self, updates, silent=True)
        self.register_buffers()
        return recognised

    @property
    def device_function(self) -> Optional[Callable]:
        """Return the starting-step device function, or ``None``."""
        return self.get_cached_output("starting_step_fn")

    @property
    def estimates_dt(self) -> bool:
        """Return ``True`` when the starting step is estimated."""
        return self.get_cached_output("estimates_dt")
