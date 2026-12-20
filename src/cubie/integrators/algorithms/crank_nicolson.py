"""Crank--Nicolson step with embedded backward-Euler error estimation.

Published Classes
-----------------
:class:`CrankNicolsonStepConfig`
    Configuration container for the Crank--Nicolson step.

:class:`CrankNicolsonStep`
    Second-order adaptive implicit step. Solves both the
    Crank--Nicolson update and a backward-Euler update on each step,
    using their difference to estimate the local error.

Constants
---------
:data:`CN_DEFAULTS`
    Default Gustafsson adaptive controller settings.

See Also
--------
:class:`~cubie.integrators.algorithms.ode_implicitstep.ODEImplicitStep`
    Abstract base class for implicit integration steps.
:class:`CrankNicolsonStepConfig`
    Configuration for this step.
"""

from typing import Callable, Optional

from attrs import field, validators, frozen
from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda
from cubie.backend.intrinsics import unroll_if

from cubie._utils import PrecisionDType
from cubie.CUDAFactory import build_config
from cubie.buffer_registry import buffer_registry
from cubie.integrators.algorithms import ImplicitStepConfig
from cubie.integrators.algorithms.base_algorithm_step import StepCache, \
    AlgorithmDefaults
from cubie.integrators.algorithms.ode_implicitstep import ODEImplicitStep

ALGO_CONSTANTS = {'operator_beta': 1.0,
                  'operator_gamma': 1.0}

CN_DEFAULTS = AlgorithmDefaults(
    settings={
        "step_controller": "gustafsson",
        "preconditioner_type": "jacobi",
        "min_step_shrink": 0.2,
        "max_step_growth": 8.0,
        "safety": 0.9,
    }
)
"""Gustafsson controller defaults for Crank--Nicolson."""


@frozen
class CrankNicolsonStepConfig(ImplicitStepConfig):
    """Configuration for the Crank--Nicolson integration step."""

    dxdt_location: str = field(
        default='local',
        validator=validators.in_(['local', 'shared'])
    )


class CrankNicolsonStep(ODEImplicitStep):
    """Second-order Crank--Nicolson step with embedded error control."""

    @classmethod
    def family_defaults(cls, tableau=None) -> AlgorithmDefaults:
        """Return the default settings for Crank--Nicolson."""
        return CN_DEFAULTS.copy()

    # Diagonals 0.5 (trapezoidal) and 1.0 (backward Euler companion).
    _PREFACTOR_STAGE_DATA = (((0.5, 0.0), (0.0, 1.0)), (1.0, 1.0))

    def __init__(
        self,
        precision: PrecisionDType,
        n_states: int,
        dxdt_fn: Optional[Callable] = None,
        observables_fn: Optional[Callable] = None,
        drivers_fn: Optional[Callable] = None,
        get_solver_helper_fn: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        """Initialise the Crank--Nicolson step configuration.

        Parameters
        ----------
        precision
            Floating-point dtype for device buffers.
        n_states
            Number of state variables advanced per step.
        dxdt_fn
            Device function evaluating ``f(t, y)``.
        observables_fn
            Device function evaluating system observables.
        drivers_fn
            Optional device function evaluating drivers at a given time.
        get_solver_helper_fn
            Callable returning device helpers used by the nonlinear
            solver.
        **kwargs
            Optional parameters passed to
            :class:`~cubie.integrators.algorithms.crank_nicolson.CrankNicolsonStepConfig`,
            :class:`ImplicitStepConfig` and the owned solver configs.
            ``None`` values are ignored.
        """
        beta = ALGO_CONSTANTS['operator_beta']
        gamma = ALGO_CONSTANTS['operator_gamma']

        config = build_config(
            CrankNicolsonStepConfig,
            required={
                'precision': precision,
                'n_states': n_states,
                'get_solver_helper_fn': get_solver_helper_fn,
                'operator_beta': beta,
                'operator_gamma': gamma,
                'dxdt_fn': dxdt_fn,
                'observables_fn': observables_fn,
                'drivers_fn': drivers_fn,
            },
            **kwargs
        )

        super().__init__(config, CN_DEFAULTS.copy(), **kwargs)

        self.register_buffers()
        self.build_implicit_helpers()

    def register_buffers(self) -> None:
        """Register buffers with buffer_registry."""
        config = self.compile_settings
        # Register solver child buffers

        buffer_registry.register_child(
            self, self.solver, name='solver'
        )

        buffer_registry.register(
            'cn_dxdt',
            self,
            config.n_states,
            config.dxdt_location,
            aliases='solver_shared',
        )

        # Frozen-Jacobian cache; resized by build_implicit_helpers.
        buffer_registry.register(
            'cached_auxiliaries',
            self,
            0,
            config.cached_auxiliaries_location,
        )

    def build_step(
        self,
        dxdt_fn: Callable,
        observables_fn: Callable,
        drivers_fn: Optional[Callable],
        solver_function: Callable,
        numba_precision: type,
        n: int,
        n_drivers: int,
    ) -> StepCache:  # pragma: no cover - cuda code
        """Build the device function for the Crank--Nicolson step.

        Parameters
        ----------
        dxdt_fn
            Device function evaluating ``f(t, y)``.
        observables_fn
            Device function evaluating system observables.
        drivers_fn
            Optional device function evaluating drivers at time ``t``.
        solver_function
            Device function for the nonlinear solver.
        numba_precision
            Numba floating-point type for device buffers.
        n
            Number of state variables.
        n_drivers
            Number of external driver signals.

        Returns
        -------
        StepCache
            Container holding the compiled step and solver functions.
        """
        stage_coefficient = numba_precision(0.5)
        be_coefficient = numba_precision(1.0)
        has_evaluate_driver_at_t = drivers_fn is not None
        n = int32(n)
        unroll_step_element = self.compile_settings.unroll.unroll_step_element

        use_cached_solve = self.uses_cached_solve
        prepare_jacobian = (
            self.compile_settings.prepare_jacobian_fn
        )

        # Get child allocators for Newton solver
        alloc_solver_shared, alloc_solver_persistent = (
            buffer_registry.get_child_allocators(self, self.solver,
                                                 name='solver')
        )
        alloc_dxdt = buffer_registry.get_allocator('cn_dxdt', self)
        alloc_cached_aux = buffer_registry.get_allocator(
            'cached_auxiliaries', self
        )

        # no cover: start
        @cuda.jit(
            # (
            #     numba_precision[::1],
            #     numba_precision[::1],
            #     numba_precision[::1],
            #     numba_precision[:, :, ::1],
            #     numba_precision[::1],
            #     numba_precision[::1],
            #     numba_precision[::1],
            #     numba_precision[::1],
            #     numba_precision[::1],
            #     numba_precision,
            #     numba_precision,
            #     int32,
            #     int32,
            #     numba_precision[::1],
            #     numba_precision[::1],
            #     int32[::1],
            # ),
            device=True,
            inline=True,
            **self.jit_kwargs,
        )
        def step(
            state,
            proposed_state,
            parameters,
            driver_coefficients,
            drivers_buffer,
            proposed_drivers,
            observables,
            proposed_observables,
            error,
            dt_scalar,
            time_scalar,
            first_step_flag,
            accepted_flag,
            shared,
            persistent_local,
            counters,
        ):
            """Advance the state using Crank–Nicolson with embedded error
            check.

            Parameters
            ----------
            state
                Device array storing the current state.
            proposed_state
                Device array receiving the updated state.
            parameters
                Device array of static model parameters.
            driver_coefficients
                Device array containing spline driver coefficients.
            drivers_buffer
                Device array of time-dependent drivers.
            proposed_drivers
                Device array receiving proposed driver samples.
            observables
                Device array storing accepted observable outputs.
            proposed_observables
                Device array receiving proposed observable outputs.
            error
                Device array capturing embedded error estimates.
            dt_scalar
                Scalar containing the proposed step size.
            time_scalar
                Scalar containing the current simulation time.
            shared
                Device array providing shared scratch buffers.
            first_step_flag
                Non-zero on the first integration step.
            accepted_flag
                Non-zero when the previous step was accepted.
            persistent_local
                Device array for persistent local storage (unused here).
            counters
                Integer array for Newton iteration counters.

            Returns
            -------
            int
                Status code returned by the nonlinear solver.
            """

            solver_shared = alloc_solver_shared(shared, persistent_local)
            solver_persistent = alloc_solver_persistent(
                shared,
                persistent_local,
            )
            dxdt = alloc_dxdt(shared, persistent_local)
            cached_aux = alloc_cached_aux(shared, persistent_local)

            # base_state aliases error as their lifetimes are disjoint
            base_state = error

            # Evaluate f(state)
            dxdt_fn(
                state,
                parameters,
                drivers_buffer,
                observables,
                dxdt,
                time_scalar,
            )

            half_dt = dt_scalar * numba_precision(0.5)
            end_time = time_scalar + dt_scalar

            # Form the Crank-Nicolson stage base
            for i in unroll_if(range(n), unroll_step_element):
                base_state[i] = state[i] + half_dt * dxdt[i]
                proposed_state[i] = dt_scalar * dxdt[i]

            # Solve Crank-Nicolson step (main solution)
            if has_evaluate_driver_at_t:
                drivers_fn(
                    end_time,
                    driver_coefficients,
                    proposed_drivers,
                )

            status = int32(0)
            if use_cached_solve:
                # Both solves share one step-start preparation.
                status = prepare_jacobian(
                    state,
                    parameters,
                    proposed_drivers,
                    end_time,
                    dt_scalar,
                    cached_aux,
                )
            status |= solver_function(
                proposed_state,
                parameters,
                proposed_drivers,
                cached_aux,
                end_time,
                dt_scalar,
                stage_coefficient,
                base_state,
                state,
                solver_shared,
                solver_persistent,
                counters,
            )

            for i in unroll_if(range(n), unroll_step_element):
                increment = proposed_state[i]
                proposed_state[i] = (
                    base_state[i] + stage_coefficient * increment
                )
                base_state[i] = increment

            status |= solver_function(
                base_state,
                parameters,
                proposed_drivers,
                cached_aux,
                end_time,
                dt_scalar,
                be_coefficient,
                state,
                state,
                solver_shared,
                solver_persistent,
                counters,
            )

            # Compute error as difference between Crank-Nicolson and Backward
            # Euler
            for i in unroll_if(range(n), unroll_step_element):
                error[i] = proposed_state[i] - (state[i] + base_state[i])

            observables_fn(
                proposed_state,
                parameters,
                proposed_drivers,
                proposed_observables,
                end_time,
            )

            return status

        # no cover: end
        return StepCache(step_fn=step, nonlinear_solver_fn=solver_function)

    @property
    def is_multistage(self) -> bool:
        """Return ``False`` because Crank--Nicolson has one stage."""

        return False

    @property
    def newton_solves_per_step(self) -> int:
        """Return ``2`` for the CN and backward-Euler solves."""
        return 2

    # Class attribute so alias queries need no instance.
    has_error_estimate = True

    @property
    def uses_error(self) -> bool:
        """Return ``True`` because error storage is always allocated.

        Crank--Nicolson always allocates the error buffer.
        """

        return True

    @property
    def threads_per_step(self) -> int:
        """Return the number of threads used per step."""

        return 1

    @property
    def order(self) -> int:
        """Return the classical order of the Crank--Nicolson method."""

        return 2
