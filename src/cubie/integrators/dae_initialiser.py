"""Consistent-initialisation solver factory for DAE systems.

:class:`DAEInitialiser` compiles a one-shot device function that solves
for a consistent state at ``t0`` before the first integration step and
initial save. In ``"brown"`` mode, cubie holds the differential states
fixed and solves for the algebraic states using the ``init_residual``
and ``init_lu_solve`` helpers. In ``"shampine"`` mode, cubie takes one
backward-Euler solve of the initial step size, adjusting all states.
In ``"none"`` mode, or for systems without algebraic constraints, cubie
compiles a no-op function. In both active modes, cubie runs a damped
Newton solver with a direct LU linear solver.

Ported from OrdinaryDiffEq.jl's ``BrownFullBasicInit`` and
``ShampineCollocationInit``: Copyright (c) 2016-2020 ChrisRackauckas,
Yingbo Ma, Julia Computing Inc, and other contributors. MIT; see
THIRD_PARTY_LICENSES.

Published Classes
-----------------
:class:`DAEInitialiserConfig`
    Frozen configuration for the initialiser factory.

:class:`DAEInitialiserCache`
    Cache container holding the compiled initialisation function.

:class:`DAEInitialiser`
    CUDAFactory owning a direct LU linear solver and a correction
    norm, compiling the consistent-initialisation device function.
"""

from typing import Any, Callable, Dict, Optional, Set, Tuple

from attrs import define, field, frozen, validators
from numpy import finfo as np_finfo
from numpy import int32 as np_int32

from cubie.CUDAFactory import (
    CUDAFactory,
    CUDAFactoryConfig,
    CUDADispatcherCache,
    build_config,
)
from cubie._utils import (
    device_function_field,
    getype_validator,
    opt_getype_validator,
    is_device_validator,
    PrecisionDType,
)
from cubie.buffer_registry import buffer_registry
from numba_cuda_mlir.types import int32
from cubie.backend.intrinsics import unroll_if
from cubie._cudasim_extensions import cuda
from cubie.integrators.algorithms.ode_implicitstep import (
    ODEImplicitStep,
)
from cubie.integrators.norms import DIRKCorrectionNorm
from cubie.integrators.step_control.adaptive_step_controller import (
    default_starting_step,
)
from cubie.result_codes import CUBIE_RESULT_CODES

DAE_INITIALISATION_MODES = ("brown", "shampine", "none")
"""Accepted values of the ``dae_initialisation`` setting."""

INIT_NEWTON_MAX_ITERS = 50
"""Fixed Newton iteration cap for the initialisation solve."""

INIT_MAX_BACKTRACKS = 12
"""Halvings tried before a correction is judged non-improving."""


@frozen
class DAEInitialiserConfig(CUDAFactoryConfig):
    """Compile settings for the DAE consistent-initialisation solve.

    Parameters
    ----------
    n_states
        Number of state variables.
    mass_flags
        Per-state mass-diagonal flags as delivered by
        :attr:`~cubie.odesystems.baseODE.BaseODE.mass_diagonal_flags`:
        ``True`` for a differential row, ``False`` for a torn
        algebraic row.
    dae_initialisation
        Initialisation mode: ``"brown"`` corrects only the
        algebraic components; ``"shampine"`` commits one
        backward-Euler solve of the initial step size; ``"none"``
        disables the pass.
    increment_location
        Memory location for the Newton increment buffer.
    dt
        Initial step the user gave, or ``None`` when not given.
    dt_min
        Lower step bound.
    dt_max
        Upper step bound.
    get_solver_helper_fn
        Callable with the ``get_solver_helper`` contract serving
        helper device functions.
    residual_fn
        Mode's residual device function, injected at build time.
    krylov_linear_solver_fn
        Direct-LU solve device function, injected at build time.
    newton_norm_fn
        Correction-norm device function, injected at build time.
    """

    n_states: int = field(default=1, validator=getype_validator(int, 1))
    mass_flags: Tuple[bool, ...] = field(
        default=(),
        validator=validators.deep_iterable(
            validators.instance_of(bool),
            validators.instance_of(tuple),
        ),
    )
    dae_initialisation: str = field(
        default="brown",
        validator=validators.in_(DAE_INITIALISATION_MODES),
    )
    increment_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    _dt: Optional[float] = field(
        default=None, validator=opt_getype_validator(float, 0)
    )
    _dt_min: Optional[float] = field(
        default=None, validator=opt_getype_validator(float, 0)
    )
    _dt_max: Optional[float] = field(
        default=None, validator=opt_getype_validator(float, 0)
    )
    get_solver_helper_fn: Optional[Callable] = field(
        default=None,
        validator=validators.optional(validators.is_callable()),
        eq=False,
    )
    residual_fn: Optional[Callable] = device_function_field()
    krylov_linear_solver_fn: Optional[Callable] = device_function_field()
    newton_norm_fn: Optional[Callable] = device_function_field()

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        if len(self.mass_flags) != self.n_states:
            raise ValueError(
                "mass_flags must carry one flag per state: got "
                f"{len(self.mass_flags)} flags for n_states={self.n_states}."
            )

    @property
    def initial_step(self) -> float:
        """Return the starting step for initialisation.

        Cubie uses ``dt`` when you set it, or the geometric mean of
        ``dt_min`` and ``dt_max`` when ``dt`` is ``None``.
        """
        if self._dt is not None:
            return self.precision(self._dt)
        return self.precision(
            default_starting_step(self._dt_min, self._dt_max)
        )

    @property
    def is_noop(self) -> bool:
        """Return ``True`` when the initialiser compiles to a no-op."""
        return self.dae_initialisation == "none" or all(
            self.mass_flags
        )


@define
class DAEInitialiserCache(CUDADispatcherCache):
    """Hold the compiled consistent-initialisation device function.

    Parameters
    ----------
    initialise_state_fn
        Compiled CUDA device function that corrects the state in place.
    """

    initialise_state_fn: Callable = field(validator=is_device_validator)


class DAEInitialiser(CUDAFactory):
    """Factory for the consistent-initialisation device function.

    This factory owns a direct LU linear solver and a correction norm,
    and compiles a one-shot damped-Newton device function that corrects
    the state at ``t0`` in place.

    Parameters
    ----------
    precision
        Numerical precision for computations.
    n_states
        Number of state variables.
    mass_flags
        Per-state mass-diagonal flags, ``True`` for a differential
        row.
    **kwargs
        Config fields and Newton solver settings, typically the
        algorithm step's ``settings_dict`` passed wholesale. The
        Newton cap is a fixed 50; ``newton_max_iters``, ``None``
        values, and unrecognised keys are ignored.
    """

    settings_keys = frozenset(
        {
            "dae_initialisation",
            "increment_location",
            "dt",
            "newton_atol",
            "newton_rtol",
            "krylov_atol",
            "krylov_rtol",
        }
    )

    @classmethod
    def system_inputs(cls, system: Any) -> Dict[str, Any]:
        """Return initialiser settings from a system object."""
        return dict(
            precision=system.precision,
            n_states=system.sizes.states,
            mass_flags=system.mass_diagonal_flags,
            get_solver_helper_fn=system.get_solver_helper,
        )

    def __init__(
        self,
        precision: PrecisionDType,
        n_states: int,
        mass_flags,
        **kwargs,
    ) -> None:
        super().__init__()

        kwargs = {
            key: value
            for key, value in kwargs.items()
            if value is not None
        }
        # Drop max iters and correction type; the initialiser is always LU.
        child_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key not in ("newton_max_iters", "linear_correction_type")
        }
        self.linear_solver = ODEImplicitStep._construct_linear_solver(
            precision=precision,
            solver_width=n_states,
            norm=None,
            norm_reference="base_state",
            linear_correction_type="lu",
            **child_kwargs,
        )
        self.norm = DIRKCorrectionNorm(
            precision=precision,
            solver_width=n_states,
            n_states=n_states,
            instance_label="newton",
            **child_kwargs,
        )

        config = build_config(
            DAEInitialiserConfig,
            required={
                "precision": precision,
                "n_states": int(n_states),
                "mass_flags": tuple(mass_flags),
            },
            **kwargs,
        )
        self.setup_compile_settings(config)
        self.register_buffers()
        self.build_solver_helpers()

    def register_buffers(self) -> None:
        """Register solve buffers and the linear-solver footprint."""
        config = self.compile_settings
        size = 0 if config.is_noop else config.n_states
        counter_size = 0 if config.is_noop else 1
        buffer_registry.clear_own(self)
        buffer_registry.register(
            "init_increment",
            self,
            size,
            config.increment_location,
        )
        buffer_registry.register("init_delta", self, size, "local")
        buffer_registry.register("init_residual", self, size, "local")
        buffer_registry.register("init_base", self, size, "local")
        buffer_registry.register(
            "init_lin_iters",
            self,
            counter_size,
            "local",
            dtype=np_int32,
        )
        if not config.is_noop:
            buffer_registry.register_child(
                self, self.linear_solver, name="linear_solver"
            )

    def build_solver_helpers(self) -> None:
        """Wire the mode's residual and LU solve into the solve."""
        config = self.compile_settings
        if config.is_noop:
            return

        get_fn = config.get_solver_helper_fn
        if config.dae_initialisation == "brown":
            residual = get_fn("init_residual").device_function
            lu_result = get_fn("init_lu_solve")
        else:
            request_kwargs = {"operator_beta": 1.0, "operator_gamma": 1.0}
            residual = get_fn(
                "residual", **request_kwargs
            ).device_function
            lu_result = get_fn("lu_solve", **request_kwargs)

        self.linear_solver.update(
            lu_solve_fn=lu_result.device_function,
            lu_nnz=lu_result.lu_nnz,
        )
        self.update_compile_settings(
            {
                "residual_fn": residual,
                "krylov_linear_solver_fn": (
                    self.linear_solver.device_function
                ),
                "newton_norm_fn": self.norm.device_function,
            }
        )

    def build(self) -> DAEInitialiserCache:
        """Compile the initialisation device function.

        Returns
        -------
        DAEInitialiserCache
            Cache holding the compiled device function.
        """
        if self.compile_settings.is_noop:
            # no cover: start
            @cuda.jit(device=True, inline=True, **self.jit_kwargs)
            def initialise_state_fn(
                state,
                parameters,
                drivers,
                t,
                shared_scratch,
                persistent_scratch,
                counters,
            ):
                """No-op initialisation for disabled or non-DAE runs."""
                return int32(0)

            # no cover: end
            return DAEInitialiserCache(
                initialise_state_fn=initialise_state_fn
            )

        config = self.compile_settings
        residual_fn = config.residual_fn
        linear_solver_fn = config.krylov_linear_solver_fn
        norm_fn = config.newton_norm_fn
        numba_precision = config.numba_precision
        h = numba_precision(config.initial_step)
        n = int32(config.n_states)
        unroll_solver_element = config.unroll.unroll_solver_element
        unroll_newton_exits = config.unroll.unroll_newton_exits
        max_iters = int32(INIT_NEWTON_MAX_ITERS)
        max_backtracks = int32(INIT_MAX_BACKTRACKS)
        typed_zero = numba_precision(0.0)
        typed_one = numba_precision(1.0)
        typed_half = numba_precision(0.5)
        typed_huge = numba_precision(float(np_finfo(config.precision).max))
        success = int32(CUBIE_RESULT_CODES.SUCCESS)
        max_iters_exceeded = int32(
            CUBIE_RESULT_CODES.MAX_NEWTON_ITERATIONS_EXCEEDED
        )
        newton_divergence = int32(CUBIE_RESULT_CODES.NEWTON_DIVERGENCE)
        dae_init_failed = int32(
            CUBIE_RESULT_CODES.DAE_INITIALISATION_FAILED
        )

        get_alloc = buffer_registry.get_allocator
        alloc_increment = get_alloc("init_increment", self, zero=True)
        alloc_delta = get_alloc("init_delta", self)
        alloc_residual = get_alloc("init_residual", self)
        alloc_base = get_alloc("init_base", self)
        alloc_lin_iters = get_alloc("init_lin_iters", self)
        alloc_lin_shared, alloc_lin_persistent = (
            buffer_registry.get_child_allocators(
                self, self.linear_solver, name="linear_solver"
            )
        )

        # no cover: start
        @cuda.jit(device=True, inline=True, **self.jit_kwargs)
        def initialise_state_fn(
            state,
            parameters,
            drivers,
            t,
            shared_scratch,
            persistent_scratch,
            counters,
        ):
            """Solve for a consistent t0 state; commit on convergence."""
            increment = alloc_increment(
                shared_scratch, persistent_scratch
            )
            delta = alloc_delta(shared_scratch, persistent_scratch)
            residual = alloc_residual(
                shared_scratch, persistent_scratch
            )
            base = alloc_base(shared_scratch, persistent_scratch)
            lin_iters = alloc_lin_iters(
                shared_scratch, persistent_scratch
            )
            lin_shared = alloc_lin_shared(
                shared_scratch, persistent_scratch
            )
            lin_persistent = alloc_lin_persistent(
                shared_scratch, persistent_scratch
            )

            residual_fn(
                increment,
                parameters,
                drivers,
                t,
                h,
                typed_one,
                state,
                residual,
            )
            residual_norm2 = typed_zero
            for i in unroll_if(range(n), unroll_solver_element):
                residual_norm2 += residual[i] * residual[i]
                residual[i] = -residual[i]

            converged = False
            failed = False
            last_lin_status = success
            iters_count = int32(0)
            total_lin_iters = int32(0)
            mask = cuda.activemask()
            for _ in unroll_if(range(max_iters), unroll_newton_exits):
                if cuda.all_sync(mask, converged | failed):
                    break
                active = (not converged) & (not failed)

                for i in unroll_if(range(n), unroll_solver_element):
                    delta[i] = typed_zero
                lin_iters[0] = int32(0)
                lin_status = linear_solver_fn(
                    increment,
                    parameters,
                    drivers,
                    state,
                    increment,
                    t,
                    h,
                    typed_one,
                    residual,
                    delta,
                    lin_shared,
                    lin_persistent,
                    lin_iters,
                )
                judged = active & (lin_status == success)
                last_lin_status = cuda.selp(
                    active, lin_status, last_lin_status
                )
                iters_count = cuda.selp(
                    active, int32(iters_count + int32(1)), iters_count
                )
                total_lin_iters += cuda.selp(
                    active, lin_iters[0], int32(0)
                )

                norm2_dz = norm_fn(
                    delta, increment, state, state, typed_one
                )
                nonfinite = not (norm2_dz <= typed_huge)
                # A full step below tolerance commits directly.
                small_step = (
                    judged & (not nonfinite) & (norm2_dz < typed_one)
                )
                if small_step:
                    for i in unroll_if(range(n), unroll_solver_element):
                        increment[i] = increment[i] + delta[i]

                # Halve the step until the residual norm improves.
                for i in unroll_if(range(n), unroll_solver_element):
                    base[i] = increment[i]
                found_step = False
                step_scale = typed_one
                alpha = typed_one
                for _backtrack in unroll_if(
                    range(max_backtracks), unroll_newton_exits
                ):
                    active_bt = (
                        judged
                        & (not nonfinite)
                        & (not small_step)
                        & (not found_step)
                    )
                    if not cuda.any_sync(mask, active_bt):
                        break
                    if active_bt:
                        for i in unroll_if(range(n), unroll_solver_element):
                            increment[i] = (
                                base[i] + alpha * delta[i]
                            )
                        residual_fn(
                            increment,
                            parameters,
                            drivers,
                            t,
                            h,
                            typed_one,
                            state,
                            residual,
                        )
                        trial_norm2 = typed_zero
                        for i in unroll_if(range(n), unroll_solver_element):
                            trial_norm2 += (
                                residual[i] * residual[i]
                            )
                        if trial_norm2 < residual_norm2:
                            for i in unroll_if(range(n), unroll_solver_element):
                                residual[i] = -residual[i]
                            residual_norm2 = trial_norm2
                            step_scale = alpha
                            found_step = True
                    alpha *= typed_half

                backtrack_failed = (
                    judged
                    & (not nonfinite)
                    & (not small_step)
                    & (not found_step)
                )
                if backtrack_failed:
                    for i in unroll_if(range(n), unroll_solver_element):
                        increment[i] = base[i]

                converged = converged | small_step | (
                    found_step
                    & (
                        step_scale * step_scale * norm2_dz
                        < typed_one
                    )
                )
                failed = failed | (
                    active
                    & (
                        nonfinite
                        | (lin_status != success)
                        | backtrack_failed
                    )
                )

            fail_bits = cuda.selp(
                failed, newton_divergence, max_iters_exceeded
            )
            fail_bits = cuda.selp(
                last_lin_status != success,
                int32(fail_bits | last_lin_status),
                fail_bits,
            )
            counters[0] += iters_count
            counters[1] += total_lin_iters

            # Differential increments are exactly zero; commit all.
            for i in unroll_if(range(n), unroll_solver_element):
                state[i] = state[i] + cuda.selp(
                    converged, increment[i], typed_zero
                )
            return cuda.selp(
                converged,
                int32(0),
                int32(fail_bits | dae_init_failed),
            )

        # no cover: end
        return DAEInitialiserCache(initialise_state_fn=initialise_state_fn)

    def _update(self, updates: Dict[str, Any], silent: bool) -> Set[str]:
        """Update the linear solver, norm, and initialiser settings.

        Parameters
        ----------
        updates
            Mapping of setting names to new values.
        silent
            Whether :meth:`update` ignores unrecognised names.

        Returns
        -------
        set[str]
            Setting names recognised by the linear solver, norm,
            initialiser configuration, and buffer registry.

        Notes
        -----
        This factory omits ``newton_max_iters`` and
        ``linear_correction_type`` when updating child factories, maps
        ``n_states`` to ``solver_width``, and rebuilds solver helpers
        whenever it recognises any setting.
        """
        # Drop max iters and correction type; the initialiser is always LU.
        child_updates = {
            key: value
            for key, value in updates.items()
            if key not in ("newton_max_iters", "linear_correction_type")
        }
        if "n_states" in updates:
            child_updates["solver_width"] = updates["n_states"]
        recognized = self.linear_solver.update(child_updates, silent=True)
        recognized |= self.norm.update(child_updates, silent=True)
        recognized |= self.update_compile_settings(updates, silent=True)
        recognized |= buffer_registry.update(
            self, updates_dict=updates, silent=True
        )
        self.register_buffers()
        if recognized:
            self.build_solver_helpers()
        return recognized

    @property
    def device_function(self) -> Callable:
        """Return the compiled initialisation device function."""
        return self.get_cached_output("initialise_state_fn")

    @property
    def dae_initialisation(self) -> str:
        """Return the configured initialisation mode."""
        return self.compile_settings.dae_initialisation

    @property
    def is_noop(self) -> bool:
        """Return whether the compiled solve is a no-op."""
        return self.compile_settings.is_noop

    @property
    def newton_max_iters(self) -> int:
        """Return the fixed Newton iteration cap."""
        return INIT_NEWTON_MAX_ITERS

    @property
    def get_solver_helper_fn(self) -> Optional[Callable]:
        """Return the helper getter wired into the initialiser."""
        return self.compile_settings.get_solver_helper_fn
