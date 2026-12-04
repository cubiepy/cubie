"""Newton--Krylov nonlinear solver factory for implicit integrators.

Cubie wraps a linear solver from
:mod:`cubie.integrators.matrix_free_solvers.linear_solver_base` to
build CUDA device functions for nonlinear implicit stage solves. Cubie
accepts a solve when the warm-started contraction estimate bounds the
remaining error below tolerance, or when an update stops contracting
while already within tolerance. Cubie exits early if an update norm is
non-finite.

Published Classes
-----------------
:class:`NewtonKrylovConfig`
    Attrs configuration for the Newton--Krylov solver factory.

:class:`NewtonKrylovCache`
    Cache container holding the compiled Newton--Krylov device
    function.

:class:`NewtonKrylov`
    Factory that compiles a Newton--Krylov nonlinear solver wrapping a
    :class:`LinearSolverBase`.

See Also
--------
:class:`MatrixFreeSolver`
    Parent factory providing norm and tolerance management.
:class:`LinearSolverBase`
    Inner linear solver used for each Newton update.
:mod:`cubie.integrators.algorithms.ode_implicitstep`
    Implicit step base class that builds :class:`NewtonKrylov`
    instances.
"""

from math import sqrt as math_sqrt
from typing import Callable, Optional, Set, Dict, Any

from attrs import define, field, validators, frozen
from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda
from numpy import finfo as np_finfo
from numpy import int32 as np_int32
from numpy import ndarray

from cubie._utils import (
    device_function_field,
    inrangetype_validator,
    is_device_validator,
    PrecisionDType,
)
from cubie.integrators.matrix_free_solvers.base_solver import (
    MatrixFreeSolverConfig,
    MatrixFreeSolver,
)
from cubie.buffer_registry import buffer_registry
from cubie.CUDAFactory import (
    CUDADispatcherCache,
    build_config,
)
from cubie.backend.intrinsics import unroll_if
from cubie.result_codes import CUBIE_RESULT_CODES

from cubie.integrators.matrix_free_solvers.linear_solver_base import (
    LinearSolverBase,
)
from cubie.integrators.norms import CorrectionNorm, DIRKCorrectionNorm


@frozen
class NewtonKrylovConfig(MatrixFreeSolverConfig):
    """Configuration for :class:`NewtonKrylov` solver compilation.

    Parameters
    ----------
    precision : PrecisionDType
        Floating-point precision for device calculations.
    solver_width : int, default=0
        Length of the nonlinear solver vector (must be at least ``1``).
    max_iters : int, default=8
        Maximum Newton iterations per nonlinear solve.
    use_cached_auxiliaries : bool, default=False
        Whether cubie evaluates the linear solver at ``step_start``
        using cached Jacobian auxiliaries (inexact Newton).
    norm_fn : Callable, optional
        Compiled correction norm device function for convergence
        checks.
    residual_fn : Callable, optional
        Device function evaluating the nonlinear stage residual.
    krylov_linear_solver_fn : Callable, optional
        Compiled inner linear solver device function.
    delta_location : {"local", "shared"}, default="local"
        Memory location for the Newton update buffer.
    residual_location : {"local", "shared"}, default="local"
        Memory location for the nonlinear residual buffer.
    krylov_iters_local_location : {"local", "shared"}, default="local"
        Memory location for the single-element linear iteration counter
        buffer.
    prev_theta_location : {"local", "shared"}, default="local"
        Memory location for the persistent contraction-estimate buffer.

    Notes
    -----
    Cubie stores ``newton_atol`` and ``newton_rtol`` on the solver's
    :class:`~cubie.integrators.norms.CorrectionNorm`, which you can
    read through :attr:`NewtonKrylov.newton_atol` and
    :attr:`NewtonKrylov.newton_rtol`.
    """

    #: Maximum Newton iterations per nonlinear solve.
    max_iters: int = field(
        default=8,
        validator=inrangetype_validator(int, 1, 32767),
        metadata={"prefixed": True},
    )
    #: Whether cubie solves at ``step_start`` with cached auxiliaries.
    use_cached_auxiliaries: bool = field(default=False)
    #: Device function evaluating the nonlinear stage residual.
    residual_fn: Optional[Callable] = device_function_field()
    #: Compiled inner linear solver device function.
    krylov_linear_solver_fn: Optional[Callable] = device_function_field()
    #: Memory location for the Newton update buffer.
    delta_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    #: Memory location for the nonlinear residual buffer.
    residual_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    #: Memory location for the single-element linear iteration counter.
    krylov_iters_local_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    #: Memory location for the persistent contraction-estimate buffer.
    prev_theta_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )


@define
class NewtonKrylovCache(CUDADispatcherCache):
    """Cache container for a compiled Newton--Krylov device function.

    Parameters
    ----------
    nonlinear_solver_fn : Callable
        Compiled CUDA device function that solves one nonlinear system.
    """

    #: Compiled CUDA device function that solves one nonlinear system.
    nonlinear_solver_fn: Callable = field(validator=is_device_validator)


class NewtonKrylov(MatrixFreeSolver):
    """Factory for Newton--Krylov nonlinear solver device functions.

    Cubie wraps an inner linear solver from
    :mod:`cubie.integrators.matrix_free_solvers.linear_solver_base` to
    compute each Newton update.

    Parameters
    ----------
    precision : PrecisionDType
        Floating-point precision for device calculations.
    solver_width : int
        Length of the nonlinear solver vector.
    linear_solver : LinearSolverBase
        Inner linear solver built with ``zero_initial_guess=True``.
    norm : CorrectionNorm, optional
        Correction norm factory. If you omit it, cubie creates a
        :class:`~cubie.integrators.norms.DIRKCorrectionNorm`.
    **kwargs
        Settings forwarded to :class:`NewtonKrylovConfig` and the norm
        factory, including ``newton_atol``, ``newton_rtol``, and
        ``newton_max_iters``.
    """

    def __init__(
        self,
        precision: PrecisionDType,
        solver_width: int,
        linear_solver: LinearSolverBase,
        norm: Optional[CorrectionNorm] = None,
        **kwargs,
    ) -> None:
        """Initialise the Newton--Krylov solver factory.

        Parameters
        ----------
        precision : PrecisionDType
            Floating-point precision for device calculations.
        solver_width : int
            Length of the nonlinear solver vector.
        linear_solver : LinearSolverBase
            Inner linear solver built with ``zero_initial_guess=True``.
        norm : CorrectionNorm, optional
            Correction norm factory. Defaults to DIRK scaling.
        **kwargs
            Settings forwarded to :class:`NewtonKrylovConfig` and the
            norm factory.
        """

        if norm is None:
            norm = DIRKCorrectionNorm(
                precision=precision,
                solver_width=solver_width,
                n_states=solver_width,
                instance_label="newton",
                **kwargs,
            )
        super().__init__(
            precision=precision,
            solver_type="newton",
            solver_width=solver_width,
            norm=norm,
            **kwargs,
        )

        config = build_config(
            NewtonKrylovConfig,
            required={
                "precision": precision,
                "solver_width": solver_width,
                "newton_norm_fn": self.norm.device_function,
            },
            instance_label="newton",
            **kwargs,
        )

        self.linear_solver = linear_solver
        self._require_child_zero_guess()
        self.setup_compile_settings(config)

        self.register_buffers()

    def _require_child_zero_guess(self) -> None:
        """Require a linear solver built with ``zero_initial_guess``."""
        if not self.linear_solver.compile_settings.zero_initial_guess:
            raise ValueError(
                "NewtonKrylov requires a linear solver constructed "
                "with zero_initial_guess=True."
            )

    def register_buffers(self) -> None:
        """Register Newton buffers and the child linear solver."""
        config = self.compile_settings

        buffer_registry.register(
            "delta", self, config.solver_width, config.delta_location
        )
        buffer_registry.register(
            "residual",
            self,
            config.solver_width,
            config.residual_location,
        )
        buffer_registry.register(
            "krylov_iters_local",
            self,
            1,
            config.krylov_iters_local_location,
            dtype=np_int32,
        )
        # Persist the warm-started contraction estimate across solves.
        buffer_registry.register(
            "prev_theta",
            self,
            1,
            config.prev_theta_location,
            persistent=True,
        )
        # Register the linear solver as a child at init so clear_parent
        # cascades reach it before build refreshes the sizes.
        buffer_registry.register_child(
            self, self.linear_solver, name="linear_solver"
        )

    def build(self) -> NewtonKrylovCache:
        """Compile and cache the Newton--Krylov device function.

        Returns
        -------
        NewtonKrylovCache
            Container holding the compiled nonlinear solver device
            function.
        """
        config = self.compile_settings

        # Capture injected device callbacks.
        residual_fn = config.residual_fn
        linear_solver_fn = config.krylov_linear_solver_fn
        correction_norm_fn = config.norm_fn

        n = config.solver_width
        max_iters = int32(config.max_iters)

        numba_precision = config.numba_precision
        typed_zero = numba_precision(0.0)
        typed_one = numba_precision(1.0)
        success = int32(CUBIE_RESULT_CODES.SUCCESS)
        max_newton_iters_exceeded = int32(
            CUBIE_RESULT_CODES.MAX_NEWTON_ITERATIONS_EXCEEDED
        )
        newton_divergence = int32(CUBIE_RESULT_CODES.NEWTON_DIVERGENCE)
        # Comparing <= typed_huge returns False for inf and NaN.
        typed_huge = numba_precision(float(np_finfo(config.precision).max))
        # Acceptance bound on eta * ||dz||.
        kappa = numba_precision(0.01)
        # First-iteration acceptance bound on ||dz||.
        first_iteration_bound = numba_precision(1.0e-5)
        # Floor the contraction estimate against rapid decay.
        theta_decay = numba_precision(0.3)
        # Contraction ratio above which cubie flags divergence.
        theta_divergence_bound = numba_precision(2.0)
        n_val = int32(n)
        unroll_solver_element = config.unroll.unroll_solver_element
        unroll_newton_exits = config.unroll.unroll_newton_exits

        # Fetch scratch buffer allocators.
        get_alloc = buffer_registry.get_allocator
        alloc_delta = get_alloc("delta", self)
        alloc_residual = get_alloc("residual", self)
        alloc_krylov_iters_local = get_alloc("krylov_iters_local", self)
        alloc_prev_theta = get_alloc("prev_theta", self)

        # Fetch child allocators under a fixed name so replacing the
        # linear solver keeps registration idempotent.
        alloc_lin_shared, alloc_lin_persistent = (
            buffer_registry.get_child_allocators(
                self, self.linear_solver, name="linear_solver"
            )
        )

        use_cached_auxiliaries = config.use_cached_auxiliaries

        # no cover: start
        @cuda.jit(device=True, inline=True, **self.jit_kwargs)
        def nonlinear_solver_fn(
            stage_increment,
            parameters,
            drivers,
            cached_aux,
            t,
            h,
            a_ij,
            base_state,
            step_start,
            shared_scratch,
            persistent_scratch,
            counters,
        ):
            """Solve the nonlinear stage system in place.

            Parameters
            ----------
            stage_increment
                Initial stage increment guess, updated in place with
                the converged solution.
            parameters
                Model parameters forwarded to the residual and linear
                solver.
            drivers
                External drivers forwarded to the residual and linear
                solver.
            cached_aux
                Cached Jacobian auxiliaries or precomputed LU factors.
            t
                Stage evaluation time.
            h
                Step size.
            a_ij
                Tableau stage coefficient.
            base_state
                Stage base state passed to the residual and linear
                solver.
            step_start
                State at the start of the integration step.
            shared_scratch
                Shared scratch memory pool.
            persistent_scratch
                Persistent local scratch memory pool.
            counters
                Length-2 ``int32`` array accumulating Newton iterations
                in entry ``0`` and linear iterations in entry ``1``.

            Returns
            -------
            int32
                Bit-flag status word from
                :class:`~cubie.result_codes.CUBIE_RESULT_CODES`.
            """

            # Allocate scratch vectors from the buffer registry.
            delta = alloc_delta(shared_scratch, persistent_scratch)
            residual = alloc_residual(shared_scratch, persistent_scratch)
            prev_theta_store = alloc_prev_theta(
                shared_scratch, persistent_scratch
            )
            lin_shared = alloc_lin_shared(shared_scratch, persistent_scratch)
            lin_persistent = alloc_lin_persistent(
                shared_scratch, persistent_scratch
            )
            krylov_iters_local = alloc_krylov_iters_local(
                shared_scratch, persistent_scratch
            )

            # Warm-start theta from persistent scratch. Callers zero
            # persistent scratch before the first solve, so 0 maps to
            # 1.0.
            stored_theta = prev_theta_store[0]
            prev_theta = cuda.selp(
                stored_theta > typed_zero, stored_theta, typed_one
            )

            # Track the previous full-step correction norm. Zero means
            # no contraction history is available yet.
            ndz_prev = typed_zero

            converged = False
            failed = False
            diverged = False

            # Track the latest active iteration's linear status.
            last_lin_status = success

            iters_count = int32(0)
            total_krylov_iters = int32(0)
            iteration = int32(0)
            mask = cuda.activemask()
            for _ in unroll_if(range(max_iters), unroll_newton_exits):
                if cuda.all_sync(mask, converged | failed):
                    break
                iteration += int32(1)
                active = (not converged) & (not failed)

                residual_fn(
                    stage_increment,
                    parameters,
                    drivers,
                    t,
                    h,
                    a_ij,
                    base_state,
                    residual,
                )
                for i in unroll_if(range(n_val), unroll_solver_element):
                    residual[i] = -residual[i]
                    delta[i] = typed_zero

                krylov_iters_local[0] = int32(0)
                # Evaluate frozen-Jacobian linear solves at step_start.
                if use_cached_auxiliaries:
                    solve_state = step_start
                else:
                    solve_state = stage_increment
                lin_status = linear_solver_fn(
                    solve_state,
                    parameters,
                    drivers,
                    base_state,
                    cached_aux,
                    t,
                    h,
                    a_ij,
                    residual,
                    delta,
                    lin_shared,
                    lin_persistent,
                    krylov_iters_local,
                )

                total_krylov_iters += cuda.selp(
                    active, krylov_iters_local[0], int32(0)
                )
                last_lin_status = cuda.selp(
                    active, lin_status, last_lin_status
                )
                iters_count = cuda.selp(
                    active, int32(iters_count + int32(1)), iters_count
                )

                norm2_dz = correction_norm_fn(
                    delta,
                    stage_increment,
                    base_state,
                    step_start,
                    a_ij,
                )
                ndz = numba_precision(math_sqrt(norm2_dz))

                # Skip committing and updating contraction history when
                # the linear solve fails.
                judged = active & (lin_status == success)
                history = ndz_prev > typed_zero
                ndz_prev_safe = cuda.selp(history, ndz_prev, typed_one)
                theta = cuda.selp(
                    history,
                    max(theta_decay * prev_theta, ndz / ndz_prev_safe),
                    prev_theta,
                )
                small_first_step = (iteration == int32(1)) & (
                    ndz < first_iteration_bound
                )
                eta_accept = (theta < typed_one) & (
                    theta * ndz < kappa * (typed_one - theta)
                )

                # Flag growing theta and exit on non-finite norms.
                nonfinite = judged & (not (norm2_dz <= typed_huge))
                diverged = diverged | (
                    judged
                    & history
                    & (theta > theta_divergence_bound)
                    & (ndz > typed_one)
                )
                # Accept a non-contracting update already under 1.0.
                converged_floor = (
                    judged
                    & history
                    & (ndz >= ndz_prev)
                    & (ndz <= typed_one)
                )
                failed = failed | nonfinite

                commit = (
                    judged
                    & (not nonfinite)
                    & (not converged_floor)
                )
                for i in unroll_if(range(n_val), unroll_solver_element):
                    stage_increment[i] = cuda.selp(
                        commit,
                        stage_increment[i] + delta[i],
                        stage_increment[i],
                    )
                converged = (
                    converged
                    | converged_floor
                    | (commit & (eta_accept | small_first_step))
                )
                ndz_prev = cuda.selp(commit, ndz, typed_zero)
                prev_theta = cuda.selp(judged & history, theta, prev_theta)

            # Save clamped contraction history, or reset to 1 on fail.
            prev_theta_store[0] = cuda.selp(
                converged, min(prev_theta, typed_one), typed_one
            )

            fail_bits = cuda.selp(failed, int32(0), max_newton_iters_exceeded)
            fail_bits = cuda.selp(
                failed | diverged,
                int32(fail_bits | newton_divergence),
                fail_bits,
            )
            fail_bits = cuda.selp(
                last_lin_status != success,
                int32(fail_bits | last_lin_status),
                fail_bits,
            )
            final_status = cuda.selp(converged, success, fail_bits)

            counters[0] += iters_count
            counters[1] += total_krylov_iters

            return final_status

        # no cover: end
        return NewtonKrylovCache(nonlinear_solver_fn=nonlinear_solver_fn)

    def _update(self, updates: Dict[str, Any], silent: bool) -> Set[str]:
        """Update the child linear solver, Newton settings, and buffers.

        Cubie inserts the recompiled ``krylov_linear_solver_fn`` into
        ``updates`` before updating Newton compile settings.

        Parameters
        ----------
        updates : dict of str to Any
            Mapping of setting names to new values.
        silent : bool
            Whether :meth:`update` ignores unrecognised setting names.

        Returns
        -------
        set of str
            Setting names recognised by the linear solver, norm, Newton
            config, or buffer registry.
        """
        # Verify any replaced linear solver before compiling it.
        self._require_child_zero_guess()
        recognized = self.linear_solver.update(updates, silent=True)
        updates["krylov_linear_solver_fn"] = (
            self.linear_solver.device_function
        )
        recognized |= super()._update(updates, silent)
        recognized |= buffer_registry.update(
            self, updates_dict=updates, silent=True
        )
        self.register_buffers()
        return recognized

    @property
    def device_function(self) -> Callable:
        """Return the cached Newton--Krylov solver device function."""
        return self.get_cached_output("nonlinear_solver_fn")

    @property
    def newton_atol(self) -> ndarray:
        """Return the Newton absolute tolerance array."""
        return self.norm.atol

    @property
    def newton_rtol(self) -> ndarray:
        """Return the Newton relative tolerance array."""
        return self.norm.rtol

    @property
    def newton_max_iters(self) -> int:
        """Return the maximum number of Newton iterations."""
        return self.max_iters

    @property
    def krylov_atol(self) -> ndarray:
        """Return the Krylov absolute tolerance array."""
        return self.linear_solver.atol

    @property
    def krylov_rtol(self) -> ndarray:
        """Return the Krylov relative tolerance array."""
        return self.linear_solver.rtol

    @property
    def krylov_max_iters(self) -> int:
        """Return the maximum number of linear iterations."""
        return self.linear_solver.max_iters

    @property
    def krylov_residual_reduction(self) -> Optional[float]:
        """Return the relative stopping factor, or ``None``.

        Returns
        -------
        float or None
            Relative residual reduction factor when cubie uses an
            iterative linear solver, or ``None`` when cubie uses a
            direct linear solver.
        """
        return self.linear_solver.krylov_residual_reduction

    @property
    def krylov_residual_floor(self) -> Optional[float]:
        """Return the weighted-residual floor, or ``None``.

        Returns
        -------
        float or None
            Weighted-residual stopping floor when cubie uses an
            iterative linear solver, or ``None`` when cubie uses a
            direct linear solver.
        """
        return self.linear_solver.krylov_residual_floor

    @property
    def linear_correction_type(self) -> str:
        """Return the inner linear solver's correction strategy."""
        return self.linear_solver.linear_correction_type
