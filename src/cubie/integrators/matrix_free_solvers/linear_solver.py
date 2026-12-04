"""Matrix-free preconditioned MR and SD linear solver factory.

Cubie builds CUDA device functions that run steepest-descent or
minimal-residual iterations without forming a Jacobian matrix. Callers
supply operator and optional preconditioner device callbacks.

Published Classes
-----------------
:class:`MRLinearSolverConfig`
    Attrs configuration for the MR/SD linear solver factory.

:class:`MRLinearSolver`
    Factory that compiles a preconditioned steepest-descent or
    minimal-residual linear solver for implicit and Rosenbrock-W steps.

See Also
--------
:class:`IterativeLinearSolverBase`
    Abstract parent providing shared iterative linear-solver plumbing.
:class:`~cubie.integrators.matrix_free_solvers.NewtonKrylov`
    Newton--Krylov solver that wraps a linear solver.
:mod:`cubie.integrators.algorithms.ode_implicitstep`
    Implicit step base class that builds linear solver instances.
"""

from math import sqrt as math_sqrt

from attrs import field, validators, frozen
from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda, fmin
from cubie.backend.intrinsics import unroll_if

from cubie._utils import PrecisionDType
from cubie.integrators.matrix_free_solvers.linear_solver_base import (
    IterativeLinearSolverConfig,
    IterativeLinearSolverBase,
    LinearSolverCache,
)
from cubie.buffer_registry import buffer_registry
from cubie.result_codes import CUBIE_RESULT_CODES


@frozen
class MRLinearSolverConfig(IterativeLinearSolverConfig):
    """Configuration for :class:`MRLinearSolver` compilation.

    Parameters
    ----------
    linear_correction_type : str, default="minimal_residual"
        Line-search strategy: ``"minimal_residual"`` or
        ``"steepest_descent"``.
    """

    #: Line-search strategy (minimal residual or steepest descent).
    linear_correction_type: str = field(
        default="minimal_residual",
        validator=validators.in_(["steepest_descent", "minimal_residual"]),
    )

    def __attrs_post_init__(self):
        """Validate base configuration fields after initialisation."""
        super().__attrs_post_init__()


class MRLinearSolver(IterativeLinearSolverBase):
    """Factory for MR/SD linear solver device functions.

    Cubie compiles steepest-descent or minimal-residual iterations to
    solve linear systems using only matrix--vector products.

    Parameters
    ----------
    precision : PrecisionDType
        Floating-point precision for device calculations.
    solver_width : int
        Length of the residual and search-direction vectors.
    **kwargs
        Settings forwarded to :class:`MRLinearSolverConfig` and the
        norm factory.
    """

    def __init__(
        self,
        precision: PrecisionDType,
        solver_width: int,
        **kwargs,
    ) -> None:
        """Initialise the MR/SD linear solver factory.

        Parameters
        ----------
        precision : PrecisionDType
            Floating-point precision for device calculations.
        solver_width : int
            Length of the residual and search-direction vectors.
        **kwargs
            Settings forwarded to :class:`MRLinearSolverConfig` and the
            norm factory.
        """
        super().__init__(
            config_class=MRLinearSolverConfig,
            precision=precision,
            solver_width=solver_width,
            **kwargs,
        )

    def register_buffers(self) -> None:
        """Register MR/SD scratch buffers with ``buffer_registry``."""
        config = self.compile_settings
        buffer_registry.register(
            "preconditioned_vec",
            self,
            config.solver_width,
            config.preconditioned_vec_location,
        )
        buffer_registry.register(
            "temp",
            self,
            config.solver_width,
            config.temp_location,
        )

    @property
    def linear_correction_type(self) -> str:
        """Return the configured line-search strategy."""
        return self.compile_settings.linear_correction_type

    def build(self) -> LinearSolverCache:
        """Compile and cache the MR/SD linear solver device function.

        Returns
        -------
        LinearSolverCache
            Container holding the compiled linear solver device
            function.
        """
        config = self.compile_settings

        # Capture injected device callbacks.
        operator_apply_fn = config.operator_apply_fn
        preconditioner = config.preconditioner_fn
        scaled_norm_fn = config.norm_fn

        # Capture scalar compile settings.
        n = config.solver_width
        linear_correction_type = config.linear_correction_type
        max_iters = config.max_iters
        jit_kwargs = self.jit_kwargs

        # Resolve compile-time branch flags.
        sd_flag = linear_correction_type == "steepest_descent"
        mr_flag = linear_correction_type == "minimal_residual"
        preconditioned = preconditioner is not None
        zero_initial_guess = config.zero_initial_guess
        reference_is_state = config.norm_reference == "state"

        # Cast compile-time constants to device types.
        n_val = int32(n)
        unroll_solver_element = config.unroll.unroll_solver_element
        unroll_krylov_exits = config.unroll.unroll_krylov_exits
        max_iters_val = int32(max_iters)
        precision_numba = config.numba_precision
        typed_zero = precision_numba(0.0)
        typed_reduction = config.residual_reduction
        typed_floor = config.residual_floor
        typed_largest = config.largest_finite
        success = int32(CUBIE_RESULT_CODES.SUCCESS)
        max_linear_iters_exceeded = int32(
            CUBIE_RESULT_CODES.MAX_LINEAR_ITERATIONS_EXCEEDED
        )

        # Fetch scratch buffer allocators.
        get_alloc = buffer_registry.get_allocator
        alloc_precond = get_alloc("preconditioned_vec", self)
        alloc_temp = get_alloc("temp", self)

        # no cover: start
        # Bind the norm scaling reference at compile time.
        if reference_is_state:
            @cuda.jit(device=True, inline=True, **jit_kwargs)
            def weighted_norm(values, state, base_state):
                """Return the scaled norm against ``state``."""
                return scaled_norm_fn(values, state)
        else:
            @cuda.jit(device=True, inline=True, **jit_kwargs)
            def weighted_norm(values, state, base_state):
                """Return the scaled norm against ``base_state``."""
                return scaled_norm_fn(values, base_state)
        # no cover: end

        # no cover: start
        @cuda.jit(
            device=True,
            inline=True,
            **jit_kwargs,
        )
        def linear_solver(
            state,
            parameters,
            drivers,
            base_state,
            cached_aux,
            t,
            h,
            a_ij,
            rhs,
            x,
            shared,
            persistent_local,
            krylov_iters_out,
        ):
            """Run one preconditioned SD or MR linear solve.

            Cubie overwrites ``rhs`` with the final residual and ``x``
            with the solution.

            Parameters
            ----------
            state
                State vector forwarded to the operator and
                preconditioner.
            parameters
                Model parameters forwarded to the operator and
                preconditioner.
            drivers
                External drivers forwarded to the operator and
                preconditioner.
            base_state
                Base state for stage-level operators.
            cached_aux
                Cached auxiliary values, which may have length zero.
            t
                Stage evaluation time.
            h
                Step size.
            a_ij
                Tableau stage coefficient.
            rhs
                Right-hand side vector, overwritten with the running
                residual.
            x
                Initial guess vector, overwritten with the solution.
            shared
                Shared scratch memory pool.
            persistent_local
                Persistent local scratch memory pool.
            krylov_iters_out
                Single-element ``int32`` array receiving the iteration
                count.

            Returns
            -------
            int32
                ``0`` on convergence, or ``4`` when cubie reaches
                ``max_iters`` without converging.
            """

            # Allocate scratch vectors from the buffer registry.
            preconditioned_vec = alloc_precond(shared, persistent_local)
            temp = alloc_temp(shared, persistent_local)

            # Target ||r|| <= floor + reduction * ||b||.
            rhs_norm2 = weighted_norm(rhs, state, base_state)
            tol = typed_floor + typed_reduction * precision_numba(
                math_sqrt(rhs_norm2)
            )
            tol2 = fmin(tol * tol, typed_largest)

            if zero_initial_guess:
                acc = rhs_norm2
            else:
                operator_apply_fn(
                    state,
                    parameters,
                    drivers,
                    cached_aux,
                    base_state,
                    t,
                    h,
                    a_ij,
                    x,
                    temp,
                )
                # Compute the initial residual rhs = rhs - A @ x.
                for i in unroll_if(range(n_val), unroll_solver_element):
                    rhs[i] = rhs[i] - temp[i]
                acc = weighted_norm(rhs, state, base_state)
            mask = cuda.activemask()
            converged = acc <= tol2

            iter_count = int32(0)
            for _ in unroll_if(range(max_iters_val), unroll_krylov_exits):
                if cuda.all_sync(mask, converged):
                    break

                iter_count += int32(1)
                if preconditioned:
                    preconditioner(
                        state,
                        parameters,
                        drivers,
                        cached_aux,
                        base_state,
                        t,
                        h,
                        a_ij,
                        rhs,
                        preconditioned_vec,
                        temp,
                    )
                else:
                    for i in unroll_if(range(n_val), unroll_solver_element):
                        preconditioned_vec[i] = rhs[i]

                operator_apply_fn(
                    state,
                    parameters,
                    drivers,
                    cached_aux,
                    base_state,
                    t,
                    h,
                    a_ij,
                    preconditioned_vec,
                    temp,
                )
                numerator = typed_zero
                denominator = typed_zero
                if sd_flag:
                    for i in unroll_if(range(n_val), unroll_solver_element):
                        zi = preconditioned_vec[i]
                        numerator += rhs[i] * zi
                        denominator += temp[i] * zi
                elif mr_flag:
                    for i in unroll_if(range(n_val), unroll_solver_element):
                        ti = temp[i]
                        numerator += ti * rhs[i]
                        denominator += ti * ti

                if denominator != typed_zero:
                    alpha = numerator / denominator
                else:
                    alpha = typed_zero

                if not converged:
                    for i in unroll_if(range(n_val), unroll_solver_element):
                        x[i] += alpha * preconditioned_vec[i]
                        rhs[i] -= alpha * temp[i]
                acc = weighted_norm(rhs, state, base_state)

                converged = converged or (acc <= tol2)

            # Report MAX_LINEAR_ITERATIONS_EXCEEDED if unconverged.
            final_status = cuda.selp(
                converged, success, max_linear_iters_exceeded
            )
            krylov_iters_out[0] = iter_count
            return final_status

        # no cover: end
        return LinearSolverCache(linear_solver_fn=linear_solver)
