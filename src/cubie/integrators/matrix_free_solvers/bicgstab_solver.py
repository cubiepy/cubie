"""Matrix-free preconditioned BiCGSTAB linear solver factory.

Build CUDA device functions that run the Bi-Conjugate Gradient
Stabilized (BiCGSTAB) algorithm without forming a Jacobian matrix.

Published Classes
-----------------
:class:`BiCGSTABSolverConfig`
    Attrs configuration for the BiCGSTAB solver factory.

:class:`BiCGSTABSolver`
    Factory that compiles a preconditioned BiCGSTAB linear solver for
    implicit steps.

See Also
--------
:class:`IterativeLinearSolverBase`
    Abstract parent providing shared iterative linear-solver plumbing.
:class:`~cubie.integrators.matrix_free_solvers.NewtonKrylov`
    Newton--Krylov solver that wraps a linear solver.
"""

from math import sqrt as math_sqrt

from attrs import frozen
from numba_cuda_mlir.types import int32
from cubie.backend.intrinsics import unroll_if
from cubie._cudasim_extensions import cuda, fmin
from numpy import float32 as np_float32, float64 as np_float64

from cubie._utils import PrecisionDType
from cubie.integrators.matrix_free_solvers.linear_solver_base import (
    IterativeLinearSolverConfig,
    IterativeLinearSolverBase,
    LinearSolverCache,
)
from cubie.buffer_registry import buffer_registry
from cubie.result_codes import CUBIE_RESULT_CODES


@frozen
class BiCGSTABSolverConfig(IterativeLinearSolverConfig):
    """Configuration for :class:`BiCGSTABSolver` compilation.

    Uses the configuration fields of
    :class:`~cubie.integrators.matrix_free_solvers.linear_solver_base.IterativeLinearSolverConfig`
    without adding extra fields.
    """

    def __attrs_post_init__(self):
        """Validate base configuration fields after initialisation."""
        super().__attrs_post_init__()


class BiCGSTABSolver(IterativeLinearSolverBase):
    """Factory for BiCGSTAB linear solver device functions.

    Compile preconditioned Bi-Conjugate Gradient Stabilized iterations
    to solve linear systems using five scratch work vectors
    (``r0_hat``, ``p``, ``v``, ``tmp``, and ``s_hat``) and two operator
    applications per iteration.

    Parameters
    ----------
    precision : ``PrecisionDType``
        Floating-point precision for device calculations.
    solver_width : int
        Length of the residual and search-direction vectors.
    **kwargs
        Settings forwarded to :class:`BiCGSTABSolverConfig` and the
        norm factory.
    """

    def __init__(
        self,
        precision: PrecisionDType,
        solver_width: int,
        **kwargs,
    ) -> None:
        """Initialise the BiCGSTAB linear solver factory.

        Parameters
        ----------
        precision : ``PrecisionDType``
            Floating-point precision for device calculations.
        solver_width : int
            Length of the residual and search-direction vectors.
        **kwargs
            Settings forwarded to :class:`BiCGSTABSolverConfig` and the
            norm factory.
        """
        super().__init__(
            config_class=BiCGSTABSolverConfig,
            precision=precision,
            solver_width=solver_width,
            **kwargs,
        )

    def register_buffers(self) -> None:
        """Register the five BiCGSTAB buffers with the registry."""
        config = self.compile_settings
        for name, loc in [
            ("bicg_r0_hat", config.r0_hat_location),
            ("bicg_p", config.p_location),
            ("bicg_v", config.v_location),
            ("bicg_tmp", config.tmp_location),
            ("bicg_s_hat", config.s_hat_location),
        ]:
            buffer_registry.register(
                name, self, config.solver_width, loc
            )

    @property
    def linear_correction_type(self) -> str:
        """Return ``"bicgstab"`` as the linear correction strategy."""
        return "bicgstab"

    def build(self) -> LinearSolverCache:
        """Compile and cache the BiCGSTAB linear solver device function.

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
        max_iters = config.max_iters
        precision = config.precision

        preconditioned = preconditioner is not None
        zero_initial_guess = config.zero_initial_guess
        reference_is_state = config.norm_reference == "state"
        jit_kwargs = self.jit_kwargs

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
        bicgstab_breakdown = int32(CUBIE_RESULT_CODES.BICGSTAB_BREAKDOWN)

        # Set absolute floors for rho and omega plus overflow guards
        # on recurrence quotients. Flag any quotient above dot_clamp
        # as a breakdown before it creates inf or NaN, because NaN
        # passes through selp comparisons untouched. Keeping every
        # element within dot_clamp keeps all squared products finite
        # in both precisions.
        if precision == np_float32:
            breakdown_tol_rho = precision_numba(1e-30)
            breakdown_tol_omega = precision_numba(1e-30)
            dot_clamp = precision_numba(1e16)
        elif precision == np_float64:
            breakdown_tol_rho = precision_numba(1e-200)
            breakdown_tol_omega = precision_numba(1e-200)
            dot_clamp = precision_numba(1e150)
        else:
            breakdown_tol_rho = precision_numba(1e-200)
            breakdown_tol_omega = precision_numba(1e-200)
            dot_clamp = precision_numba(1e150)

        # Fetch scratch buffer allocators.
        get_alloc = buffer_registry.get_allocator
        alloc_r0_hat = get_alloc("bicg_r0_hat", self)
        alloc_p = get_alloc("bicg_p", self)
        alloc_v = get_alloc("bicg_v", self)
        alloc_tmp = get_alloc("bicg_tmp", self)
        alloc_s_hat = get_alloc("bicg_s_hat", self)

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

        @cuda.jit(
            device=True,
            inline=True,
            **jit_kwargs,
        )
        def bicgstab_solver(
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
            """Run one preconditioned BiCGSTAB solve.

            Overwrite ``rhs`` with the final residual and ``x`` with
            the solution.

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
                Step size used by the operator evaluation.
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
                ``0`` on convergence, ``4`` on reaching ``max_iters``,
                or ``128`` on BiCGSTAB breakdown.
            """

            # Allocate scratch vectors from the buffer registry.
            r0_hat = alloc_r0_hat(shared, persistent_local)
            p = alloc_p(shared, persistent_local)
            v = alloc_v(shared, persistent_local)
            tmp = alloc_tmp(shared, persistent_local)
            s_hat = alloc_s_hat(shared, persistent_local)

            # Target ||r|| <= floor + reduction * ||b||.
            rhs_norm2 = weighted_norm(rhs, state, base_state)
            tol = typed_floor + typed_reduction * precision_numba(
                math_sqrt(rhs_norm2)
            )
            tol2 = fmin(tol * tol, typed_largest)

            mask = cuda.activemask()
            if zero_initial_guess:
                # A zero guess leaves the initial residual equal to b.
                converged = rhs_norm2 <= tol2
                # Skip seeding when every active lane has converged.
                if cuda.all_sync(mask, converged):
                    krylov_iters_out[0] = int32(0)
                    return success
            else:
                converged = False
                operator_apply_fn(
                    state, parameters, drivers, cached_aux, base_state,
                    t, h, a_ij, x, tmp,
                )

            # Seed r, r0_hat, p, and rho_prev in one pass.
            rho_prev = typed_zero
            for i in unroll_if(range(n_val), unroll_solver_element):
                if zero_initial_guess:
                    residual_i = rhs[i]
                else:
                    ax = tmp[i]
                    ax = cuda.selp(ax > dot_clamp, dot_clamp, ax)
                    ax = cuda.selp(ax < -dot_clamp, -dot_clamp, ax)
                    residual_i = rhs[i] - ax
                rhs[i] = residual_i
                r0_hat[i] = residual_i
                pi = cuda.selp(
                    residual_i > dot_clamp, dot_clamp, residual_i
                )
                pi = cuda.selp(pi < -dot_clamp, -dot_clamp, pi)
                p[i] = pi
                sq = residual_i * residual_i
                sq = cuda.selp(sq > dot_clamp, dot_clamp, sq)
                rho_prev += sq

            # Check initial convergence on the seeded residual.
            if not zero_initial_guess:
                acc = weighted_norm(rhs, state, base_state)
                converged = acc <= tol2
            broken = False
            finished = converged

            iter_count = int32(0)

            for _ in unroll_if(range(max_iters_val), unroll_krylov_exits):
                if cuda.all_sync(mask, finished):
                    break

                iter_count = cuda.selp(
                    not finished,
                    int32(iter_count + int32(1)),
                    iter_count,
                )

                # Step 1: compute tmp = P(p) using v as JVP scratch.
                # p is already clamped, so the unpreconditioned copy
                # needs no extra clamping.
                if preconditioned:
                    preconditioner(
                        state, parameters, drivers, cached_aux,
                        base_state, t, h, a_ij, p, tmp, v,
                    )
                    for i in unroll_if(range(n_val), unroll_solver_element):
                        tmp[i] = cuda.selp(
                            tmp[i] > dot_clamp, dot_clamp, tmp[i]
                        )
                        tmp[i] = cuda.selp(
                            tmp[i] < -dot_clamp, -dot_clamp, tmp[i]
                        )
                else:
                    for i in unroll_if(range(n_val), unroll_solver_element):
                        tmp[i] = p[i]

                # Steps 2-3: clamp v = A(tmp) and accumulate
                # dot_r0v = <r0_hat, v> in one pass.
                operator_apply_fn(
                    state, parameters, drivers, cached_aux, base_state,
                    t, h, a_ij, tmp, v,
                )
                dot_r0v = typed_zero
                for i in unroll_if(range(n_val), unroll_solver_element):
                    vi = v[i]
                    vi = cuda.selp(vi > dot_clamp, dot_clamp, vi)
                    vi = cuda.selp(vi < -dot_clamp, -dot_clamp, vi)
                    v[i] = vi
                    prod = r0_hat[i] * vi
                    prod = cuda.selp(prod > dot_clamp, dot_clamp, prod)
                    prod = cuda.selp(prod < -dot_clamp, -dot_clamp, prod)
                    dot_r0v += prod
                # Flag pivot breakdown when <r0_hat, v> vanishes
                # relative to rho_prev.
                alpha_overflow = (
                    abs(rho_prev) > abs(dot_r0v) * dot_clamp
                )
                broken = broken or (
                    (not finished) and alpha_overflow
                )
                finished = converged or broken
                alpha = cuda.selp(
                    (dot_r0v != typed_zero) and (not alpha_overflow),
                    rho_prev / dot_r0v,
                    typed_zero,
                )

                # Steps 4-5: update x += alpha * tmp and
                # s = r - alpha * v. Multiply by zero on finished
                # lanes instead of predicating each element.
                alpha_eff = cuda.selp(finished, typed_zero, alpha)
                for i in unroll_if(range(n_val), unroll_solver_element):
                    x[i] = x[i] + alpha_eff * tmp[i]
                    rhs[i] = rhs[i] - alpha_eff * v[i]

                # Step 6: check convergence at the half-step.
                acc = weighted_norm(rhs, state, base_state)
                converged = converged or (acc <= tol2)
                finished = converged or broken

                # Step 7: compute clamped s_hat = P(s) with tmp as
                # JVP scratch.
                if preconditioned:
                    preconditioner(
                        state, parameters, drivers, cached_aux,
                        base_state, t, h, a_ij, rhs, s_hat, tmp,
                    )
                    for i in unroll_if(range(n_val), unroll_solver_element):
                        s_hat[i] = cuda.selp(
                            s_hat[i] > dot_clamp, dot_clamp, s_hat[i]
                        )
                        s_hat[i] = cuda.selp(
                            s_hat[i] < -dot_clamp, -dot_clamp, s_hat[i]
                        )
                else:
                    for i in unroll_if(range(n_val), unroll_solver_element):
                        si = rhs[i]
                        si = cuda.selp(si > dot_clamp, dot_clamp, si)
                        si = cuda.selp(si < -dot_clamp, -dot_clamp, si)
                        s_hat[i] = si

                # Steps 8-9: clamp tmp = A(s_hat) and compute
                # omega = <tmp, s> / <tmp, tmp> in one pass.
                operator_apply_fn(
                    state, parameters, drivers, cached_aux, base_state,
                    t, h, a_ij, s_hat, tmp,
                )
                dot_ts = typed_zero
                dot_tt = typed_zero
                for i in unroll_if(range(n_val), unroll_solver_element):
                    ti = tmp[i]
                    ti = cuda.selp(ti > dot_clamp, dot_clamp, ti)
                    ti = cuda.selp(ti < -dot_clamp, -dot_clamp, ti)
                    tmp[i] = ti
                    prod = ti * rhs[i]
                    prod = cuda.selp(prod > dot_clamp, dot_clamp, prod)
                    prod = cuda.selp(prod < -dot_clamp, -dot_clamp, prod)
                    dot_ts += prod
                    sq = ti * ti
                    sq = cuda.selp(sq > dot_clamp, dot_clamp, sq)
                    dot_tt += sq
                # Zero omega on overflow so Step 14 flags breakdown.
                omega_overflow = abs(dot_ts) > dot_tt * dot_clamp
                omega = cuda.selp(
                    (dot_tt != typed_zero) and (not omega_overflow),
                    dot_ts / dot_tt,
                    typed_zero,
                )

                # Steps 10-11: update x += omega * s_hat and
                # r = s - omega * tmp, zero-multiplied when finished.
                omega_eff = cuda.selp(finished, typed_zero, omega)
                for i in unroll_if(range(n_val), unroll_solver_element):
                    x[i] = x[i] + omega_eff * s_hat[i]
                    rhs[i] = rhs[i] - omega_eff * tmp[i]

                # Step 12: check convergence at the full step.
                acc = weighted_norm(rhs, state, base_state)
                converged = converged or (acc <= tol2)

                # Step 13: compute rho_new = <r0_hat, r>.
                rho_new = typed_zero
                for i in unroll_if(range(n_val), unroll_solver_element):
                    prod = r0_hat[i] * rhs[i]
                    prod = cuda.selp(prod > dot_clamp, dot_clamp, prod)
                    prod = cuda.selp(prod < -dot_clamp, -dot_clamp, prod)
                    rho_new += prod

                # Steps 14-15: detect rho or omega breakdown.
                rho_bad = abs(rho_new) < breakdown_tol_rho
                omega_bad = abs(omega) < breakdown_tol_omega
                broken = broken or (
                    (not converged) and (rho_bad or omega_bad)
                )
                finished = converged or broken

                # Step 16: compute beta and flag overflow breakdown
                # before beta can poison p.
                beta_overflow = (
                    abs(rho_new) > abs(rho_prev) * dot_clamp
                ) or (
                    abs(alpha) > abs(omega) * dot_clamp
                )
                broken = broken or (
                    (not finished) and beta_overflow
                )
                finished = converged or broken
                beta = cuda.selp(
                    not finished,
                    (rho_new / rho_prev) * (alpha / omega),
                    typed_zero,
                )

                # Step 17: update p = r + beta * (p - omega * v).
                for i in unroll_if(range(n_val), unroll_solver_element):
                    p[i] = cuda.selp(
                        not finished,
                        rhs[i] + beta * (p[i] - omega * v[i]),
                        p[i],
                    )
                    p[i] = cuda.selp(
                        p[i] > dot_clamp, dot_clamp, p[i]
                    )
                    p[i] = cuda.selp(
                        p[i] < -dot_clamp, -dot_clamp, p[i]
                    )

                # Step 18: store rho_prev for the next iteration.
                rho_prev = cuda.selp(
                    not finished, rho_new, rho_prev
                )

            # Report convergence, breakdown, or iteration exhaustion.
            final_status = cuda.selp(
                converged, success,
                cuda.selp(
                    broken, bicgstab_breakdown, max_linear_iters_exceeded
                ),
            )
            krylov_iters_out[0] = iter_count
            return final_status

        # no cover: end
        return LinearSolverCache(linear_solver_fn=bicgstab_solver)
