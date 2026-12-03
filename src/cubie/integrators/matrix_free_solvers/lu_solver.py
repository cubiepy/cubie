"""Direct sparse LU linear solver factory.

Cubie wraps a generated ``lu_solve`` device function (see
:mod:`cubie.odesystems.symbolic.codegen.lu_solver`) in the linear
solver contract shared with the iterative solvers. :class:`LUSolver`
solves ``beta * M - gamma * a_ij * h * J`` directly in one pass and
reports one iteration. With a prefactored ``lu_solve``, cubie reuses
LU factors computed at the start of the step. Otherwise, cubie
factorises the matrix on each call.

Published Classes
-----------------
:class:`LUSolverConfig`
    Attrs configuration for the direct LU solver factory.

:class:`LUSolver`
    Factory that compiles the direct sparse LU solve into the shared
    linear solver device contract.

See Also
--------
:class:`LinearSolverBase`
    Abstract parent providing shared linear-solver plumbing.
:mod:`cubie.odesystems.symbolic.codegen.lu_solver`
    Code generator for the wrapped ``lu_solve`` device function.
"""

from typing import Callable, Optional

from attrs import field, frozen

from cubie._utils import (
    device_function_field,
    getype_validator,
    PrecisionDType,
)
from cubie.buffer_registry import buffer_registry
from numba_cuda_mlir.types import int32
from cubie._cudasim_extensions import cuda
from cubie.integrators.matrix_free_solvers.linear_solver_base import (
    LinearSolverBase,
    LinearSolverBaseConfig,
    LinearSolverCache,
)


@frozen
class LUSolverConfig(LinearSolverBaseConfig):
    """Configuration for :class:`LUSolver` compilation.

    Parameters
    ----------
    lu_solve_fn : Callable, optional
        Generated direct-solve device function injected by the step.
    lu_nnz : int, default=0
        Length of the per-call factor buffer. Cubie sets this to ``0``
        for substitution-only prefactored variants.
    """

    #: Generated direct-solve device function injected by the step.
    lu_solve_fn: Optional[Callable] = device_function_field()
    #: Length of the per-call factor buffer (``0`` when prefactored).
    lu_nnz: int = field(
        default=0, validator=getype_validator(int, 0)
    )
    #: Always ``True`` because the direct solve ignores the guess ``x``.
    zero_initial_guess: bool = field(default=True, init=False)


class LUSolver(LinearSolverBase):
    """Factory for direct sparse LU linear solver device functions.

    Wraps a generated ``lu_solve`` device function in the calling
    contract shared with the iterative linear solvers.

    Parameters
    ----------
    precision : PrecisionDType
        Floating-point precision for device calculations.
    solver_width : int
        Length of the right-hand side and solution vectors.
    **kwargs
        Settings forwarded to :class:`LUSolverConfig` and the norm
        factory.
    """

    def __init__(
        self,
        precision: PrecisionDType,
        solver_width: int,
        **kwargs,
    ) -> None:
        """Initialise the direct LU linear solver factory.

        Parameters
        ----------
        precision : PrecisionDType
            Floating-point precision for device calculations.
        solver_width : int
            Length of the right-hand side and solution vectors.
        **kwargs
            Settings forwarded to :class:`LUSolverConfig` and the norm
            factory.
        """
        super().__init__(
            config_class=LUSolverConfig,
            precision=precision,
            solver_width=solver_width,
            **kwargs,
        )

    def register_buffers(self) -> None:
        """Register the LU factor buffer with ``buffer_registry``."""
        config = self.compile_settings
        buffer_registry.register(
            "lu_factor",
            self,
            config.lu_nnz,
            config.lu_factor_location,
        )

    @property
    def linear_correction_type(self) -> str:
        """Return ``"lu"`` as the linear correction strategy."""
        return "lu"

    @property
    def max_iters(self) -> int:
        """Return ``1`` for the single-pass direct solve."""
        return 1

    def build(self) -> LinearSolverCache:
        """Compile the direct LU solve into the linear solver contract.

        Returns
        -------
        LinearSolverCache
            Container holding the compiled linear solver device
            function.
        """
        config = self.compile_settings
        lu_solve = config.lu_solve_fn
        jit_kwargs = self.jit_kwargs

        alloc_factor = buffer_registry.get_allocator(
            "lu_factor", self
        )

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
            """Run one direct sparse LU solve and write ``x``.

            Parameters
            ----------
            state
                State vector forwarded to the LU solver.
            parameters
                Model parameters forwarded to the LU solver.
            drivers
                External drivers forwarded to the LU solver.
            base_state
                Base state for stage-level operators.
            cached_aux
                Cached auxiliary values or precomputed LU factors.
            t
                Stage evaluation time.
            h
                Step size.
            a_ij
                Tableau stage coefficient.
            rhs
                Right-hand side vector (read-only).
            x
                Output array receiving the solution vector.
            shared
                Shared scratch memory pool.
            persistent_local
                Persistent local scratch memory pool.
            krylov_iters_out
                Single-element ``int32`` array set to ``1``.

            Returns
            -------
            int32
                Status code returned by ``lu_solve`` (always ``0``).
            """
            factor = alloc_factor(shared, persistent_local)
            krylov_iters_out[0] = int32(1)
            return lu_solve(
                state,
                parameters,
                drivers,
                cached_aux,
                base_state,
                t,
                h,
                a_ij,
                rhs,
                x,
                factor,
            )

        # no cover: end
        return LinearSolverCache(linear_solver_fn=linear_solver)
