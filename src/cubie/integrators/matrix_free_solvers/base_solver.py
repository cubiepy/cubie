"""Base classes for linear and nonlinear solver factories.

Cubie shares configuration, norm management, and prefixed tolerance
handling across the solver factories in
:mod:`cubie.integrators.matrix_free_solvers`.

Published Classes
-----------------
:class:`MatrixFreeSolverConfig`
    Base attrs configuration extending
    :class:`~cubie.CUDAFactory.MultipleInstanceCUDAFactoryConfig` with
    the solver vector width and norm device function.

:class:`MatrixFreeSolver`
    Base factory managing a :class:`~cubie.integrators.norms.ScaledNorm`
    instance and forwarding prefixed tolerance settings.

See Also
--------
:class:`~cubie.integrators.matrix_free_solvers.MRLinearSolver`
    Preconditioned steepest-descent and minimal-residual linear solver.
:class:`~cubie.integrators.matrix_free_solvers.BiCGSTABSolver`
    Preconditioned BiCGSTAB linear solver.
:class:`~cubie.integrators.matrix_free_solvers.LUSolver`
    Direct sparse LU linear solver.
:class:`~cubie.integrators.matrix_free_solvers.NewtonKrylov`
    Newton--Krylov nonlinear solver.
:class:`~cubie.CUDAFactory.MultipleInstanceCUDAFactory`
    Parent factory providing prefixed parameter handling.
"""

from typing import Any, Callable, Dict, Optional, Set

from attrs import field, frozen
from numpy import ndarray

from cubie._utils import (
    device_function_field,
    getype_validator,
    PrecisionDType,
)
from cubie.CUDAFactory import (
    MultipleInstanceCUDAFactory,
    MultipleInstanceCUDAFactoryConfig,
)
from cubie.integrators.norms import ScaledNorm


@frozen
class MatrixFreeSolverConfig(MultipleInstanceCUDAFactoryConfig):
    """Base configuration shared by solver factories.

    Parameters
    ----------
    precision : PrecisionDType
        Floating-point precision for device calculations.
    solver_width : int
        Length of the solver vector (must be at least ``1``).
    norm_fn : Callable, optional
        Compiled norm device function for convergence checks. When the
        norm factory rebuilds, cubie updates this field and invalidates
        the solver cache.
    """

    #: Length of the solver vector (must be at least ``1``).
    solver_width: int = field(
        default=0, validator=getype_validator(int, 1)
    )
    #: Compiled norm device function for convergence checks.
    norm_fn: Optional[Callable] = device_function_field(prefixed=True)

    def __attrs_post_init__(self):
        """Validate base configuration fields after initialisation."""
        super().__attrs_post_init__()


class MatrixFreeSolver(MultipleInstanceCUDAFactory):
    """Base factory for linear and nonlinear solver device functions.

    When you subclass :class:`MatrixFreeSolver`, set ``solver_type`` so
    cubie maps prefixed tolerance settings (for example,
    ``krylov_atol`` to ``atol``) to the owned
    :class:`~cubie.integrators.norms.ScaledNorm` instance.

    Parameters
    ----------
    precision : PrecisionDType
        Floating-point precision for device calculations.
    solver_type : str
        Prefix for tolerance and configuration settings, such as
        ``"krylov"`` or ``"newton"``.
    solver_width : int
        Length of the solver vector.
    norm : ScaledNorm, optional
        Norm factory owned by this solver. If you omit it, cubie creates
        a default :class:`~cubie.integrators.norms.ScaledNorm`.
    **kwargs
        Settings forwarded to the default norm factory. If you omit
        ``n_states``, cubie defaults it to ``solver_width``.
    """

    def __init__(
        self,
        precision: PrecisionDType,
        solver_type: str,
        solver_width: int,
        norm: Optional[ScaledNorm] = None,
        **kwargs,
    ) -> None:
        """Initialise the base solver and its norm factory.

        Parameters
        ----------
        precision : PrecisionDType
            Floating-point precision for device calculations.
        solver_type : str
            Prefix for tolerance and configuration settings, such as
            ``"krylov"`` or ``"newton"``.
        solver_width : int
            Length of the solver vector.
        norm : ScaledNorm, optional
            Norm factory owned by this solver.
        **kwargs
            Settings forwarded to the default norm factory. If you omit
            ``n_states``, cubie defaults it to ``solver_width``.
        """
        self.solver_type = solver_type
        super().__init__(instance_label=solver_type)
        n_states = kwargs.pop("n_states", solver_width)
        if norm is None:
            norm = ScaledNorm(
                precision=precision,
                solver_width=solver_width,
                n_states=n_states,
                instance_label=solver_type,
                **kwargs,
            )
        self.norm = norm

    def _update(self, updates: Dict[str, Any], silent: bool) -> Set[str]:
        """Update the owned norm and then the solver compile settings.

        Cubie inserts the prefixed ``norm_fn`` entry into ``updates``
        before applying the solver settings so a rebuilt norm
        invalidates the solver cache.

        Parameters
        ----------
        updates : dict of str to Any
            Mapping of setting names to new values.
        silent : bool
            Whether :meth:`update` ignores unrecognised setting names.

        Returns
        -------
        set of str
            Setting names recognised by the norm or solver config.
        """
        recognized = self.norm.update(updates, silent=True)
        updates[self.prefixed("norm_fn")] = self.norm.device_function
        return recognized | self.update_compile_settings(
            updates, silent=True
        )

    @property
    def atol(self) -> ndarray:
        """Return the absolute tolerance array."""
        return self.norm.atol

    @property
    def rtol(self) -> ndarray:
        """Return the relative tolerance array."""
        return self.norm.rtol

    @property
    def max_iters(self) -> int:
        """Return the maximum number of solver iterations."""
        return self.compile_settings.max_iters

    @property
    def solver_width(self) -> int:
        """Return the solver vector length."""
        return self.compile_settings.solver_width
