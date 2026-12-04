"""Base classes for linear solver device-function factories.

Published Classes
-----------------
:class:`LinearSolverBaseConfig`
    Configuration shared by direct and iterative linear solvers.

:class:`IterativeLinearSolverConfig`
    Configuration adding iterative stopping rules and operator
    callbacks.

:class:`LinearSolverCache`
    Cache container holding the compiled linear solver device function.

:class:`LinearSolverBase`
    Abstract factory base shared by all linear solvers, exposing the
    ``krylov_*`` tolerance and stopping properties.

:class:`IterativeLinearSolverBase`
    Abstract factory base overriding the iterative ``krylov_*``
    residual-stopping properties.
"""

from abc import abstractmethod
from typing import Callable, Dict, Any, Optional, Set

from attrs import Converter, define, field, validators, frozen
from numpy import finfo as np_finfo
from numpy import ndarray

from cubie._utils import (
    device_function_field,
    inrangetype_validator,
    is_device_validator,
    opt_getype_validator,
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
from cubie.integrators.norms import ScaledNorm


def _default_residual_reduction(value, self_):
    """Resolve an unset residual reduction to machine epsilon.

    Parameters
    ----------
    value : float or None
        Requested relative residual reduction factor, or ``None`` to
        use machine epsilon for the configured precision.
    self_ : IterativeLinearSolverConfig
        Configuration instance supplying ``precision``.

    Returns
    -------
    float
        Residual reduction rounded to the configured precision.
    """
    if value is None:
        value = np_finfo(self_.precision).eps
    return float(self_.precision(value))


def _default_residual_floor(value, self_):
    """Resolve an unset residual floor to the square root of epsilon.

    Parameters
    ----------
    value : float or None
        Requested absolute residual floor, or ``None`` to use the
        square root of machine epsilon for the configured precision.
    self_ : IterativeLinearSolverConfig
        Configuration instance supplying ``precision``.

    Returns
    -------
    float
        Residual floor rounded to the configured precision.
    """
    if value is None:
        value = float(np_finfo(self_.precision).eps) ** 0.5
    return float(self_.precision(value))


@frozen
class LinearSolverBaseConfig(MatrixFreeSolverConfig):
    """Configuration shared by all linear solver factories.

    Parameters
    ----------
    precision : PrecisionDType
        Floating-point precision for device calculations.
    solver_width : int
        Length of the linear system vectors (must be at least ``1``).
    norm_fn : Callable, optional
        Compiled norm device function for convergence checks.
    zero_initial_guess : bool, default=False
        Whether cubie can assume the caller zeroes ``x`` before every
        solve. When ``True``, cubie skips evaluating ``A @ x`` for the
        initial residual. Cubie sets this field only at construction,
        so ``update()`` ignores it while ``settings_dict`` preserves it
        when cubie replaces the linear solver.
    norm_reference : {"state", "base_state"}, default="state"
        Device-function argument that cubie passes as the scaling
        reference to the weighted norm. Use ``"state"`` for direct
        linear solves where the first argument is the model state, or
        ``"base_state"`` for Newton-owned solves where the first
        argument is the stage increment.
    lu_factor_location : {"local", "shared"}, default="local"
        Memory location for the direct LU factor buffer.
    preconditioned_vec_location : {"local", "shared"}, default="local"
        Memory location for the MR/SD preconditioned vector buffer.
    temp_location : {"local", "shared"}, default="local"
        Memory location for the MR/SD temporary buffer.
    r0_hat_location : {"local", "shared"}, default="local"
        Memory location for the BiCGSTAB shadow residual buffer.
    p_location : {"local", "shared"}, default="local"
        Memory location for the BiCGSTAB search direction buffer.
    v_location : {"local", "shared"}, default="local"
        Memory location for the BiCGSTAB operator-product buffer.
    tmp_location : {"local", "shared"}, default="local"
        Memory location for the BiCGSTAB temporary buffer.
    s_hat_location : {"local", "shared"}, default="local"
        Memory location for the BiCGSTAB preconditioned residual
        buffer.

    Notes
    -----
    Cubie keeps the full set of buffer-location fields on every linear
    solver configuration so switching ``linear_correction_type``
    preserves your location settings, while each solver registers only
    the buffers it uses.
    """

    #: Whether cubie can assume the caller passes a zero initial guess.
    zero_initial_guess: bool = field(
        default=False, metadata={"constructor_only": True}
    )
    #: Argument passed as the scaling reference to the weighted norm.
    norm_reference: str = field(
        default="state",
        validator=validators.in_(["state", "base_state"]),
    )
    #: Memory location for the direct LU factor buffer.
    lu_factor_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    #: Memory location for the MR/SD preconditioned vector buffer.
    preconditioned_vec_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    #: Memory location for the MR/SD temporary buffer.
    temp_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    #: Memory location for the BiCGSTAB shadow residual buffer.
    r0_hat_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    #: Memory location for the BiCGSTAB search direction buffer.
    p_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    #: Memory location for the BiCGSTAB operator-product buffer.
    v_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    #: Memory location for the BiCGSTAB temporary buffer.
    tmp_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )
    #: Memory location for the BiCGSTAB preconditioned residual buffer.
    s_hat_location: str = field(
        default="local", validator=validators.in_(["local", "shared"])
    )


@frozen
class IterativeLinearSolverConfig(LinearSolverBaseConfig):
    """Configuration base for iterative matrix-free linear solvers.

    Parameters
    ----------
    max_iters : int, optional
        Maximum linear iterations per solve. If you pass ``None``,
        cubie uses ``ceil(1.5 * solver_width)``.
    operator_apply_fn : Callable, optional
        Device function applying the linear operator ``F @ v``.
    preconditioner_fn : Callable, optional
        Device function applying an approximate inverse preconditioner.
    residual_reduction : float, optional
        Factor by which cubie must reduce the weighted residual
        relative to the initial weighted right-hand side. If you pass
        ``None``, cubie defaults to machine epsilon for the configured
        precision. For adaptive runs, cubie passes the controller's
        minimum ``rtol``, divided by 100 for linearly implicit steps.
    residual_floor : float, optional
        Absolute term in the stopping test, in weighted-norm units
        where ``1.0`` matches the ``krylov_atol`` and ``krylov_rtol``
        envelope. If you pass ``None``, cubie defaults to the square
        root of machine epsilon for the configured precision.
    """

    _max_iters: Optional[int] = field(
        default=None,
        validator=validators.optional(
            inrangetype_validator(int, 1, 32767)
        ),
        metadata={"prefixed": True},
    )
    #: Device function applying the linear operator ``F @ v``.
    operator_apply_fn: Optional[Callable] = device_function_field()
    #: Device function applying an approximate inverse preconditioner.
    preconditioner_fn: Optional[Callable] = device_function_field()
    _residual_reduction: Optional[float] = field(
        default=None,
        converter=Converter(_default_residual_reduction, takes_self=True),
        validator=validators.optional(
            inrangetype_validator(float, 0.0, 1.0)
        ),
        metadata={"prefixed": True},
    )
    _residual_floor: Optional[float] = field(
        default=None,
        converter=Converter(_default_residual_floor, takes_self=True),
        validator=opt_getype_validator(float, 0.0),
        metadata={"prefixed": True},
    )

    @property
    def max_iters(self) -> int:
        """Return the linear iteration cap."""
        if self._max_iters is None:
            return (3 * self.solver_width + 1) // 2
        return self._max_iters

    @property
    def residual_reduction(self) -> float:
        """Return the relative stopping factor."""
        return self.precision(self._residual_reduction)

    @property
    def residual_floor(self) -> float:
        """Return the absolute stopping term in configured precision."""
        return self.precision(self._residual_floor)

    @property
    def largest_finite(self) -> float:
        """Return the largest finite float in configured precision."""
        return self.precision(np_finfo(self.precision).max)


@define
class LinearSolverCache(CUDADispatcherCache):
    """Cache container holding a compiled linear solver device function.

    Parameters
    ----------
    linear_solver_fn : Callable
        Compiled CUDA device function that solves one linear system.
    """

    #: Compiled CUDA device function that solves one linear system.
    linear_solver_fn: Callable = field(validator=is_device_validator)


class LinearSolverBase(MatrixFreeSolver):
    """Abstract factory base shared by all linear solver factories.

    Cubie uses this base class to share buffer registration, update
    forwarding, ``krylov_*`` properties, and cached compilation across
    iterative matrix-free linear solvers and the direct sparse LU
    solver.

    Parameters
    ----------
    config_class : type
        Attrs config class for the concrete linear solver.
    precision : PrecisionDType
        Floating-point precision for device calculations.
    solver_width : int
        Length of the right-hand side and solution vectors.
    instance_label : str, default="krylov"
        Prefix for tolerance and configuration settings.
    norm : ScaledNorm, optional
        Weighted norm factory used for convergence checks.
    **kwargs
        Settings forwarded to ``config_class`` and the norm factory.

    See Also
    --------
    :class:`LinearSolverBaseConfig`
        Base configuration for linear solvers.
    :class:`~cubie.integrators.matrix_free_solvers.MRLinearSolver`
        Preconditioned steepest-descent and minimal-residual solver.
    :class:`~cubie.integrators.matrix_free_solvers.BiCGSTABSolver`
        Preconditioned BiCGSTAB solver.
    :class:`~cubie.integrators.matrix_free_solvers.LUSolver`
        Direct sparse LU solver.
    """

    def __init__(
        self,
        config_class: type,
        precision: PrecisionDType,
        solver_width: int,
        instance_label: str = "krylov",
        norm: Optional[ScaledNorm] = None,
        **kwargs,
    ) -> None:
        """Initialise the linear solver factory and register buffers.

        Parameters
        ----------
        config_class : type
            Attrs config class for the concrete linear solver.
        precision : PrecisionDType
            Floating-point precision for device calculations.
        solver_width : int
            Length of the right-hand side and solution vectors.
        instance_label : str, default="krylov"
            Prefix for tolerance and configuration settings.
        norm : ScaledNorm, optional
            Weighted norm factory used for convergence checks.
        **kwargs
            Settings forwarded to ``config_class`` and the norm
            factory.
        """
        config = build_config(
            config_class,
            required={
                "precision": precision,
                "solver_width": solver_width,
            },
            instance_label=instance_label,
            **kwargs,
        )

        super().__init__(
            precision=precision,
            solver_type=instance_label,
            solver_width=solver_width,
            norm=norm,
            **kwargs,
        )

        self.setup_compile_settings(config)
        self.register_buffers()

    @abstractmethod
    def register_buffers(self) -> None:
        """Register scratch buffers with ``buffer_registry``."""
        ...

    @abstractmethod
    def build(self) -> LinearSolverCache:
        """Compile and cache the linear solver device function.

        Returns
        -------
        LinearSolverCache
            Container holding the compiled linear solver device
            function.
        """
        ...

    @property
    @abstractmethod
    def linear_correction_type(self) -> str:
        """Return the linear correction strategy identifier."""
        ...

    def _update(self, updates: Dict[str, Any], silent: bool) -> Set[str]:
        """Update the norm, solver settings, and buffer registrations.

        Parameters
        ----------
        updates : dict of str to Any
            Mapping of setting names to new values.
        silent : bool
            Whether :meth:`update` ignores unrecognised setting names.

        Returns
        -------
        set of str
            Setting names recognised by the solver or buffer registry.
        """
        recognized = super()._update(updates, silent)
        recognized |= buffer_registry.update(
            self, updates_dict=updates, silent=True
        )
        self.register_buffers()
        return recognized

    @property
    def device_function(self) -> Callable:
        """Return the cached linear solver device function."""
        return self.get_cached_output("linear_solver_fn")

    @property
    def settings_dict(self) -> Dict[str, Any]:
        """Return the solver settings with strategy and guess policy."""
        settings = super().settings_dict
        settings["linear_correction_type"] = self.linear_correction_type
        settings["zero_initial_guess"] = (
            self.compile_settings.zero_initial_guess
        )
        return settings

    @property
    def krylov_atol(self) -> ndarray:
        """Return the Krylov absolute tolerance array."""
        return self.atol

    @property
    def krylov_rtol(self) -> ndarray:
        """Return the Krylov relative tolerance array."""
        return self.rtol

    @property
    def krylov_max_iters(self) -> int:
        """Return the maximum number of linear iterations."""
        return self.max_iters

    @property
    def krylov_residual_reduction(self) -> Optional[float]:
        """Return the relative residual stopping factor, or ``None``.

        Returns
        -------
        float or None
            Relative residual reduction factor when cubie uses an
            iterative linear solver, or ``None`` when cubie uses a
            direct linear solver without an iterative stopping test.
        """
        return None

    @property
    def krylov_residual_floor(self) -> Optional[float]:
        """Return the weighted-residual stopping floor, or ``None``.

        Returns
        -------
        float or None
            Weighted-residual stopping floor when cubie uses an
            iterative linear solver, or ``None`` when cubie uses a
            direct linear solver without an iterative stopping test.
        """
        return None


class IterativeLinearSolverBase(LinearSolverBase):
    """Abstract base for iterative matrix-free linear solvers.

    Cubie overrides ``krylov_residual_reduction`` and
    ``krylov_residual_floor`` on this base class to return the
    configured iterative stopping settings.
    """

    @property
    def krylov_residual_reduction(self) -> float:
        """Return the relative residual stopping factor."""
        return self.compile_settings.residual_reduction

    @property
    def krylov_residual_floor(self) -> float:
        """Return the weighted-residual stopping floor."""
        return self.compile_settings.residual_floor
