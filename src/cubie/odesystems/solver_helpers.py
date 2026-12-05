"""Solver-helper roles, requests, results and cache containers.

When an integrator needs a compiled solver helper, cubie describes the
lookup in a :class:`SolverHelperRequest` naming the *role* and the
``jacobian_at``, ``prefactored`` and ``stacked`` axes that select a
:class:`HelperVariant`. Looking up a helper never mutates the ODE
system's configuration.

When you define a :class:`SolverHelperRole` subclass, cubie registers
it automatically in :data:`ROLE_REGISTRY` (and in
:data:`PRECONDITIONER_ROLES` when you set
``preconditioner_type_name``). Cubie derives valid variants from the
role's declared capabilities via :meth:`SolverHelperRole.legal_variants`
and normalises ``jacobian_at="step"`` to ``"stage"`` for roles that do
not evaluate a Jacobian. Concrete roles and code generation live in
:mod:`cubie.odesystems.symbolic.helper_registry`. Cubie keeps this
module independent of the symbolic pipeline.

Published Classes
-----------------
:class:`HelperVariant`
    Enumeration of valid helper variants.
:class:`SolverHelperRole`
    Declarative base class for helper roles.
:class:`SolverHelperRequest`
    Immutable description of one helper lookup.
:class:`HelperResult`
    Compiled helper device function and its metadata.
:class:`OperationCounts`
    Binary-operator counts of compiled device functions by role.
:class:`SolverHelperCache`
    Memoized generated factories and compiled helpers for one ODE
    build.
"""

import ast
import inspect
from enum import Enum
from textwrap import dedent
from typing import (
    Any,
    Callable,
    FrozenSet,
    Iterable,
    Optional,
    Tuple,
    Type,
)

from attrs import Factory, define, field, fields, frozen, validators

from cubie._utils import inrangetype_validator
from cubie.CUDAFactory import _CubieConfigBase
from cubie.backend.intrinsics import UnrollFlag
from cubie.CUDAFactory import unroll_flag_converter

__all__ = [
    "HelperVariant",
    "SolverHelperRole",
    "ROLE_REGISTRY",
    "PRECONDITIONER_ROLES",
    "SCALAR_FACTORY_ARGS",
    "ORDERED_FACTORY_ARGS",
    "SolverHelperRequest",
    "HelperResult",
    "OperationCounts",
    "device_function_operation_count",
    "SolverHelperCache",
]


SCALAR_FACTORY_ARGS = ("precision", "lineinfo")
"""Factory argument names for helpers with no extra arguments."""

ORDERED_FACTORY_ARGS = (
    "precision",
    "order",
    "lineinfo",
    "unroll_solver_element",
    "unroll_other_small",
)
"""Factory argument names for preconditioners with a series order."""


class HelperVariant(Enum):
    """Enumerate valid ``(jacobian_at, prefactored, stacked)`` modes."""

    PLAIN = "plain"
    CACHED = "cached"
    AT_STATE = "at_state"
    STACKED_STAGES = "stacked_stages"
    CACHED_STACKED = "cached_stacked"
    PREFACTORED = "prefactored"
    PREFACTORED_STACKED = "prefactored_stacked"

    @property
    def cached(self) -> bool:
        """Return ``True`` for the single-stage cached variant."""
        return self is HelperVariant.CACHED

    @property
    def stacked_stages(self) -> bool:
        """Return ``True`` for the uncached stacked-stages variant."""
        return self is HelperVariant.STACKED_STAGES

    @property
    def uses_cached_aux(self) -> bool:
        """Return ``True`` when the helper reads cached auxiliaries."""
        return self in (
            HelperVariant.CACHED,
            HelperVariant.CACHED_STACKED,
            HelperVariant.PREFACTORED,
            HelperVariant.PREFACTORED_STACKED,
        )

    @property
    def takes_stage_data(self) -> bool:
        """Return ``True`` when the variant needs tableau stage data."""
        return self in (
            HelperVariant.STACKED_STAGES,
            HelperVariant.CACHED_STACKED,
            HelperVariant.PREFACTORED,
            HelperVariant.PREFACTORED_STACKED,
        )


ROLE_REGISTRY = {}
"""Registered helper roles keyed by :attr:`SolverHelperRole.name`."""

PRECONDITIONER_ROLES = {}
"""Preconditioner roles keyed by their ``preconditioner_type`` name."""


class SolverHelperRole:
    """Declarative base class for solver-helper roles.

    Subclasses declare capabilities as class attributes and register
    themselves automatically in :data:`ROLE_REGISTRY` when defined.

    Notes
    -----
    Subclasses set the following class attributes:

    - ``name``: role identifier used in hashing and factory names.
    - ``jacobian_carrying``: whether the helper evaluates the Jacobian.
    - ``stacked_capable``: whether a flattened all-stages variant
      exists.
    - ``prefactor_capable``: whether a step-start prefactored variant
      exists.
    - ``is_prepare_helper``: whether this role prepares step-start
      auxiliaries rather than receiving a companion prepare helper.
    - ``factory_args``: tuple of factory-binding argument names.
    - ``folded_args``: request field names baked into generated source
      as numeric literals rather than passed at factory binding time.
    - ``preconditioner_type_name``: ``preconditioner_type`` name this
      role handles, or ``None``.
    - ``default_preconditioner_order``: default series order when
      ``preconditioner_order`` is omitted.
    """

    name = None
    jacobian_carrying = False
    stacked_capable = False
    prefactor_capable = False
    is_prepare_helper = False
    factory_args = SCALAR_FACTORY_ARGS
    folded_args = ()
    preconditioner_type_name = None
    default_preconditioner_order = 0

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        ROLE_REGISTRY[cls.name] = cls
        if cls.preconditioner_type_name is not None:
            PRECONDITIONER_ROLES[cls.preconditioner_type_name] = cls

    @classmethod
    def legal_variants(cls) -> FrozenSet[HelperVariant]:
        """Return the valid variants derived from role capabilities."""
        variants = {HelperVariant.PLAIN, HelperVariant.CACHED}
        if cls.jacobian_carrying:
            variants.add(HelperVariant.AT_STATE)
        if cls.stacked_capable:
            variants.add(HelperVariant.STACKED_STAGES)
            if cls.jacobian_carrying and not cls.prefactor_capable:
                variants.add(HelperVariant.CACHED_STACKED)
        if cls.prefactor_capable:
            variants.add(HelperVariant.PREFACTORED)
            if cls.stacked_capable:
                variants.add(HelperVariant.PREFACTORED_STACKED)
        return frozenset(variants)

    @classmethod
    def uses_cache_selection(cls, variant: HelperVariant) -> bool:
        """Return whether source generation uses the JVP cache plan."""
        return variant in (
            HelperVariant.CACHED,
            HelperVariant.CACHED_STACKED,
        )

    @classmethod
    def prepare_request_kwargs(cls, request) -> dict:
        """Return keyword arguments for the companion prepare helper."""
        return {"role": "prepare_jac", "jacobian_at": "step"}

    @classmethod
    def generate(cls, system, request, func_name: str) -> Any:
        """Emit generated factory source for one request.

        Parameters
        ----------
        system
            The symbolic ODE system serving the request.
        request
            The immutable helper request.
        func_name
            Name for the generated factory function.

        Returns
        -------
        str
            Generated factory source.
        """
        raise NotImplementedError(
            f"Role '{cls.name}' declares no source generator; concrete "
            "roles are defined in "
            "cubie.odesystems.symbolic.helper_registry."
        )

    @classmethod
    def validate(cls, system, request) -> None:
        """Reject unsupported requests (no-op by default)."""
        return None


def _role_converter(value: str) -> Type[SolverHelperRole]:
    """Resolve a role name or preconditioner type name to its class."""
    if value in ROLE_REGISTRY:
        return ROLE_REGISTRY[value]
    if value in PRECONDITIONER_ROLES:
        return PRECONDITIONER_ROLES[value]
    raise ValueError(
        f"Unknown solver-helper role '{value}'. Registered "
        f"roles: {sorted(ROLE_REGISTRY)}; preconditioner types: "
        f"{sorted(PRECONDITIONER_ROLES)}."
    )


_JACOBIAN_AT_VALUES = ("stage", "state", "step")

_AXES_TO_VARIANT = {
    ("stage", False, False): HelperVariant.PLAIN,
    ("stage", False, True): HelperVariant.STACKED_STAGES,
    ("state", False, False): HelperVariant.AT_STATE,
    ("step", False, False): HelperVariant.CACHED,
    ("step", False, True): HelperVariant.CACHED_STACKED,
    ("step", True, False): HelperVariant.PREFACTORED,
    ("step", True, True): HelperVariant.PREFACTORED_STACKED,
}


@frozen
class SolverHelperRequest:
    """Immutable description of one solver-helper lookup.

    Parameters
    ----------
    role
        Helper role, given as a registered role name or
        ``preconditioner_type`` name.
    jacobian_at
        Where cubie evaluates the Jacobian: ``"stage"`` evaluates at
        ``base_state + a_ij * state``, ``"state"`` evaluates at the
        state argument directly, and ``"step"`` evaluates once at the
        start of the step and reuses cached auxiliaries. For roles that
        do not use a Jacobian, ``"step"`` normalises to ``"stage"``.
    prefactored
        If ``True``, substitute against step-start LU factors instead
        of factorising on each call. Requires ``jacobian_at="step"``.
    stacked
        If ``True``, generate one flattened ``s * n`` helper across all
        stages.
    operator_beta
        Shift scaling applied to the mass-matrix term when used by the
        role.
    operator_gamma
        Weight applied to the Jacobian term when used by the role.
    a_ij
        Stage diagonal coefficient baked into the generated source as a
        numeric literal, or ``None`` to pass it at runtime. Cleared to
        ``None`` unless the role lists ``"a_ij"`` in ``folded_args``
        and neither ``stacked`` nor ``prefactored`` is set.
    preconditioner_order
        Series order for polynomial preconditioners, or ``None`` to use
        the role's default order.
    stage_coefficients
        Tableau stage coupling matrix (tuple of row tuples), required
        when ``stacked=True`` or ``prefactored=True``.
    stage_nodes
        Tableau stage nodes tuple, required when ``stacked=True`` or
        ``prefactored=True``.
    unroll_solver_element
        ``(unroll, count)`` flag for element loops.
    unroll_other_small
        ``(unroll, count)`` flag for the preconditioner series loop.

    Raises
    ------
    ValueError
        If ``prefactored=True`` without ``jacobian_at="step"``, if the
        role does not support the requested variant, or if stage data
        is omitted for a variant that requires it.

    Notes
    -----
    Requests with ``stacked=True`` or ``prefactored=True`` require
    ``stage_coefficients`` and ``stage_nodes`` at construction. For
    other variants, cubie clears both fields to ``None``.
    """

    #: Resolved :class:`SolverHelperRole` subclass for the request.
    role: Type[SolverHelperRole] = field(converter=_role_converter)
    #: Evaluation point: ``"stage"``, ``"state"`` or ``"step"``.
    jacobian_at: str = field(
        default="stage",
        validator=validators.in_(_JACOBIAN_AT_VALUES),
    )
    #: Whether to substitute against step-start LU factors.
    prefactored: bool = field(
        default=False, validator=validators.instance_of(bool)
    )
    #: Whether to emit one flattened helper over all stages.
    stacked: bool = field(
        default=False, validator=validators.instance_of(bool)
    )
    #: Shift scaling applied to the mass-matrix term.
    operator_beta: float = field(
        default=1.0, validator=validators.instance_of(float)
    )
    #: Weight applied to the Jacobian term.
    operator_gamma: float = field(
        default=1.0, validator=validators.instance_of(float)
    )
    #: Stage diagonal coefficient baked into source, or ``None``.
    a_ij: Optional[float] = field(
        default=None,
        validator=validators.optional(validators.instance_of(float)),
    )
    #: Series order for polynomial preconditioners.
    preconditioner_order: Optional[int] = field(
        default=None,
        validator=validators.optional(inrangetype_validator(int, 0, 2)),
    )
    #: Tableau stage coupling matrix, or ``None`` when unused.
    stage_coefficients: Optional[Tuple[tuple, ...]] = field(default=None)
    #: Tableau stage nodes tuple, or ``None`` when unused.
    stage_nodes: Optional[tuple] = field(default=None)
    #: Loop-unroll ``(unroll, count)`` flag for element loops.
    unroll_solver_element: UnrollFlag = field(
        default=(True, None), converter=unroll_flag_converter
    )
    #: Loop-unroll ``(unroll, count)`` flag for the series loop.
    unroll_other_small: UnrollFlag = field(
        default=(True, None), converter=unroll_flag_converter
    )
    #: Resolved :class:`HelperVariant` derived from the request axes.
    variant: HelperVariant = field(
        default=HelperVariant.PLAIN, init=False, repr=False
    )

    def __attrs_post_init__(self):
        if self.preconditioner_order is None:
            object.__setattr__(
                self,
                "preconditioner_order",
                self.role.default_preconditioner_order,
            )
        if self.prefactored and self.jacobian_at != "step":
            raise ValueError(
                "prefactored=True requires jacobian_at='step'."
            )
        point = self.jacobian_at
        if point == "step" and not self.role.jacobian_carrying:
            point = "stage"
        key = (point, self.prefactored, self.stacked)
        variant = _AXES_TO_VARIANT.get(key)
        if variant is None or variant not in self.role.legal_variants():
            raise ValueError(
                f"Role '{self.role.name}' has no variant for "
                f"jacobian_at='{self.jacobian_at}', "
                f"prefactored={self.prefactored}, "
                f"stacked={self.stacked}."
            )
        object.__setattr__(self, "variant", variant)
        drops_a_ij = (
            "a_ij" not in self.role.folded_args
            or self.stacked
            or self.prefactored
        )
        if drops_a_ij:
            object.__setattr__(self, "a_ij", None)
        if self.variant.takes_stage_data:
            if self.stage_coefficients is None or self.stage_nodes is None:
                raise ValueError(
                    f"Variant '{self.variant.value}' requires stage "
                    "coefficients and stage nodes."
                )
        else:
            object.__setattr__(self, "stage_coefficients", None)
            object.__setattr__(self, "stage_nodes", None)

    def _cubie_canonical_(self) -> tuple:
        """Return the canonical identity of this request."""
        return (
            "SolverHelperRequest",
            self.role.name,
            self.variant.value,
            self.operator_beta,
            self.operator_gamma,
            self.a_ij,
            self.preconditioner_order,
            self.stage_coefficients,
            self.stage_nodes,
        )


@define
class HelperResult:
    """Store a compiled solver helper and its metadata.

    Parameters
    ----------
    device_function
        Compiled CUDA device callable.
    cached_auxiliary_count
        Number of auxiliary buffer slots needed for helpers that reuse
        cached Jacobian auxiliaries (and for ``prepare_jac`` itself),
        or ``None`` otherwise.
    prepare_jac
        Companion device callable that fills the auxiliary cache for
        cached Jacobian helpers, or ``None`` otherwise.
    lu_nnz
        Factor buffer length for ``lu_solve`` helpers (``0`` for
        substitution-only prefactored helpers), or ``None`` otherwise.
    operation_count
        Binary-operator count of ``device_function``.
    prepare_operation_count
        Binary-operator count of ``prepare_jac``.
    """

    #: Compiled CUDA device callable.
    device_function: Callable
    #: Cached auxiliary slot count for cached helpers, or ``None``.
    cached_auxiliary_count: Optional[int] = None
    #: Companion device callable for cached auxiliaries, or ``None``.
    prepare_jac: Optional[Callable] = None
    #: Factor buffer length for ``lu_solve`` helpers, or ``None``.
    lu_nnz: Optional[int] = None
    #: Binary-operator count of ``device_function``.
    operation_count: int = 0
    #: Binary-operator count of ``prepare_jac``.
    prepare_operation_count: int = 0


def device_function_operation_count(device_function: Any) -> int:
    """Count binary operators in a compiled device function's source.

    Parameters
    ----------
    device_function
        Numba-compiled device function exposing ``py_func``.

    Returns
    -------
    int
        Number of ``ast.BinOp`` nodes in the function body.
    """
    source = inspect.getsource(device_function.py_func)
    tree = ast.parse(dedent(source))
    return sum(isinstance(node, ast.BinOp) for node in ast.walk(tree))


@frozen
class OperationCounts(_CubieConfigBase):
    """Store binary-operator counts of compiled device functions.

    Parameters
    ----------
    dxdt
        Binary-operator count of the right-hand-side function.
    observables
        Binary-operator count of the observables function.
    residual
        Binary-operator count of the nonlinear residual helper.
    lu_solve
        Binary-operator count of the sparse LU solve helper.
    operator
        Binary-operator count of the linear operator helper.
    preconditioner
        Binary-operator count of the preconditioner helper.
    prepare
        Binary-operator count of the step-start preparation helper.
    error_solve
        Binary-operator count of the error-estimate solve helper.
    apply_mass
        Binary-operator count of the mass-matrix application helper.
    evaluate_inv_mass_f
        Binary-operator count of the inverse-mass RHS helper.
    time_derivative
        Binary-operator count of the explicit time-derivative helper.
    """

    #: Binary-operator count of the right-hand-side function.
    dxdt: int = 0
    #: Binary-operator count of the observables function.
    observables: int = 0
    #: Binary-operator count of the nonlinear residual helper.
    residual: int = 0
    #: Binary-operator count of the sparse LU solve helper.
    lu_solve: int = 0
    #: Binary-operator count of the linear operator helper.
    operator: int = 0
    #: Binary-operator count of the preconditioner helper.
    preconditioner: int = 0
    #: Binary-operator count of the step-start preparation helper.
    prepare: int = 0
    #: Binary-operator count of the error-estimate solve helper.
    error_solve: int = 0
    #: Binary-operator count of the mass-matrix application helper.
    apply_mass: int = 0
    #: Binary-operator count of the inverse-mass RHS helper.
    evaluate_inv_mass_f: int = 0
    #: Binary-operator count of the explicit time-derivative helper.
    time_derivative: int = 0

    def total(self, names: Optional[Iterable[str]] = None) -> int:
        """Return the summed counts for ``names``, or for all roles.

        Parameters
        ----------
        names
            Role field names to sum, or ``None`` to sum every field.

        Returns
        -------
        int
            Sum of the selected binary-operator counts.
        """
        if names is None:
            names = [fld.name for fld in fields(type(self)) if fld.init]
        return sum(getattr(self, name) for name in names)


@define
class SolverHelperCache:
    """Memoize generated helper factories and results for one ODE build.

    The dictionaries are mutable so cubie can cache helpers generated
    on demand for immutable requests against one ODE build. When an ODE
    compile setting changes, cubie creates a fresh
    :class:`~cubie.odesystems.ODECache` with a new
    :class:`SolverHelperCache`.

    Parameters
    ----------
    factories
        Imported generated helper factories keyed by ``source_hash``.
    members
        Compiled :class:`HelperResult` objects keyed by
        ``member_hash``.
    jacobian
        Symbolic Jacobian IR rows, or ``None`` until generated.
    jvp_equations
        Symbolic Jacobian--vector product assignments, or ``None``
        until generated.
    """

    #: Imported generated helper factories keyed by ``source_hash``.
    factories: dict = Factory(dict)
    #: Compiled :class:`HelperResult` objects keyed by ``member_hash``.
    members: dict = Factory(dict)
    #: Symbolic Jacobian IR rows, or ``None`` until generated.
    jacobian: Any = None
    #: Symbolic Jacobian--vector product assignments, or ``None``.
    jvp_equations: Any = None
