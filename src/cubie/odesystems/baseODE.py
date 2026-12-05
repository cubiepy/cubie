"""Base classes for defining and compiling CUDA-backed ODE systems.

Published Classes
-----------------
:class:`ODECache`
    Container in which cubie caches the compiled ``dxdt`` and
    observables device functions, solver helpers and operation counts
    for an ODE build.

:class:`BaseODE`
    Abstract factory base for CUDA-backed ODE systems, used by cubie to
    manage declared defaults, the child specialiser factory for
    compiled parameters and code-generation settings.

See Also
--------
:class:`~cubie.CUDAFactory.CUDAFactory`
    Parent factory class for compilation and caching.
:class:`~cubie.odesystems.ODEData.ODEData`
    Compile settings container used with :class:`BaseODE`.
:class:`~cubie.odesystems.symbolic.symbolicODE.SymbolicODE`
    Concrete subclass for symbolic ODE and DAE systems.
"""

from abc import abstractmethod
from copy import deepcopy
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Mapping,
    Optional,
    Set,
    Tuple,
)

from attrs import define, field

from cubie.CUDAFactory import CUDAFactory, CUDADispatcherCache
from cubie._utils import PrecisionDType
from cubie._env import operation_ordering_default
from cubie.odesystems.ODEData import ODEData, SystemSizes
from cubie.odesystems._mass_utils import mass_diagonal_flags
from cubie.odesystems.solver_helpers import (
    HelperResult,
    OperationCounts,
    SolverHelperCache,
)
from cubie.odesystems.layout import SystemLayout
from cubie.odesystems.variables import (
    ParameterSet,
    State,
    ValuedSet,
    VariableSet,
)


@define
class ODECache(CUDADispatcherCache):
    """Cache the compiled device functions and helpers of an ODE build.

    Parameters
    ----------
    dxdt_fn
        Compiled right-hand-side device function.
    observables_fn
        Compiled observables device function, or ``None``.
    helpers
        Memoized solver-helper factories and compiled helper members
        for this build. When a compile setting changes, cubie builds a
        fresh :class:`ODECache` with an empty helper map.
    operation_counts
        Binary-operator counts for the compiled ``dxdt`` and
        observables functions.
    """

    #: Compiled right-hand-side CUDA device function.
    dxdt_fn: Callable = field()
    #: Compiled observables CUDA device function, or ``None``.
    observables_fn: Optional[Callable] = field(default=None)
    #: Memoized solver-helper factories and results for this build.
    helpers: SolverHelperCache = field(factory=SolverHelperCache)
    #: Binary-operator counts for ``dxdt`` and observables.
    operation_counts: OperationCounts = field(factory=OperationCounts)


class BaseODE(CUDAFactory):
    """Abstract base for CUDA-backed ODE and DAE systems.

    When you implement a custom ODE system subclass, override
    :meth:`build` to compile CUDA device functions that evaluate the
    state derivatives (``dxdt``) and observables, and optionally
    override :meth:`get_solver_helper` to supply analytic helpers for
    implicit methods. Through :class:`BaseODE` and
    :class:`~cubie.CUDAFactory.CUDAFactory`, cubie manages declared
    parameter and initial-value defaults, swept parameter sets,
    precision settings and cached compilation.

    Notes
    -----
    On :class:`BaseODE` itself, only functions returned by
    :meth:`build` (``dxdt_fn`` and ``observables_fn``) are available.
    Cubie generates solver helpers such as Jacobian--vector products,
    preconditioners and direct LU solvers only on concrete subclasses
    such as :class:`~cubie.odesystems.SymbolicODE`.

    Cubie stores parameter defaults and initial values outside the
    compile settings on :class:`BaseODE`, so cubie rebuilds the system
    only when a change alters a value compiled into the GPU code.
    """

    def __init__(
        self,
        precision: PrecisionDType,
        parameters: ValuedSet,
        specialiser: CUDAFactory,
        initial_values: Optional[Mapping[str, float]] = None,
        operation_ordering: str = operation_ordering_default(),
        name: Optional[str] = None,
    ) -> None:
        """Initialise the ODE system.

        Parameters
        ----------
        precision
            NumPy floating-point data type used for compiled device
            functions.
        parameters
            Declared parameters with their default values.
        specialiser
            Child factory whose ``compiled_parameters`` setting marks
            each parameter as swept or fixed, and whose build outputs
            provide the system's ``layout``, ``mass`` and equations.
        initial_values
            Default initial values keyed by state name. Any state left
            out starts from ``0.0``.
        operation_ordering
            Ordering policy for generated operations:
            ``"liveness_auto"``, ``"kahn"``, ``"greedy"`` or ``"dfs"``.
            Defaults to ``CUBIE_OPERATION_ORDERING`` (or
            ``"liveness_auto"`` when unset).
        name
            Printable identifier for the system. Defaults to ``None``.
        """
        super().__init__()
        self._parameters = parameters
        self._initial_values = VariableSet.of(State, initial_values or {})
        self._specialiser = specialiser
        self.setup_compile_settings(
            ODEData(
                precision=precision,
                operation_ordering=operation_ordering,
                fn_hash=specialiser.fn_hash,
            )
        )
        self.name = name

    @property
    def specialiser(self) -> CUDAFactory:
        """Return the child factory that compiles swept parameters."""
        return self._specialiser

    @property
    def mass(self) -> Any:
        """Return the system's mass matrix, or ``None`` for identity.

        For a DAE, cubie produces a diagonal 0/1 mass matrix during
        structural simplification.
        """

        return self._specialiser.mass

    @property
    def mass_diagonal_flags(self) -> tuple:
        """Return per-state mass flags (``True`` if differential)."""

        return mass_diagonal_flags(self.mass, self.num_states)

    @property
    def operation_ordering(self) -> str:
        """Return the operation-ordering policy used for codegen."""

        return self.compile_settings.operation_ordering

    def __repr__(self) -> str:
        if self.name is None:
            name = "ODE System"
        else:
            name = self.name
        return (
            f"{name}"
            "--"
            f"\n{self.states},"
            f"\n{self.parameters},"
            f"\n{self.observables},"
            f"\n{self.num_drivers})"
        )

    @abstractmethod
    def build(self) -> ODECache:
        """Compile the system's ``dxdt`` and observables functions.

        Returns
        -------
        ODECache
            Cache holding the compiled ``dxdt_fn`` and
            ``observables_fn`` device functions, operation counts and
            an empty :class:`SolverHelperCache`.
        """

    def _update(self, updates: Dict[str, Any], silent: bool) -> Set[str]:
        """Apply settings to the specialiser, then to this system.

        Parameters
        ----------
        updates
            Setting names to new values.
        silent
            Whether :meth:`update` ignores unrecognised names.

        Returns
        -------
        set[str]
            The recognised names.
        """
        known = self._specialiser.compile_settings
        recognised = self._specialiser.update(updates, silent=True)
        # Pass the specialiser's fn_hash down when its settings change,
        # so the system rebuilds with the new generated source.
        if self._specialiser.compile_settings is not known:
            updates = {**updates, "fn_hash": self._specialiser.fn_hash}
        recognised |= self.update_compile_settings(updates, silent=True)
        return recognised

    def set_swept_parameters(
        self,
        names: Iterable[str],
        fixed: Optional[Mapping[str, float]] = None,
    ) -> None:
        """Choose which parameters vary across runs and fix the rest.

        Parameters
        ----------
        names
            Names of the parameters to sweep across runs, in any order.
        fixed
            Fixed values for non-swept parameters that differ from
            their defaults. Any parameter neither in ``names`` nor in
            ``fixed`` stays fixed at its default value.

        Raises
        ------
        KeyError
            If any name is not a parameter of the system.
        ValueError
            If a swept name repeats or also appears in ``fixed``.
        """
        names = tuple(names)
        fixed = dict(fixed or {})
        parameters = self._parameters
        # Spell the request out as strings, because _derived matches a
        # tuple or dict only when it is the same object.
        request = (
            parameters,
            ",".join(names),
            ",".join(f"{name}={value!r}" for name, value in fixed.items()),
        )
        compiled = self._derived(
            "compiled_parameters",
            request,
            lambda: ParameterSet.build(parameters, names, fixed),
        )
        self.update(compiled_parameters=compiled)

    def set_default_parameters(self, values: Mapping[str, float]) -> None:
        """Replace default parameter values and re-fix non-swept ones.

        Every parameter that is not currently swept is compiled at its
        updated default value.

        Parameters
        ----------
        values
            Parameter names mapped to new default values.

        Raises
        ------
        KeyError
            If any name is not a parameter of the system.
        """
        self._parameters = self._parameters.with_defaults(values)
        # Cubie copies fixed values into the compiled set on build, so
        # rebuild the set from the updated defaults.
        self.set_swept_parameters(self.swept_parameters)

    def set_initial_values(self, values: Mapping[str, float]) -> None:
        """Set the default initial values of states.

        Parameters
        ----------
        values
            State names mapped to new default initial values.

        Raises
        ------
        KeyError
            If a name is not a state of the system.
        """
        unknown = sorted(set(values) - set(self.states.names))
        if unknown:
            raise KeyError(f"{unknown} are not states of this system.")
        self._initial_values = VariableSet.of(
            State, {**self._initial_values.defaults, **values}
        )

    @property
    def swept_parameters(self) -> Tuple[str, ...]:
        """Return swept parameter names in parameter-array row order."""
        return self._specialiser.swept_parameters

    @property
    def fixed_parameter_values(self) -> Dict[str, float]:
        """Return fixed parameter values compiled into the GPU code."""
        return self._specialiser.fixed_parameter_values

    @property
    def parameters(self) -> ValuedSet:
        """Return every declared parameter with its default value."""
        return self._parameters

    @property
    def compiled_parameters(self) -> ParameterSet:
        """Return the :class:`ParameterSet` of the current build."""
        return self._specialiser.compiled_parameters

    @property
    def swept_set(self) -> ValuedSet:
        """Return swept parameters and their defaults in row order."""
        compiled = self.compiled_parameters
        parameters = self._parameters
        return self._derived(
            "swept_set",
            (compiled, parameters),
            lambda: parameters.subset(compiled.swept),
        )

    @property
    def states(self) -> ValuedSet:
        """Return every state with its default initial value.

        States without an explicit initial value default to ``0.0``.
        """
        layout = self.layout
        initial_values = self._initial_values
        return self._derived(
            "states",
            (layout, initial_values),
            lambda: ValuedSet(
                [
                    State(
                        state.name,
                        state.unit,
                        initial_values.defaults.get(state.name, 0.0),
                    )
                    for state in layout.states
                ]
            ),
        )

    @property
    def initial_values(self) -> ValuedSet:
        """Return every state with its default initial value.

        Alias for :attr:`states`.
        """
        return self.states

    @property
    def layout(self) -> SystemLayout:
        """Return the :class:`SystemLayout` for each solver buffer."""
        return self._specialiser.layout

    @property
    def observables(self) -> VariableSet:
        """Return the :class:`VariableSet` of declared observables."""
        return self.layout.observables

    @property
    def num_states(self) -> int:
        """Return the number of state variables."""
        return self.layout.states.n

    @property
    def num_observables(self) -> int:
        """Return the number of observable variables."""
        return self.layout.observables.n

    @property
    def num_parameters(self) -> int:
        """Return the total number of declared parameters."""
        return self._parameters.n

    @property
    def num_drivers(self) -> int:
        """Return drivers-buffer length (drivers plus derivatives)."""
        return self.layout.num_drivers

    @property
    def driver_derivatives(self) -> Tuple[Tuple[int, int], ...]:
        """Return ``(driver_index, order)`` driver-derivative pairs.

        Cubie places these derivatives after the driver values in the
        drivers buffer, in this order.
        """
        return self.layout.driver_derivatives

    @property
    def sizes(self) -> SystemSizes:
        """Return the :class:`SystemSizes` counts for this build."""
        return self._specialiser.sizes

    def __getstate__(self) -> dict:
        """Return pickled state with the build cache cleared."""
        state = dict(self.__dict__)
        state["_cache"] = None
        state["_cache_valid"] = False
        return state

    def copy(self) -> "BaseODE":
        """Return an independent deep copy without the build cache."""
        return deepcopy(self)

    @property
    def dxdt_fn(self):
        """Return the compiled right-hand-side device function.

        Signature: ``dxdt(state, parameters, drivers, observables, out,
        t)``.
        """
        return self.get_cached_output("dxdt_fn")

    @property
    def observables_fn(self) -> Callable:
        """Return the compiled observables device function.

        Signature: ``get_observables(state, parameters, drivers,
        observables, t)``.
        """
        return self.get_cached_output("observables_fn")

    @property
    def operation_count(self) -> int:
        """Return binary-operator count of ``dxdt`` and observables."""
        return self.get_cached_output("operation_counts").total(
            ("dxdt", "observables")
        )

    def get_solver_helper(
        self,
        role: str,
        **request_kwargs: Any,
    ) -> HelperResult:
        """Return the compiled solver helper for a role and variant.

        For helpers that depend on the mass matrix, cubie uses the
        system's :attr:`mass`.

        Parameters
        ----------
        role
            Registered role name or preconditioner type name.
        **request_kwargs
            Additional :class:`SolverHelperRequest` keyword arguments.

        Returns
        -------
        HelperResult
            Compiled device function and its metadata.

        Raises
        ------
        NotImplementedError
            Always raised on :class:`BaseODE`. Only
            :class:`~cubie.odesystems.SymbolicODE` generates solver
            helpers.
        """
        raise NotImplementedError(
            "Solver helpers are generated from symbolic systems; "
            f"{type(self).__name__} does not provide "
            f"'{role}'. Define the system through "
            "create_ODE_system or SymbolicODE to use implicit "
            "algorithms."
        )
