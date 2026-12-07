"""Symbolic ODE and DAE systems compiled to CUDA device functions.

Published Classes
-----------------
:class:`SymbolicODE`
    Cubie's symbolic ODE and DAE system class (built on
    :class:`~cubie.odesystems.baseODE.BaseODE`). Through it, cubie
    parses symbolic equations, specialises swept and fixed parameters,
    caches generated source on disk, and compiles CUDA device
    functions.

    >>> from cubie import create_ODE_system
    >>> ode = create_ODE_system(
    ...     dxdt="dx = -k * x",
    ...     states={"x": 1.0},
    ...     parameters={"k": 0.5},
    ... )
    >>> ode.num_states
    1

Published Functions
-------------------
:func:`create_ODE_system`
    Convenience wrapper around :meth:`SymbolicODE.create`.

    >>> from cubie import create_ODE_system
    >>> ode = create_ODE_system("dx = -x", states={"x": 1.0})
    >>> ode.num_states
    1

See Also
--------
:class:`~cubie.odesystems.baseODE.BaseODE`
    Base class for ODE systems with cache management and value
    containers.
:class:`~cubie.odesystems.symbolic.odefile.ODEFile`
    Disk-backed cache for generated factory functions.
:class:`~cubie.odesystems.symbolic.specialiser.SystemSpecialiser`
    Child factory cubie uses to specialise swept and fixed parameters.
:mod:`cubie.odesystems.symbolic.helper_registry`
    Concrete solver-helper roles used by
    :meth:`SymbolicODE.get_solver_helper`.
"""

from typing import (
    Any,
    Callable,
    Iterable,
    Optional,
    Sequence,
    Union,
)

from numpy import dtype as np_dtype, float32
from cubie.odesystems.symbolic.codegen.dxdt import (
    generate_dxdt_fac_code,
    generate_observables_fac_code,
)
from cubie.odesystems.symbolic.helper_registry import (
    helper_member_hash,
    helper_source_hash,
)
from cubie.odesystems.symbolic.odefile import ODEFile
from cubie.odesystems.symbolic.parsing import parse_system
from cubie.odesystems.symbolic.parsing.parsed_system import ParsedSystem
from cubie.odesystems.symbolic.specialiser import SystemSpecialiser
from cubie.odesystems.baseODE import BaseODE, ODECache
from cubie.odesystems.variables import ParameterSet
from cubie.odesystems.solver_helpers import (
    HelperResult,
    OperationCounts,
    SolverHelperRequest,
    device_function_operation_count,
)
from cubie._serialize import canonical_digest
from cubie._env import operation_ordering_default
from cubie._utils import PrecisionDType, is_devfunc
from cubie.time_logger import default_timelogger


def _operation_source_hash(fn_hash: str, operation_ordering: str) -> str:
    """Return the generated-source digest for one ordering policy.

    Parameters
    ----------
    fn_hash
        Specialised system hash from :attr:`SymbolicODE.fn_hash`.
    operation_ordering
        Operation-ordering policy name for code generation.

    Returns
    -------
    str
        Canonical hex digest keying the system's :class:`ODEFile`.
    """

    return canonical_digest(
        ("cubie-ode-source", fn_hash, operation_ordering)
    )


def create_ODE_system(
    dxdt: Union[str, Iterable[str], Callable],
    precision: PrecisionDType = float32,
    states: Optional[Union[dict[str, float], Iterable[str]]] = None,
    observables: Optional[Iterable[str]] = None,
    parameters: Optional[Union[dict[str, float], Iterable[str]]] = None,
    drivers: Optional[Union[Iterable[str], dict[str, Any]]] = None,
    user_functions: Optional[dict[str, Callable]] = None,
    user_function_derivatives: Optional[
        dict[str, Union[Callable, Sequence[Callable]]]
    ] = None,
    name: Optional[str] = None,
    strict: bool = False,
    state_priority: Optional[dict[str, float]] = None,
    irreducible: Optional[Iterable[str]] = None,
    simplify_options: Optional[dict[str, Any]] = None,
    operation_ordering: Optional[str] = None,
    swept_parameters: Optional[Iterable[str]] = None,
) -> "SymbolicODE":
    """Create a :class:`SymbolicODE` from equations or a callable.

    Parameters
    ----------
    dxdt
        System equations as a single string, an iterable of equation
        strings in ``lhs = rhs`` form, SymPy equations, or a Python
        callable. Write a callable with signature ``f(t, y, ...)`` where
        ``t`` is time, ``y`` is the state vector, and any extra
        arguments match parameter or driver names. You can access states
        as ``y[0]``, ``y["name"]`` or ``y.name``, and return a list,
        tuple or dict of derivative expressions.
    precision
        Floating-point precision cubie uses when compiling the system.
        Defaults to ``numpy.float32``.
    states
        State names as an iterable, or a dict of state names to default
        initial values.
    observables
        Names of algebraic variables you want to record as observables.
    parameters
        Parameter names as an iterable, or a dict of parameter names to
        default values. When a parameter has one fixed value across a
        batch, cubie compiles that value directly into the GPU code.
    drivers
        Names of time-dependent drivers you supply at solve time, as an
        iterable or a dict (cubie reads only the keys).
    user_functions
        Dict of names you call in ``dxdt`` to plain Python functions or
        CUDA device functions.
    user_function_derivatives
        Dict of user-function names to CUDA device functions that
        evaluate their analytic derivatives for implicit methods or DAE
        differentiation. You can also pass a list of derivative
        functions per name, lowest order first, where the order-``n``
        function accepts the original arguments followed by ``n``
        0-based argument indices.
    name
        Name cubie uses for the generated cache directory and module
        file. Defaults to ``unnamed_`` followed by the first eight
        characters of the parsed-system hash.
    strict
        When ``True``, cubie requires you to list every symbol in
        ``dxdt`` under ``states``, ``parameters``, ``observables`` or
        ``drivers``.
    state_priority
        Dict of variable names to numeric priorities for DAE state
        selection (cubie prefers higher-priority variables as solver
        states).
    irreducible
        Names of variables cubie must keep rather than eliminate during
        structural simplification.
    simplify_options
        Extra keyword arguments cubie forwards to
        :func:`structural_simplify
        <cubie.odesystems.symbolic.structural.structural_simplify>`
        when simplifying a DAE.
    operation_ordering
        Operation-ordering policy for generated code:
        ``"liveness_auto"``, ``"kahn"``, ``"greedy"`` or ``"dfs"``.
        Defaults to ``CUBIE_OPERATION_ORDERING`` (``"liveness_auto"``
        when unset).
    swept_parameters
        Names of parameters you plan to sweep across a batch. By
        default, cubie compiles every parameter in at its default value
        and automatically re-specialises the system when you sweep
        parameters in a solve. If you pass ``swept_parameters`` here,
        cubie specialises for those parameters immediately so it does
        not need to re-specialise on your first solve.

    Returns
    -------
    SymbolicODE
        Symbolic ODE or DAE system ready for compilation.
    """
    symbolic_ode = SymbolicODE.create(
        dxdt=dxdt,
        states=states,
        observables=observables,
        parameters=parameters,
        drivers=drivers,
        user_functions=user_functions,
        user_function_derivatives=user_function_derivatives,
        name=name,
        precision=precision,
        strict=strict,
        state_priority=state_priority,
        irreducible=irreducible,
        simplify_options=simplify_options,
        operation_ordering=operation_ordering,
        swept_parameters=swept_parameters,
    )
    return symbolic_ode


class SymbolicODE(BaseODE):
    """Cubie's symbolic ODE and DAE system class.

    :class:`SymbolicODE` is built on
    :class:`~cubie.odesystems.baseODE.BaseODE` and represents a
    symbolic ODE or DAE system that cubie compiles to CUDA device
    functions. You normally build a :class:`SymbolicODE` with
    :func:`create_ODE_system`, :meth:`SymbolicODE.create` or
    :func:`~cubie.odesystems.symbolic.load_cellml_model`, and pass it
    to :func:`~cubie.batchsolving.solver.solve_ivp` or
    :class:`~cubie.batchsolving.solver.Solver`. You can inspect its
    states, parameters, observables, drivers and units directly, or
    open the optional Qt editors with :meth:`parameters_gui` and
    :meth:`states_gui`.
    """

    def __init__(
        self,
        parsed_system: ParsedSystem,
        precision: PrecisionDType,
        name: Optional[str] = None,
        operation_ordering: Optional[str] = None,
        swept_parameters: Optional[Iterable[str]] = None,
    ):
        """Specialise a parsed system for a set of swept parameters.

        Cubie keeps the unspecialised :class:`ParsedSystem` alongside a
        :class:`SystemSpecialiser` child factory so that when you
        change swept or fixed parameters, cubie re-specialises the
        system without re-parsing it.

        Parameters
        ----------
        parsed_system
            Parsed system with every parameter kept as a symbol.
        precision
            Floating-point precision cubie uses for generated kernels.
        name
            Name cubie uses for generated cache files. Defaults to
            ``unnamed_`` followed by the first eight characters of the
            parsed-system hash, which stays identical regardless of
            which parameters you sweep.
        operation_ordering
            Operation-ordering policy for generated code. Defaults to
            ``CUBIE_OPERATION_ORDERING`` (``"liveness_auto"`` when
            unset).
        swept_parameters
            Names of parameters you plan to sweep across a batch. By
            default, cubie compiles every parameter in at its default
            value and automatically re-specialises the system when you
            sweep parameters in a solve. If you pass
            ``swept_parameters`` here, cubie specialises for those
            parameters immediately so it does not need to re-specialise
            on your first solve.
        """
        if operation_ordering is None:
            operation_ordering = operation_ordering_default()
        self._parsed_system = parsed_system
        if name is None:
            name = f"unnamed_{parsed_system.definition_hash[:8]}"
        declared = parsed_system.declared_parameters
        specialiser = SystemSpecialiser(
            parsed_system, ParameterSet.build(declared, swept_parameters or ())
        )
        # Keep every declared initial value, including values for
        # states cubie removes during simplification, so cubie still
        # has your initial value if a later specialisation keeps it.
        super().__init__(
            precision,
            declared,
            specialiser,
            initial_values=parsed_system.states,
            operation_ordering=operation_ordering,
            name=name,
        )
        self.gen_file = ODEFile(
            name,
            _operation_source_hash(
                self.fn_hash,
                self.compile_settings.operation_ordering,
            ),
        )

    @property
    def equations(self):
        """Specialised equations with fixed parameter values folded."""
        return self._specialiser.equations

    @property
    def user_functions(self) -> dict[str, Callable]:
        """User callables cubie injects into generated modules."""
        return self._specialiser.functions

    @property
    def fn_hash(self) -> str:
        """Hash of the specialised equations, layout and bindings."""
        return self._specialiser.fn_hash

    @classmethod
    def create(
        cls,
        dxdt: Union[str, Iterable[str], Callable],
        precision: PrecisionDType,
        states: Optional[Union[dict[str, float], Iterable[str]]] = None,
        observables: Optional[Iterable[str]] = None,
        parameters: Optional[Union[dict[str, float], Iterable[str]]] = None,
        drivers: Optional[Union[Iterable[str], dict[str, Any]]] = None,
        user_functions: Optional[dict[str, Callable]] = None,
        user_function_derivatives: Optional[
            dict[str, Union[Callable, Sequence[Callable]]]
        ] = None,
        name: Optional[str] = None,
        strict: bool = False,
        state_units: Optional[Union[dict[str, str], Iterable[str]]] = None,
        parameter_units: Optional[Union[dict[str, str], Iterable[str]]] = None,
        observable_units: Optional[
            Union[dict[str, str], Iterable[str]]
        ] = None,
        driver_units: Optional[Union[dict[str, str], Iterable[str]]] = None,
        state_priority: Optional[dict[str, float]] = None,
        irreducible: Optional[Iterable[str]] = None,
        simplify_options: Optional[dict[str, Any]] = None,
        operation_ordering: Optional[str] = None,
        swept_parameters: Optional[Iterable[str]] = None,
    ) -> "SymbolicODE":
        """Parse symbolic inputs and instantiate a :class:`SymbolicODE`.

        Parameters
        ----------
        dxdt
            System equations as a single string, an iterable of
            equation strings in ``lhs = rhs`` form, SymPy equations, or
            a Python callable with a ``(t, y, ...)`` signature.
        precision
            Floating-point precision cubie uses when compiling the
            system.
        states
            State names as an iterable, or a dict of state names to
            default initial values.
        observables
            Names of algebraic variables you want to record as
            observables.
        parameters
            Parameter names as an iterable, or a dict of parameter
            names to default values.
        drivers
            Names of time-dependent drivers you supply at solve time,
            as an iterable or a dict (cubie reads only the keys).
        user_functions
            Dict of names you call in ``dxdt`` to plain Python
            functions or CUDA device functions.
        user_function_derivatives
            Dict of user-function names to CUDA device functions that
            evaluate their analytic derivatives for implicit methods or
            DAE differentiation. You can also pass a list of derivative
            functions per name, lowest order first, where the
            order-``n`` function accepts the original arguments
            followed by ``n`` 0-based argument indices.
        name
            Name cubie uses for the generated cache directory and
            module file. Defaults to ``unnamed_`` followed by the first
            eight characters of the parsed-system hash.
        strict
            When ``True``, cubie requires you to list every symbol in
            ``dxdt`` under ``states``, ``parameters``, ``observables``
            or ``drivers``.
        state_units
            Optional unit strings for states. Defaults to
            ``"dimensionless"``.
        parameter_units
            Optional unit strings for parameters. Defaults to
            ``"dimensionless"``.
        observable_units
            Optional unit strings for observables. Defaults to
            ``"dimensionless"``.
        driver_units
            Optional unit strings for drivers. Defaults to
            ``"dimensionless"``.
        state_priority
            Dict of variable names to numeric priorities for DAE state
            selection (cubie prefers higher-priority variables as
            solver states).
        irreducible
            Names of variables cubie must keep rather than eliminate
            during structural simplification.
        simplify_options
            Extra keyword arguments cubie forwards to
            :func:`structural_simplify
            <cubie.odesystems.symbolic.structural.structural_simplify>`
            when simplifying a DAE.
        operation_ordering
            Operation-ordering policy for generated code:
            ``"liveness_auto"``, ``"kahn"``, ``"greedy"`` or ``"dfs"``.
            Defaults to ``CUBIE_OPERATION_ORDERING``.
        swept_parameters
            Names of parameters you plan to sweep across a batch. By
            default, cubie compiles every parameter in at its default
            value and automatically re-specialises the system when you
            sweep parameters in a solve. If you pass
            ``swept_parameters`` here, cubie specialises for those
            parameters immediately so it does not need to re-specialise
            on your first solve.

        Returns
        -------
        SymbolicODE
            Symbolic ODE or DAE system ready for compilation.
        """

        # Register timing event for parsing once per session.
        default_timelogger.register_event(
            "symbolic_ode_parsing",
            "codegen",
            "Codegen time for symbolic ODE parsing",
        )

        # Time symbolic parsing and specialisation.
        default_timelogger.start_event("symbolic_ode_parsing")
        parsed_system = parse_system(
            dxdt=dxdt,
            states=states,
            observables=observables,
            parameters=parameters,
            drivers=drivers,
            user_functions=user_functions,
            user_function_derivatives=user_function_derivatives,
            strict=strict,
            state_units=state_units,
            parameter_units=parameter_units,
            observable_units=observable_units,
            driver_units=driver_units,
            state_priority=state_priority,
            irreducible=irreducible,
            simplify_options=simplify_options,
        )
        symbolic_ode = cls(
            parsed_system,
            precision,
            name=name,
            operation_ordering=operation_ordering,
            swept_parameters=swept_parameters,
        )
        default_timelogger.stop_event("symbolic_ode_parsing")
        return symbolic_ode

    @property
    def state_units(self) -> dict[str, str]:
        """Unit strings for state variables, keyed by name."""
        return self.states.units

    @property
    def parameter_units(self) -> dict[str, str]:
        """Unit strings for parameters, keyed by name."""
        return self.parameters.units

    @property
    def observable_units(self) -> dict[str, str]:
        """Unit strings for observables, keyed by name."""
        return self.observables.units

    @property
    def driver_units(self) -> dict[str, str]:
        """Unit strings for drivers, keyed by name."""
        return self.layout.drivers.units

    def _device_function_injections(self) -> dict[str, Callable]:
        """Collect user device callables to attach to the module.

        Because cubie imports each generated module standalone, cubie
        attaches user CUDA device functions (and any derivative helpers
        or parser aliases) as attributes on that module before invoking
        a generated factory.

        Returns
        -------
        dict[str, Callable]
            User device callables keyed by the names cubie prints in
            the generated source.
        """
        functions = self.user_functions or {}
        injections = {
            name: func for name, func in functions.items() if is_devfunc(func)
        }
        # When cubie parses equation strings, it renames user functions
        # with a trailing underscore, so inject each device callable
        # under its alias as well.
        for alias, original in self.equations.function_aliases.items():
            func = functions.get(original)
            if func is not None and is_devfunc(func):
                injections[alias] = func
        return injections

    def build(self) -> ODECache:
        """Compile the ``dxdt`` and ``observables`` factories.

        Returns
        -------
        ODECache
            Cache containing the compiled ``dxdt`` and ``observables``
            device functions and their operation counts.
        """
        numba_precision = self.numba_precision
        lineinfo = self.compile_settings.lineinfo
        source_hash = _operation_source_hash(
            self.fn_hash,
            self.compile_settings.operation_ordering,
        )
        if self.gen_file.fn_hash != source_hash:
            self.gen_file = ODEFile(self.name, source_hash)

        dxdt_code = None
        if not self.gen_file.function_is_cached("dxdt_factory"):
            dxdt_code = generate_dxdt_fac_code(
                self.equations,
                self.layout,
                "dxdt_factory",
                operation_ordering=(
                    self.compile_settings.operation_ordering
                ),
            )
        dxdt_factory, _ = self.gen_file.import_function(
            "dxdt_factory",
            dxdt_code,
            injections=self._device_function_injections(),
        )
        dxdt_func = dxdt_factory(
            numba_precision,
            lineinfo=lineinfo,
        )

        obs_code = None
        if not self.gen_file.function_is_cached("observables_factory"):
            obs_code = generate_observables_fac_code(
                self.equations, self.layout,
                func_name="observables_factory",
                operation_ordering=(
                    self.compile_settings.operation_ordering
                ),
            )
        observables_factory, _ = self.gen_file.import_function(
            "observables_factory",
            obs_code,
            injections=self._device_function_injections(),
        )
        observables_fn = observables_factory(
            numba_precision,
            lineinfo=lineinfo,
        )

        return ODECache(
            dxdt_fn=dxdt_func,
            observables_fn=observables_fn,
            operation_counts=OperationCounts(
                dxdt=device_function_operation_count(dxdt_func),
                observables=device_function_operation_count(
                    observables_fn
                ),
            ),
        )

    def get_parameters_info(self) -> list[dict]:
        """Return names, default values and units for all parameters.

        Returns
        -------
        list[dict]
            List of dicts, each with ``'name'``, ``'value'`` and
            ``'unit'`` keys.
        """
        return [
            {
                'name': parameter.name,
                'value': parameter.default,
                'unit': parameter.unit,
            }
            for parameter in self.parameters
        ]

    def get_states_info(self) -> list[dict]:
        """Return names, default initial values and units for states.

        Returns
        -------
        list[dict]
            List of dicts, each with ``'name'``, ``'value'`` and
            ``'unit'`` keys.
        """
        return [
            {
                'name': state.name,
                'value': state.default,
                'unit': state.unit,
            }
            for state in self.states
        ]

    def parameters_gui(self, blocking: bool = True) -> None:
        # no cover: start
        """Launch a Qt editor dialog for viewing and editing parameters.

        Parameters
        ----------
        blocking
            When ``True`` (default), wait until you close the dialog.
            When ``False``, return immediately while the dialog stays
            open.

        Notes
        -----
        You need an installed Qt binding (PyQt6, PyQt5, PySide6 or
        PySide2) to open this dialog.

        Examples
        --------
        >>> from cubie import create_ODE_system
        >>> ode = create_ODE_system(
        ...     "dx = -k * x", states={"x": 1.0}, parameters={"k": 0.5}
        ... )
        >>> ode.parameters_gui()  # doctest: +SKIP
        """
        from cubie.gui.parameters_editor import show_parameters_editor
        show_parameters_editor(self, blocking=blocking)
        # no cover: end

    def states_gui(self, blocking: bool = True) -> None:
        # no cover: start
        """Launch a Qt editor dialog for viewing and editing states.

        Parameters
        ----------
        blocking
            When ``True`` (default), wait until you close the dialog.
            When ``False``, return immediately while the dialog stays
            open.

        Notes
        -----
        You need an installed Qt binding (PyQt6, PyQt5, PySide6 or
        PySide2) to open this dialog.

        Examples
        --------
        >>> from cubie import create_ODE_system
        >>> ode = create_ODE_system(
        ...     "dx = -k * x", states={"x": 1.0}, parameters={"k": 0.5}
        ... )
        >>> ode.states_gui()  # doctest: +SKIP
        """
        from cubie.gui.states_editor import show_states_editor
        show_states_editor(self, blocking=blocking)
        # no cover: end

    def get_solver_helper(
        self,
        role: str,
        **request_kwargs: Any,
    ) -> HelperResult:
        """Return a compiled solver-helper device function and metadata.

        Parameters
        ----------
        role
            Registered role name (such as ``"linear_operator"``,
            ``"residual"`` or ``"lu_solve"``) or preconditioner type
            name (``"neumann"``, ``"jacobi"`` or ``"none"``).
        **request_kwargs
            Additional :class:`SolverHelperRequest` fields:
            ``jacobian_at``, ``prefactored``, ``stacked``,
            ``operator_beta``, ``operator_gamma``, ``a_ij``,
            ``preconditioner_order``, ``stage_coefficients``,
            ``stage_nodes``, ``unroll_solver_element`` and
            ``unroll_other_small``.

        Returns
        -------
        HelperResult
            Compiled device function and its metadata. For cached
            Jacobian-based helpers, cubie also populates
            ``prepare_jac`` and ``cached_auxiliary_count``.

        Notes
        -----
        For mass-consuming helpers, cubie reads :attr:`mass` to choose
        between plain and mass-matrix forms. Cubie caches each helper
        per build so repeated requests return the same
        :class:`HelperResult`, and requests that share generated source
        reuse one factory function on disk.
        """
        request = SolverHelperRequest(role=role, **request_kwargs)
        role = request.role

        event_name = (
            f"solver_helper_{role.name}_{request.variant.value}"
        )
        default_timelogger.register_event(
            event_name,
            "codegen",
            f"Codegen time for solver helper {role.name} "
            f"({request.variant.value})",
        )

        # Run role validation on every request, including cache hits.
        role.validate(self, request)

        helpers = self.get_cached_output("helpers")

        # Key the generated factory name by its full source hash.
        source_hash = helper_source_hash(self, request)
        factory_name = (
            f"{role.name}_{request.variant.value}_s{source_hash}"
        )

        if source_hash not in helpers.factories:
            is_cached = self.gen_file.function_is_cached(factory_name)
            default_timelogger.start_event(event_name, skipped=is_cached)
            code = None
            if not is_cached:
                code = role.generate(self, request, factory_name)
            factory, _ = self.gen_file.import_function(
                factory_name,
                code,
                injections=self._device_function_injections(),
            )
            default_timelogger.stop_event(event_name)
            helpers.factories[source_hash] = factory
        factory = helpers.factories[source_hash]

        config = self.compile_settings
        precision = config.precision
        available_args = {
            "precision": self.numba_precision,
            "order": request.preconditioner_order,
            "lineinfo": config.lineinfo,
            "unroll_solver_element": request.unroll_solver_element,
            "unroll_other_small": request.unroll_other_small,
        }
        canonical_by_name = {
            "precision": np_dtype(precision).name,
            "order": int(request.preconditioner_order),
            "lineinfo": bool(config.lineinfo),
            "unroll_solver_element": request.unroll_solver_element,
            "unroll_other_small": request.unroll_other_small,
        }
        canonical_args = tuple(
            (name, canonical_by_name[name])
            for name in role.factory_args
        )
        member_hash = helper_member_hash(source_hash, canonical_args)

        member = helpers.members.get(member_hash)
        if member is not None:
            return member

        bound_kwargs = {
            name: available_args[name] for name in role.factory_args
        }
        device_function = factory(**bound_kwargs)
        # Fetch the companion prepare helper for cached variants.
        prepare_member = None
        if (
            request.variant.uses_cached_aux
            and role.jacobian_carrying
            and not role.is_prepare_helper
        ):
            prepare_kwargs = role.prepare_request_kwargs(request)
            prepare_member = self.get_solver_helper(
                prepare_kwargs.pop("role"),
                **prepare_kwargs,
            )
        # Read auxiliary and sparse-LU buffer sizes from the factory.
        aux_count = factory.aux_count
        if aux_count is None and prepare_member is not None:
            aux_count = prepare_member.cached_auxiliary_count
        member = HelperResult(
            device_function=device_function,
            cached_auxiliary_count=aux_count,
            prepare_jac=(
                prepare_member.device_function
                if prepare_member is not None
                else None
            ),
            lu_nnz=factory.lu_nnz,
            operation_count=device_function_operation_count(
                device_function
            ),
            prepare_operation_count=(
                prepare_member.operation_count
                if prepare_member is not None
                else 0
            ),
        )
        helpers.members[member_hash] = member
        return member
