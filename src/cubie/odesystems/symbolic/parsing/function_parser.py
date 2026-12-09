"""Bridge function inspection output to the parser's equation format.

In this module, cubie converts AST metadata from
:func:`inspect_ode_function` into
``(equation_map, funcs, new_params)`` for
:func:`~cubie.odesystems.symbolic.parsing.parser.parse_system`.

Published Functions
-------------------
:func:`parse_function_input`
    Convert a callable ODE definition into structured equation data.
:func:`infer_function_states`
    Derive state names from a callable when ``states`` is omitted.
"""

from collections import OrderedDict
from typing import (
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import ast
import warnings

import sympy as sp

from cubie.odesystems.symbolic.parsing.function_inspector import (
    AstToSympyConverter,
    FunctionInspection,
    _resolve_func_name,
    inspect_ode_function,
)
from cubie.odesystems.symbolic.parsing.parse_primitives import (
    EquationWarning,
    KNOWN_FUNCTIONS,
    TIME_SYMBOL,
    _build_sympy_user_functions,
)


def _symbol(name: str) -> sp.Symbol:
    """Return the real SymPy symbol called ``name``."""
    return sp.Symbol(name, real=True)


def parse_function_input(
    func: Callable,
    declared_states: List[str],
    parameters: Sequence[str] = (),
    drivers: Sequence[str] = (),
    observables: Optional[List[str]] = None,
    user_functions: Optional[Dict[str, Callable]] = None,
    user_function_derivatives: Optional[
        Dict[str, Union[Callable, Sequence[Callable]]]
    ] = None,
    strict: bool = False,
) -> Tuple[
    List[Tuple[sp.Symbol, sp.Expr]],
    Dict[str, Callable],
    List[sp.Symbol],
]:
    """Convert a callable ODE definition into structured equations.

    Parameters
    ----------
    func
        Python function defining the ODE right-hand side.
    declared_states
        State names in written order. Cubie binds ``y[i]`` to the
        ``i``-th name and maps the ``i``-th entry of a list or tuple
        return to its derivative.
    parameters
        Declared parameter names, read by name through the first
        container argument after the state (such as ``p.k`` or
        ``p["k"]``) or through a matching scalar argument.
    drivers
        Declared driver names, read by name through the second
        container argument (such as ``d.forcing``) or through a
        matching scalar argument.
    observables
        Observable variable names to extract from local assignments.
    user_functions
        Mapping of callable names used in the function body to their
        implementations. Cubie inlines non-device callables symbolically
        and keeps device functions and callables with derivative helpers
        as symbolic calls.
    user_function_derivatives
        Mapping of callable names to derivative helper functions.
    strict
        When ``True``, cubie raises ``ValueError`` on undeclared
        container or scalar accesses instead of inferring new
        parameters.

    Returns
    -------
    tuple
        ``(equation_map, funcs, new_params)`` for
        :func:`~cubie.odesystems.symbolic.parsing.parser.parse_system`.
    """
    if observables is None:
        observables = []

    inspection = inspect_ode_function(func)
    state_order = [str(name) for name in declared_states]
    parameters = [str(name) for name in parameters]
    drivers = [str(name) for name in drivers]
    symbol_map, new_params = _build_symbol_map(
        inspection,
        parameters,
        drivers,
        observables,
        strict=strict,
        state_order=state_order,
    )

    parse_locals, _, dev_map = _build_sympy_user_functions(
        user_functions or {}, {}, user_function_derivatives
    )
    symbolic_user_names = {
        name for name, is_dev in dev_map.items() if is_dev
    }
    symbolic_user_names |= set((user_function_derivatives or {}).keys())

    dxdt_alias_set = {f"d{name}" for name in state_order}
    inline_assignments = {
        name: node
        for name, node in inspection.assignments.items()
        if name in dxdt_alias_set
    }
    name_hints = _build_name_hints(
        inspection, parameters, drivers, state_order
    )

    converter = AstToSympyConverter(
        symbol_map,
        user_callables=user_functions or {},
        user_function_classes=parse_locals,
        symbolic_user_names=symbolic_user_names,
        inline_assignments=inline_assignments,
        strict_names=True,
        name_hints=name_hints,
    )

    state_names = sorted(state_order)
    dxdt_names = [f"d{name}" for name in state_names]

    # Auxiliary assignments (non-state, non-observable locals). Their
    # symbols are seeded into the map before any conversion so that
    # return expressions and other auxiliaries can reference them.
    observable_set = set(observables)
    dxdt_set = set(dxdt_names)
    state_set = set(state_names)
    aux_names = []
    for name, expr_node in inspection.assignments.items():
        if name in observable_set or name in dxdt_set or name in state_set:
            continue
        if name in inspection.parameter_args:
            continue
        if name == inspection.state_param:
            continue
        # Skip aliases that are direct state/parameter accesses
        if _is_access_alias(expr_node, inspection):
            continue
        aux_names.append(name)
        if name not in symbol_map:
            symbol_map[name] = sp.Symbol(name, real=True)

    # Convert return expressions to derivative equations.
    # Local assignments whose names collide with dxdt symbols (e.g.
    # ``dx = expr``) are inlined so the return resolves to the RHS
    # expression rather than the dxdt output symbol.
    ret_value = inspection.return_node.value
    ret_exprs = _unpack_return(
        ret_value, converter, inspection.assignments
    )

    if len(ret_exprs) != len(state_order):
        raise ValueError(
            f"Return has {len(ret_exprs)} elements but system has "
            f"{len(state_order)} states: {state_order}"
        )

    # Build equation map: auxiliaries first, then observables, then dxdt
    equation_map: List[Tuple[sp.Symbol, sp.Expr]] = []

    for name in aux_names:
        sym = symbol_map[name]
        rhs = converter.convert(inspection.assignments[name])
        equation_map.append((sym, rhs))

    # Observable assignments
    for obs_name in observables:
        if obs_name in inspection.assignments:
            rhs = converter.convert(inspection.assignments[obs_name])
            equation_map.append((_symbol(obs_name), rhs))

    # State derivative equations
    if isinstance(ret_value, ast.Dict):
        # Dict return: keys map to state names
        for key_node, expr in zip(ret_value.keys, ret_exprs):
            if isinstance(key_node, ast.Constant):
                sname = key_node.value
            else:
                raise ValueError(
                    "Dict return keys must be string literals"
                )
            if sname not in state_set:
                raise ValueError(
                    f"Dict return key '{sname}' is not a declared state"
                )
            equation_map.append((_symbol(f"d{sname}"), expr))
    else:
        # List/tuple return: positional against the written state order
        for i, expr in enumerate(ret_exprs):
            equation_map.append((_symbol(f"d{state_order[i]}"), expr))

    funcs = _resolve_called_functions(
        inspection.function_calls, user_functions
    )

    return equation_map, funcs, new_params


def _resolve_called_functions(
    function_calls: Set[str],
    user_functions: Optional[Dict[str, Callable]],
) -> Dict[str, Callable]:
    """Map called names to callables, mirroring ``_process_calls``.

    Parameters
    ----------
    function_calls
        Raw call names collected during AST inspection.
    user_functions
        User-provided callable mapping.

    Returns
    -------
    dict
        Resolved callables keyed by the names used in the function body.
        Cubie omits unknown names and raises ``NotImplementedError`` on
        reachable unknown calls during expression conversion.
    """
    resolved: Dict[str, Callable] = {}
    ufuncs = user_functions or {}
    for called in function_calls:
        bare = _resolve_func_name(called)
        if called in ufuncs:
            resolved[called] = ufuncs[called]
        elif bare in ufuncs:
            resolved[bare] = ufuncs[bare]
        elif bare in KNOWN_FUNCTIONS:
            resolved[bare] = KNOWN_FUNCTIONS[bare]
    return resolved


def _build_name_hints(
    inspection: FunctionInspection,
    parameters: Sequence[str],
    drivers: Sequence[str],
    states: Sequence[str],
) -> Dict[str, str]:
    """Suggest container spellings for declared-but-bare names.

    Parameters
    ----------
    inspection
        Result of AST analysis.
    parameters, drivers, states
        Declared parameter, driver and state names.

    Returns
    -------
    dict
        Mapping from declared symbol names to the container spelling to
        suggest in unknown-name errors.
    """
    hints: Dict[str, str] = {}
    parameter_base, driver_base = _container_roles(inspection)
    for name in parameters:
        hints[name] = f"{parameter_base or 'p'}.{name}"
    for name in drivers:
        hints[name] = f"{driver_base or 'd'}.{name}"
    for name in states:
        hints.setdefault(name, f"{inspection.state_param}.{name}")
    return hints


def infer_function_states(func: Callable) -> Dict[str, float]:
    """Derive state names from a callable when ``states`` is omitted.

    Parameters
    ----------
    func
        Python function defining the ODE right-hand side.

    Returns
    -------
    dict
        Inferred state names mapped to ``0.0``, in state order.

    Raises
    ------
    ValueError
        If the function returns a list or tuple while accessing states
        by name, so cubie cannot match return positions to state names.

    Notes
    -----
    When the function returns a dict, cubie takes the state names and
    order from its keys. When it returns a list, tuple or scalar with
    purely positional state access (``y[0]``, ``y[1]``), cubie matches
    return position ``i`` to state ``i`` and synthesises names from the
    state argument (``y0``, ``y1``, ...). When it returns a list or
    tuple with attribute or string state access, cubie raises
    ``ValueError``.
    """
    inspection = inspect_ode_function(func)
    ret_value = inspection.return_node.value

    if isinstance(ret_value, ast.Dict):
        names = []
        for key_node in ret_value.keys:
            if not (
                isinstance(key_node, ast.Constant)
                and isinstance(key_node.value, str)
            ):
                raise ValueError(
                    "Dict return keys must be string literals"
                )
            names.append(key_node.value)
        return {name: 0.0 for name in names}

    patterns = {a["pattern_type"] for a in inspection.state_accesses}
    patterns.discard("expr")
    patterns.discard("name")
    if patterns <= {"int"}:
        if isinstance(ret_value, (ast.List, ast.Tuple)):
            count = len(ret_value.elts)
        else:
            count = 1
        int_keys = [
            a["key"]
            for a in inspection.state_accesses
            if a["pattern_type"] == "int"
        ]
        if int_keys:
            count = max(count, max(int_keys) + 1)
        prefix = inspection.state_param
        return {f"{prefix}{i}": 0.0 for i in range(count)}

    raise ValueError(
        "Cannot infer state names: the function returns a list/tuple "
        "but accesses states by name, so return positions carry no "
        "state binding. Pass states=..., or return a dict keyed by "
        "state name."
    )


def _container_roles(
    inspection: FunctionInspection,
) -> Tuple[Optional[str], Optional[str]]:
    """Return the parameter and driver container argument names.

    Parameters
    ----------
    inspection
        Result of AST analysis.

    Returns
    -------
    tuple
        ``(parameter_base, driver_base)``. These are the names of the
        first and second extra arguments that the function reads as
        containers, and each is ``None`` when the function has no such
        argument.

    Raises
    ------
    ValueError
        If the function takes more than two container arguments.
    """
    scalar_set = set(inspection.scalar_params)
    containers = [
        arg for arg in inspection.parameter_args if arg not in scalar_set
    ]
    if len(containers) > 2:
        raise ValueError(
            f"The ODE function takes {len(containers)} container "
            f"arguments after the state ({containers}). Pass the "
            f"parameters in the first and the drivers in the second."
        )
    containers += [None, None]
    return containers[0], containers[1]


def _build_symbol_map(
    inspection: FunctionInspection,
    parameters: List[str],
    drivers: List[str],
    observables: List[str],
    state_order: List[str],
    strict: bool = False,
) -> Tuple[Dict[str, sp.Basic], List[sp.Symbol]]:
    """Build a mapping from function-local names to SymPy symbols.

    Parameters
    ----------
    inspection
        Result of AST analysis.
    parameters, drivers
        Declared parameter and driver names.
    observables
        Declared observable names.
    strict
        When ``True``, cubie raises ``ValueError`` on undeclared
        container or scalar accesses instead of inferring new
        parameters.
    state_order
        State names in written order, used for positional access.

    Returns
    -------
    tuple
        ``(symbol_map, inferred_params)`` — the variable name to SymPy
        symbol/expression mapping, and parameter symbols inferred from
        undeclared container accesses in non-strict mode.
    """
    smap: Dict[str, sp.Basic] = {}

    # Time parameter
    smap[inspection.param_names[0]] = TIME_SYMBOL

    state_names = list(state_order)
    state_symbols = [_symbol(name) for name in state_names]
    state_set = set(state_names)

    # State accesses: build lookup keys for subscript/attribute patterns
    for acc in inspection.state_accesses:
        key = acc["key"]
        ptype = acc["pattern_type"]
        if ptype == "int":
            if 0 <= key < len(state_names):
                sym = state_symbols[key]
                lookup = f"{acc['base']}[{key}]"
                smap[lookup] = sym
            else:
                raise ValueError(
                    f"State access '{acc['base']}[{key}]' is out of "
                    f"range: the system has {len(state_names)} "
                    f"states: {state_names}"
                )
        elif ptype == "string":
            if key in state_set:
                sym = _symbol(key)
                lookup = f"{acc['base']}[{key!r}]"
                smap[lookup] = sym
            else:
                raise ValueError(
                    f"Unknown state '{key}' accessed as "
                    f"'{acc['base']}[{key!r}]'. Declared states: "
                    f"{state_names}"
                )
        elif ptype == "attribute":
            if key in state_set:
                sym = _symbol(key)
                lookup = f"{acc['base']}.{key}"
                smap[lookup] = sym
            else:
                raise ValueError(
                    f"Unknown state '{key}' accessed as "
                    f"'{acc['base']}.{key}'. Declared states: "
                    f"{state_names}"
                )

    # Read parameters through the first container argument and drivers
    # through the second, by name only. We refuse positional access
    # because the arrays hold their variables in name order, not in
    # the order the user wrote them.
    inferred_params: "OrderedDict[str, sp.Symbol]" = OrderedDict()
    parameter_base, driver_base = _container_roles(inspection)
    parameter_set = set(parameters)
    driver_set = set(drivers)
    for acc in inspection.parameter_accesses:
        key = acc["key"]
        ptype = acc["pattern_type"]
        base = acc["base"]
        if ptype not in ("int", "string", "attribute"):
            continue
        if ptype == "int":
            raise ValueError(
                f"Container access '{base}[{key}]' reads by position. "
                f"Read parameters and drivers by name, as "
                f"'{base}.name' or '{base}[\"name\"]'."
            )
        if ptype == "string":
            lookup = f"{base}[{key!r}]"
        else:
            lookup = f"{base}.{key}"

        target_sym = None
        if base == driver_base:
            if key in driver_set:
                target_sym = _symbol(key)
            elif key in parameter_set:
                raise ValueError(
                    f"'{key}' is a parameter but was accessed as "
                    f"'{lookup}' on the driver argument. Read it "
                    f"through the parameter argument: "
                    f"'{parameter_base}.{key}'."
                )
        elif key in parameter_set:
            target_sym = _symbol(key)
        elif key in driver_set:
            raise ValueError(
                f"'{key}' is a driver but was accessed as '{lookup}' "
                f"through the parameter argument '{base}'. Read drivers "
                f"through the argument after the parameters, as "
                f"'d.{key}' in 'def f(t, y, p, d)'."
            )

        if target_sym is None:
            if key in state_set:
                raise ValueError(
                    f"'{key}' is a state but was accessed as "
                    f"'{lookup}'. Access states through the state "
                    f"argument: '{inspection.state_param}.{key}'."
                )
            if key in observables:
                raise ValueError(
                    f"'{key}' is an observable but was accessed as "
                    f"'{lookup}'. Observables are assigned locally in "
                    f"the function body and referenced by bare name."
                )
            if base == driver_base:
                raise ValueError(
                    f"'{key}' is not a declared driver but was accessed "
                    f"as '{lookup}' on the driver argument. Declare it "
                    f"in drivers."
                )
            if strict:
                raise ValueError(
                    f"Container access '{lookup}' does not match any "
                    f"declared parameter or driver, and "
                    f"strict=True forbids inference. Declare '{key}' "
                    f"or set strict=False."
                )
            if key in inferred_params:
                target_sym = inferred_params[key]
            else:
                target_sym = sp.Symbol(key, real=True)
                inferred_params[key] = target_sym
                warnings.warn(
                    f"Container access '{lookup}' does not match any "
                    f"declared parameter or driver; "
                    f"'{key}' was added as a parameter with a "
                    f"default value of 0.0.",
                    EquationWarning,
                    stacklevel=3,
                )
        smap[lookup] = target_sym

    # Scalar extra arguments bind to the like-named declared symbol
    # (SciPy's args= convention: def f(t, y, mu, k) with mu, k
    # declared as parameters or drivers).
    for arg_name in inspection.scalar_params:
        target_sym = None
        if arg_name in parameters or arg_name in drivers:
            target_sym = _symbol(arg_name)
        if target_sym is None:
            if arg_name in state_set:
                raise ValueError(
                    f"Scalar argument '{arg_name}' matches a declared "
                    f"state. States are passed together in the second "
                    f"argument; access '{arg_name}' as "
                    f"'{inspection.state_param}.{arg_name}'."
                )
            if strict:
                raise ValueError(
                    f"Scalar argument '{arg_name}' does not match any "
                    f"declared parameter or driver, and "
                    f"strict=True forbids inference. Declare "
                    f"'{arg_name}' or set strict=False."
                )
            if arg_name in inferred_params:
                target_sym = inferred_params[arg_name]
            else:
                target_sym = sp.Symbol(arg_name, real=True)
                inferred_params[arg_name] = target_sym
                warnings.warn(
                    f"Scalar argument '{arg_name}' does not match any "
                    f"declared parameter or driver; it was "
                    f"added as a parameter with a default value of "
                    f"0.0.",
                    EquationWarning,
                    stacklevel=3,
                )
        smap[arg_name] = target_sym

    # Map local alias assignments directly to their state symbols.
    for name, expr_node in inspection.assignments.items():
        sym = _resolve_alias(expr_node, inspection, smap)
        if sym is not None:
            smap[name] = sym

    # NOTE: dxdt symbols (dx, dv, ...) are intentionally NOT added to
    # the symbol map.  Users commonly write ``dx = expr; return [dx]``
    # and those Names must resolve to their assigned expression, not to
    # the dxdt output symbol (which would create a circular reference).

    # Observable symbols
    for obs_name in observables:
        smap[obs_name] = _symbol(obs_name)

    return smap, list(inferred_params.values())


def _resolve_alias(
    expr_node: ast.expr,
    inspection: FunctionInspection,
    smap: Dict[str, sp.Basic],
) -> Optional[sp.Basic]:
    """Return the symbol for a direct state or parameter access."""
    if isinstance(expr_node, ast.Subscript):
        if isinstance(expr_node.value, ast.Name):
            base = expr_node.value.id
            slc = expr_node.slice
            if isinstance(slc, ast.Constant):
                key = slc.value
                if isinstance(key, str):
                    lookup = f"{base}[{key!r}]"
                else:
                    lookup = f"{base}[{key}]"
                return smap.get(lookup)
    elif isinstance(expr_node, ast.Attribute):
        if isinstance(expr_node.value, ast.Name):
            lookup = f"{expr_node.value.id}.{expr_node.attr}"
            return smap.get(lookup)
    return None


def _is_access_alias(
    expr_node: ast.expr, inspection: FunctionInspection
) -> bool:
    """Return whether ``expr_node`` directly accesses a variable."""
    if isinstance(expr_node, ast.Subscript):
        if isinstance(expr_node.value, ast.Name):
            base = expr_node.value.id
            return (
                base == inspection.state_param
                or base in inspection.parameter_args
            )
    elif isinstance(expr_node, ast.Attribute):
        if isinstance(expr_node.value, ast.Name):
            base = expr_node.value.id
            return (
                base == inspection.state_param
                or base in inspection.parameter_args
            )
    return False


def _unpack_return(
    node: ast.expr,
    converter: AstToSympyConverter,
    assignments: Optional[Dict[str, ast.expr]] = None,
) -> List[sp.Expr]:
    """Unpack a return value into a list of SymPy expressions.

    Parameters
    ----------
    node
        The return value AST node.
    converter
        AST-to-SymPy converter with populated symbol map.
    assignments
        Local assignments from the function body. When a return element
        is a bare ``ast.Name`` in ``assignments``, cubie converts its
        assigned expression in place.

    Returns
    -------
    list
        One SymPy expression per state derivative.
    """
    if assignments is None:
        assignments = {}

    def _convert_element(elt: ast.expr) -> sp.Expr:
        # Inline local assignments so that ``dx = expr; return [dx]``
        # resolves to *expr*, not to the dxdt output symbol.
        if isinstance(elt, ast.Name) and elt.id in assignments:
            return converter.convert(assignments[elt.id])
        return converter.convert(elt)

    if isinstance(node, (ast.List, ast.Tuple)):
        return [_convert_element(elt) for elt in node.elts]
    elif isinstance(node, ast.Dict):
        return [_convert_element(v) for v in node.values]
    else:
        # Single expression — single-state system
        return [_convert_element(node)]
