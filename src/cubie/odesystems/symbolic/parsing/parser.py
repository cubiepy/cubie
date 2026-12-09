"""Parse ODE and DAE definitions into a :class:`ParsedSystem`.

Cubie accepts equation strings, SymPy equations, pre-converted engine
IR pairs and Python callables, normalises them into engine IR, and
returns a
:class:`~cubie.odesystems.symbolic.parsing.parsed_system.ParsedSystem`.
Call
:meth:`~cubie.odesystems.symbolic.parsing.parsed_system.ParsedSystem.assemble`
to run structural simplification and build
:class:`~cubie.odesystems.symbolic.parsing.parse_primitives.ParsedEquations`.
"""

from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Union,
)

import sympy as sp

from cubie.odesystems.symbolic.engine import expr as ir_expr
from cubie.odesystems.symbolic.engine.from_sympy import (
    convert_assignments,
    derivative_name_map,
)
from cubie.odesystems.symbolic.parsing.function_parser import (
    infer_function_states,
    parse_function_input,
)
from cubie.odesystems.symbolic.parsing.normalise import normalise_input
from cubie.odesystems.symbolic.parsing.parsed_system import ParsedSystem

def _detect_input_type(dxdt: Union[str, Iterable, Callable]) -> str:
    """Detect whether ``dxdt`` is strings, SymPy/IR or a callable.

    Cubie inspects ``dxdt`` and, for an iterable, its first element to
    classify the input as ``"string"``, ``"sympy"`` or ``"function"``.

    Parameters
    ----------
    dxdt
        System equations as a string, iterable or callable.

    Returns
    -------
    str
        ``"string"``, ``"sympy"`` or ``"function"``.

    Raises
    ------
    TypeError
        If the input type is invalid or cannot be classified.
    ValueError
        If ``dxdt`` is an empty iterable.
    """
    if dxdt is None:
        raise TypeError("dxdt cannot be None")

    if callable(dxdt) and not isinstance(dxdt, (str, list, tuple)):
        return "function"

    if isinstance(dxdt, str):
        return "string"

    if isinstance(dxdt, (sp.Equality, sp.Expr)):
        return "sympy"

    try:
        items = list(dxdt)
    except TypeError:
        raise TypeError(
            f"dxdt must be string or iterable, got {type(dxdt).__name__}"
        )

    if len(items) == 0:
        raise ValueError("dxdt iterable cannot be empty")

    first_elem = items[0]

    if isinstance(first_elem, str):
        return "string"
    elif isinstance(first_elem, (sp.Expr, sp.Equality)):
        return "sympy"
    elif isinstance(first_elem, tuple) and len(first_elem) == 2:
        # A (lhs, rhs) pair; both members must be engine IR nodes or
        # convertible to SymPy expressions, or the pair is rejected
        # here rather than failing deep inside the normaliser.
        for side, member in zip(("lhs", "rhs"), first_elem):
            if not isinstance(
                member,
                (ir_expr.Expr, sp.Basic, str, int, float, complex),
            ):
                raise TypeError(
                    f"dxdt element 0 is a (lhs, rhs) tuple whose "
                    f"{side} is {member!r} "
                    f"({type(member).__name__}); each member must "
                    f"be an IR or SymPy expression, string, or "
                    f"number."
                )
        return "sympy"

    raise TypeError(
        f"dxdt elements must be strings or symbolic expressions, "
        f"got {type(first_elem).__name__}. "
        f"Valid symbolic formats: sp.Equality or a (lhs, rhs) tuple."
    )


def _driver_names(drivers: Optional[Iterable[str]]) -> List[str]:
    """Return the driver names from a list or a dict of drivers."""
    if drivers is None:
        return []
    names = [str(name) for name in drivers]
    if isinstance(drivers, dict) and not names:
        raise ValueError(
            "Driver dictionary must include at least one driver symbol."
        )
    return names


def _defaults(
    values: Union[Dict[str, float], Iterable[str], None],
) -> Dict[str, float]:
    """Return names mapped to defaults, zero for bare names."""
    if values is None:
        return {}
    if isinstance(values, dict):
        return {str(name): float(value) for name, value in values.items()}
    return {str(name): 0.0 for name in values}


def _units_by_name(
    names: Optional[Iterable[Any]],
    units: Optional[Union[Dict[str, str], Iterable[str]]],
    label: str,
) -> Optional[Dict[str, str]]:
    """Return ``units`` keyed by name, zipping lists with ``names``."""
    if units is None:
        return None
    if isinstance(units, dict):
        return {str(name): unit for name, unit in units.items()}
    if names is None:
        raise ValueError(
            f"{label} units were given as a list but no {label} names "
            f"were declared. Give the units as a dict of name: unit."
        )
    names = [str(name) for name in names]
    units = list(units)
    if len(units) != len(names):
        raise ValueError(
            f"{len(units)} {label} units were given for {len(names)} "
            f"{label} names."
        )
    return dict(zip(names, units))


def parse_system(
    dxdt: Union[str, Iterable, Callable],
    states: Optional[Union[Dict[str, float], Iterable[str]]] = None,
    observables: Optional[Iterable[str]] = None,
    parameters: Optional[Union[Dict[str, float], Iterable[str]]] = None,
    drivers: Optional[Union[Iterable[str], Dict[str, Any]]] = None,
    user_functions: Optional[Dict[str, Callable]] = None,
    user_function_derivatives: Optional[
        Dict[str, Union[Callable, Sequence[Callable]]]
    ] = None,
    strict: bool = False,
    state_units: Optional[Union[Dict[str, str], Iterable[str]]] = None,
    parameter_units: Optional[Union[Dict[str, str], Iterable[str]]] = None,
    observable_units: Optional[Union[Dict[str, str], Iterable[str]]] = None,
    driver_units: Optional[Union[Dict[str, str], Iterable[str]]] = None,
    state_priority: Optional[Dict[str, float]] = None,
    irreducible: Optional[Iterable[str]] = None,
    simplify_options: Optional[Dict[str, Any]] = None,
):
    """Parse equations and variable metadata into a ``ParsedSystem``.

    Parameters
    ----------
    dxdt
        System equations as a newline-delimited string, an iterable of
        strings, SymPy equations, pre-converted engine IR pairs or a
        Python callable. For symbolic input, cubie also accepts
        implicit equations (``0 = g(...)``), higher-order or nested
        derivatives, derivative terms inside expressions and algebraic
        unknowns, and simplifies them structurally during assembly.
    states
        Unknowns of the system (differential or algebraic) as names or
        a mapping to initial values.
    observables
        Observable variable names whose trajectories you want to record.
    parameters
        Parameter names or a mapping to default values.
    drivers
        Driver names that you supply at solve time, as a list or a dict
        whose keys are the names (cubie ignores any dict values).
    user_functions
        Mapping of callable names used in equations to their
        implementations.
    user_function_derivatives
        Mapping of callable names to derivative helper functions. You
        can pass one callable for the first derivative, or a list of
        callables for the first, second, ... derivatives.
    strict
        When ``False`` (default), cubie infers undeclared
        right-hand-side symbols as parameters (with default ``0.0``).
        When ``True``, cubie requires every symbol to be declared.
    state_units
        Optional unit strings for states (defaults to
        ``"dimensionless"``).
    parameter_units
        Optional unit strings for parameters (defaults to
        ``"dimensionless"``).
    observable_units
        Optional unit strings for observables (defaults to
        ``"dimensionless"``).
    driver_units
        Optional unit strings for drivers (defaults to
        ``"dimensionless"``).
    state_priority
        Per-unknown state-selection priorities. Cubie prefers unknowns
        with higher priorities as solver states during DAE
        simplification.
    irreducible
        Unknowns that cubie must not eliminate during structural
        simplification.
    simplify_options
        Extra keyword arguments forwarded to
        :func:`~cubie.odesystems.symbolic.structural.simplify.structural_simplify`.

    Returns
    -------
    ParsedSystem
        Parsed system with every parameter left as a symbol. Call
        :meth:`ParsedSystem.specialise` or :meth:`ParsedSystem.assemble`
        to fold fixed parameters and build the specialised equations.
    """
    input_type = _detect_input_type(dxdt)
    state_units = _units_by_name(states, state_units, "state")
    parameter_units = _units_by_name(
        parameters, parameter_units, "parameter"
    )
    observable_units = _units_by_name(
        observables, observable_units, "observable"
    )
    driver_units = _units_by_name(drivers, driver_units, "driver")

    if input_type == "function":
        return _parse_function_path(
            dxdt,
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
        )

    if states is None and strict:
        raise ValueError(
            "No state symbols were provided - if you want to build a model "
            "from a set of equations alone, set strict=False"
        )

    states_dict = dict(states) if isinstance(states, dict) else {
        str(name): 0.0 for name in (states or [])
    }
    observables = list(observables or [])
    parameters = parameters if parameters is not None else {}

    driver_names = _driver_names(drivers)

    known_symbol_map = {}
    for name in list(parameters) + driver_names:
        known_symbol_map[str(name)] = sp.Symbol(str(name), real=True)

    unknown_names = {str(name) for name in states_dict}
    unknown_names |= {str(name) for name in observables}

    normalised = normalise_input(
        dxdt,
        unknown_names,
        known_symbol_map,
        user_functions,
        user_function_derivatives,
        strict,
        set(states_dict),
    )
    for name in normalised.inferred_states:
        states_dict[name] = 0.0

    if isinstance(parameters, dict):
        parameters_dict = {
            str(name): value for name, value in parameters.items()
        }
    else:
        parameters_dict = {str(name): 0.0 for name in parameters}
    for name in normalised.new_params:
        parameters_dict.setdefault(name, 0.0)
        known_symbol_map.setdefault(name, sp.Symbol(name, real=True))

    parsed_system = ParsedSystem(
        normalised=normalised,
        states=states_dict,
        observables=observables,
        parameters=parameters_dict,
        driver_names=driver_names,
        known_symbol_map=known_symbol_map,
        user_functions=user_functions,
        user_function_derivatives=user_function_derivatives,
        state_priority=state_priority,
        irreducible=irreducible,
        simplify_options=simplify_options,
        state_units=state_units,
        parameter_units=parameter_units,
        observable_units=observable_units,
        driver_units=driver_units,
    )
    return parsed_system


def _parse_function_path(
    dxdt: Callable,
    states,
    observables,
    parameters,
    drivers,
    user_functions,
    user_function_derivatives,
    strict,
    state_units,
    parameter_units,
    observable_units,
    driver_units,
):
    """Parse callable ``dxdt`` input into a parsed system."""

    if states is None:
        if strict:
            raise ValueError(
                "No state symbols were provided - if you want to build a "
                "model from a set of equations alone, set strict=False"
            )
        states = infer_function_states(dxdt)
    observables = list(observables or [])
    drivers = _driver_names(drivers)
    declared_states = [str(name) for name in states]
    states_dict = dict(sorted(_defaults(states).items()))
    declared_parameters = _defaults(parameters)
    parameters_dict = dict(sorted(declared_parameters.items()))

    equation_map, funcs, new_params = parse_function_input(
        func=dxdt,
        parameters=list(declared_parameters),
        drivers=drivers,
        observables=observables,
        user_functions=user_functions,
        user_function_derivatives=user_function_derivatives,
        strict=strict,
        declared_states=declared_states,
    )
    # Derivative placeholder names must be recovered from the SymPy
    # function objects before the equations convert to IR.
    function_derivative_names = derivative_name_map(equation_map)
    equation_map = convert_assignments(
        equation_map,
        allowed_functions=user_functions,
    )

    for param in new_params:
        parameters_dict.setdefault(str(param), 0.0)

    known_symbol_map = {}
    for name in list(parameters_dict) + list(drivers):
        known_symbol_map[str(name)] = sp.Symbol(str(name), real=True)

    unknown_names = set(states_dict) | set(observables)
    normalised = normalise_input(
        list(equation_map),
        unknown_names,
        known_symbol_map,
        funcs,
        user_function_derivatives,
        strict,
        set(states_dict),
    )
    normalised.derivative_names.update(function_derivative_names)
    for name in normalised.new_params:
        parameters_dict.setdefault(name, 0.0)
        known_symbol_map.setdefault(name, sp.Symbol(name, real=True))

    parsed_system = ParsedSystem(
        normalised=normalised,
        states=states_dict,
        observables=observables,
        parameters=parameters_dict,
        driver_names=drivers,
        known_symbol_map=known_symbol_map,
        user_functions=funcs,
        user_function_derivatives=user_function_derivatives,
        state_units=state_units,
        parameter_units=parameter_units,
        observable_units=observable_units,
        driver_units=driver_units,
    )
    return parsed_system
