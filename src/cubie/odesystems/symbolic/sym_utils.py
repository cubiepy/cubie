"""Utility helpers for symbolic ODE construction and hashing.

Published Constants
-------------------
:data:`RESERVED_CODEGEN_PREFIX`
    Prefix reserved for generated codegen identifiers.

Published Functions
-------------------
:func:`hash_system_definition`
    Return a deterministic SHA-256 hash for a symbolic system.

    >>> import sympy as sp
    >>> x = sp.Symbol("x")
    >>> h = hash_system_definition([(x, -x)])
    >>> len(h)
    64

:func:`topological_sort`
    Return SymPy assignments ordered by dependency using Kahn's
    algorithm.

    >>> import sympy as sp
    >>> x, y = sp.symbols("x y")
    >>> topological_sort([(y, x + 1), (x, sp.Integer(2))])
    [(x, 2), (y, x + 1)]

:func:`cse_and_stack`
    Eliminate common subexpressions in SymPy assignments and sort the
    result topologically.

    >>> import sympy as sp
    >>> a, b = sp.symbols("a b")
    >>> result = cse_and_stack([(a, sp.sin(b)), (b, sp.Integer(1))])

:func:`prune_unused_assignments`
    Remove SymPy assignments cubie does not need to compute the output
    symbols.

    >>> import sympy as sp
    >>> a, b, c = sp.symbols("a b c")
    >>> out = sp.Symbol("out[0]")
    >>> pruned = prune_unused_assignments(
    ...     [(a, sp.Integer(1)), (b, a), (out, b), (c, sp.Integer(9))],
    ...     output_symbols=[out],
    ... )
    >>> [str(lhs) for lhs, _ in pruned]
    ['a', 'b', 'out[0]']

See Also
--------
:mod:`cubie.odesystems.symbolic.codegen`
    CUDA code generation subpackage.
:class:`~cubie.odesystems.layout.SystemLayout`
    Buffer layout hashed alongside symbolic equations.
"""

from hashlib import sha256

from typing import TYPE_CHECKING
from collections import defaultdict, deque
from typing import Dict, Iterable, List, Optional, Tuple, Union

import sympy as sp

if TYPE_CHECKING:
    from cubie.odesystems.symbolic.parsing import ParsedEquations

# Reject user names starting with this reserved codegen prefix.
RESERVED_CODEGEN_PREFIX = "_cubie_codegen_"


def topological_sort(
    assignments: Union[
        List[Tuple[sp.Symbol, sp.Expr]],
        Dict[sp.Symbol, sp.Expr],
    ],
) -> List[Tuple[sp.Symbol, sp.Expr]]:
    """Return SymPy assignments ordered so dependencies come first.

    Parameters
    ----------
    assignments
        Iterable of ``(symbol, expression)`` pairs, or a dict mapping
        each symbol to its defining expression.

    Returns
    -------
    list[tuple[sympy.Symbol, sympy.Expr]]
        Assignments ordered with every dependency defined before use.

    Raises
    ------
    ValueError
        If cubie detects a circular dependency in ``assignments``.

    Notes
    -----
    Cubie uses Kahn's algorithm and breaks ties by sorting dependent
    symbol names alphabetically so output order is reproducible across
    processes.
    """
    # Build symbol-to-expression lookup.
    if isinstance(assignments, list):
        sym_map = {sym: expr for sym, expr in assignments}
    else:
        sym_map = assignments.copy()

    deps = {}
    all_assignees = set(sym_map.keys())
    for sym, expr in sym_map.items():
        expr_deps = expr.free_symbols & all_assignees
        deps[sym] = expr_deps

    # Kahn's algorithm.
    incoming_edges = {sym: len(dep_syms) for sym, dep_syms in deps.items()}

    graph = defaultdict(set)
    for sym, dep_syms in deps.items():
        for dep_sym in dep_syms:
            graph[dep_sym].add(sym)

    # Start with symbols that have no dependencies.
    queue = deque(
        [sym for sym, degree in incoming_edges.items() if degree == 0]
    )
    result = []

    # Pop ready symbols and decrement in-degrees of their dependents.
    while queue:
        defined_symbol = queue.popleft()
        # Look up the assignment for this symbol.
        assignment = sym_map[defined_symbol]
        result.append((defined_symbol, assignment))

        # Sort dependents by name so the output order does not depend
        # on PYTHONHASHSEED across processes.
        for dependent in sorted(graph[defined_symbol], key=str):
            incoming_edges[dependent] -= 1
            if incoming_edges[dependent] == 0:
                queue.append(dependent)

    if len(result) != len(sym_map):
        remaining = all_assignees - {sym for sym, _ in result}
        raise ValueError(
            f"Circular dependency detected. Remaining symbols: {remaining}"
        )

    return result


def cse_and_stack(
    equations: Iterable[Tuple[sp.Symbol, sp.Expr]],
    symbol: Optional[str] = None,
) -> List[Tuple[sp.Symbol, sp.Expr]]:
    """Eliminate common subexpressions and sort assignments in order.

    Parameters
    ----------
    equations
        Iterable of ``(symbol, expression)`` pairs defining the system.
    symbol
        Prefix for generated temporary symbols. Defaults to ``"_cse"``.

    Returns
    -------
    list[tuple[sympy.Symbol, sympy.Expr]]
        Topologically sorted assignments combining the generated
        common subexpressions and the rewritten equations.
    """
    if symbol is None:
        symbol = "_cse"
    expr_labels = [lhs for lhs, _ in equations]
    all_rhs = (rhs for _, rhs in equations)

    # Continue numbering past the highest existing suffix with this
    # prefix, or start at 1 when the bare prefix is already present.
    start_index = 0
    max_index = -1
    prefix_found = False
    for label in expr_labels:
        label_str = str(label)
        if label_str.startswith(symbol):
            prefix_found = True
            suffix = label_str[len(symbol) :]
            if suffix.isdigit():
                idx = int(suffix)
                if idx > max_index:
                    max_index = idx

    if prefix_found:
        start_index = max_index + 1

    cse_exprs, reduced_exprs = sp.cse(
        all_rhs,
        symbols=sp.numbered_symbols(symbol, start=start_index),
        order="none",
    )
    expressions = list(zip(expr_labels, reduced_exprs)) + list(cse_exprs)
    sorted_expressions = topological_sort(expressions)
    return sorted_expressions


def hash_system_definition(
    equations: Union[
        "ParsedEquations",
        Iterable[Tuple[sp.Symbol, sp.Expr]],
    ],
    observable_labels: Optional[Iterable[str]] = None,
    state_labels: Optional[Iterable[str]] = None,
    dxdt_labels: Optional[Iterable[str]] = None,
    parameter_labels: Optional[Iterable[str]] = None,
    driver_labels: Optional[Iterable[str]] = None,
    derivative_names: Optional[Dict[str, str]] = None,
    function_aliases: Optional[Dict[str, str]] = None,
    nonfloat_functions: Optional[Iterable[str]] = None,
) -> str:
    """Return a deterministic SHA-256 hash for a symbolic system.

    Cubie sorts equations by left-hand-side name before hashing so
    cubie produces the same digest whether you define an equivalent
    system from strings or SymPy expressions.

    Parameters
    ----------
    equations
        Parsed equations object or iterable of ``(symbol, expression)``
        pairs defining the system.
    observable_labels
        Observable names in output-array order.
    state_labels
        State names in input-array order.
    dxdt_labels
        Derivative names in output-array order.
    parameter_labels
        Swept parameter names in input-array order.
    driver_labels
        Driver names in input-array order.
    derivative_names
        Generated derivative helper names keyed by user-function name.
    function_aliases
        Dict of internal IR call names to generated-source names.
    nonfloat_functions
        IR call names cubie prints without wrapping in a precision
        cast.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest of the equations, buffer layouts
        and function bindings.
    """
    # Extract ordered pairs from ParsedEquations or the raw iterable.
    if hasattr(equations, "ordered"):
        eq_list = list(equations.ordered)
    else:
        eq_list = list(equations)

    # Sort equations alphabetically by LHS symbol name.
    sorted_eqs = sorted(eq_list, key=lambda eq: str(eq[0]))

    # Join all equations into a single string and strip whitespace.
    eq_strings = [f"{str(lhs)}={str(rhs)}" for lhs, rhs in sorted_eqs]
    dxdt_str = "|".join(eq_strings)
    normalized_dxdt = "".join(dxdt_str.split())

    def ordered_labels(labels):
        """Join an iterable of variable labels with pipe separators.

        Parameters
        ----------
        labels
            Variable labels in buffer order, or ``None``.

        Returns
        -------
        str
            Pipe-separated label string, or ``""`` when ``labels`` is
            ``None``.
        """
        if labels is None:
            return ""
        return "|".join(str(label) for label in labels)

    if derivative_names is None:
        derivative_names = getattr(equations, "derivative_names", None)
    derivatives_str = ""
    if derivative_names:
        derivatives_str = "|".join(
            f"{name}={derivative_names[name]}"
            for name in sorted(derivative_names)
        )
    if function_aliases is None:
        function_aliases = getattr(equations, "function_aliases", None)
    aliases_str = ""
    if function_aliases:
        aliases_str = "|".join(
            f"{name}={function_aliases[name]}"
            for name in sorted(function_aliases)
        )
    if nonfloat_functions is None:
        nonfloat_functions = getattr(
            equations, "nonfloat_functions", None
        )
    nonfloat_str = ""
    if nonfloat_functions:
        nonfloat_str = "|".join(sorted(nonfloat_functions))

    # Combine all components and hash.
    combined = (
        f"dxdt:{normalized_dxdt}"
        f"|states:{ordered_labels(state_labels)}"
        f"|dxdt_layout:{ordered_labels(dxdt_labels)}"
        f"|parameters:{ordered_labels(parameter_labels)}"
        f"|drivers:{ordered_labels(driver_labels)}"
        f"|observables:{ordered_labels(observable_labels)}"
        f"|derivatives:{derivatives_str}"
        f"|function_aliases:{aliases_str}"
        f"|nonfloat_functions:{nonfloat_str}"
    )
    return sha256(combined.encode("utf-8")).hexdigest()


def prune_unused_assignments(
    expressions: Iterable[Tuple[sp.Symbol, sp.Expr]],
    outputsym_str: str = "jvp",
    output_symbols: Optional[Iterable[sp.Symbol]] = None,
) -> List[Tuple[sp.Symbol, sp.Expr]]:
    """Remove assignments cubie does not need for the output symbols.

    Parameters
    ----------
    expressions
        Topologically sorted ``(lhs, rhs)`` assignments.
    outputsym_str
        Prefix cubie matches as ``f"{outputsym_str}["`` to locate
        output symbols when ``output_symbols`` is omitted. Defaults to
        ``"jvp"``.
    output_symbols
        Explicit collection of output symbols to keep. When you pass
        this, cubie ignores ``outputsym_str``.

    Returns
    -------
    list[tuple[sympy.Symbol, sympy.Expr]]
        Pruned assignments required to compute the output symbols, in
        their original relative order.

    Notes
    -----
    When you call ``prune_unused_assignments``, pass ``expressions`` in
    topological order. If cubie finds no matching output symbols, cubie
    returns ``expressions`` unchanged.
    """
    exprs = list(expressions)
    if not exprs:
        return exprs

    lhs_symbols = [lhs for lhs, _ in exprs]
    all_lhs = set(lhs_symbols)

    # Identify output symbols explicitly or by prefix convention.
    if output_symbols is not None:
        output_syms = set(output_symbols) & all_lhs
    else:
        output_syms = {
            lhs
            for lhs in lhs_symbols
            if str(lhs).startswith(f"{outputsym_str}[")
        }

    # Return unchanged when no output symbols match.
    if not output_syms:
        return exprs

    used: set[sp.Symbol] = set(output_syms)
    kept: list[Tuple[sp.Symbol, sp.Expr]] = []

    for lhs, rhs in reversed(exprs):
        if lhs in used:
            kept.append((lhs, rhs))
            # Follow only dependencies that are assigned in this list.
            deps = rhs.free_symbols & all_lhs
            deps_syms = {s for s in deps if isinstance(s, sp.Symbol)}
            used.update(deps_syms)
    kept.reverse()
    return kept
