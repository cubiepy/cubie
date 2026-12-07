"""Shared parse-layer primitives.

Leaf module below :mod:`normalise`, :mod:`assemble`, and
:mod:`function_parser`: the ``ParsedEquations`` container, the SymPy
parse constants, and the shared user-function helpers.
"""

import re
from typing import (
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import attrs
import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.parsing.sympy_parser import T

from cubie.odesystems.symbolic.engine import expr as ir_expr
from cubie._utils import is_devfunc
from cubie.odesystems.layout import SystemLayout
from cubie.odesystems.symbolic.engine.adapter import buffer_maps

__all__ = [
    "EquationWarning",
    "KNOWN_FUNCTIONS",
    "PARSE_TRANSFORMS",
    "ParsedEquations",
    "TIME_SYMBOL",
]

# Lambda notation, Auto-number, factorial notation, implicit multiplication
PARSE_TRANSFORMS = (T[0][0], T[3][0], T[4][0], T[8][0])

_INDEXED_NAME_PATTERN = re.compile(r"(?P<name>[A-Za-z_]\w*)\[(?P<index>\d+)\]")

TIME_SYMBOL = sp.Symbol("t", real=True)


KNOWN_FUNCTIONS = {
    # Basic mathematical functions
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "pow": sp.Pow,
    # Trigonometric functions
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "atan2": sp.atan2,
    # Hyperbolic functions
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "asinh": sp.asinh,
    "acosh": sp.acosh,
    "atanh": sp.atanh,
    # Special functions
    "erf": sp.erf,
    "erfc": sp.erfc,
    "gamma": sp.gamma,
    "lgamma": sp.loggamma,
    # Rounding and absolute
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "floor": sp.floor,
    "ceil": sp.ceiling,
    "ceiling": sp.ceiling,
    # Min/Max
    "Min": sp.Min,
    "Max": sp.Max,
    "min": sp.Min,
    "max": sp.Max,
    "Piecewise": sp.Piecewise,
    "sign": sp.sign,
}


@attrs.define(frozen=True)
class ParsedEquations:
    """Container separating state, observable, and auxiliary assignments.

    Parameters
    ----------
    ordered
        Equations in evaluation order exactly as supplied by the
        parser, as engine IR ``(lhs, rhs)`` pairs.
    state_derivatives
        Equations whose left-hand side corresponds to ``dx/dt`` outputs.
    observables
        Equations assigning user-requested observable symbols.
    auxiliaries
        Anonymous helper assignments required by either ``dx/dt`` or the
        observables.
    state_symbols
        Symbols that identify the derivative outputs.
    observable_symbols
        Symbols designating observables.
    auxiliary_symbols
        Symbols introduced for intermediate calculations.
    derivative_names
        Renamed user-function name to derivative-placeholder print
        name, for user functions with supplied derivative helpers.
    function_aliases
        Accepted IR call names and their generated-source names.
    nonfloat_functions
        IR call names printed without a precision cast.
    mass_matrix
        Solver mass matrix derived by structural simplification as
        nested row tuples; ``None`` for solved (identity) systems.
    driver_derivatives
        Mapping from each driver-derivative symbol used by the
        equations to ``(driver, order)``, ordered to match the
        driver-derivative slots placed after the drivers in the drivers
        buffer.
    """

    ordered: Tuple[Tuple[ir_expr.Expr, ir_expr.Expr], ...]
    state_derivatives: Tuple[Tuple[ir_expr.Expr, ir_expr.Expr], ...]
    observables: Tuple[Tuple[ir_expr.Expr, ir_expr.Expr], ...]
    auxiliaries: Tuple[Tuple[ir_expr.Expr, ir_expr.Expr], ...]
    _state_symbols: frozenset = attrs.field(repr=False)
    _observable_symbols: frozenset = attrs.field(repr=False)
    _auxiliary_symbols: frozenset = attrs.field(repr=False)
    derivative_names: Dict[str, str] = attrs.field(
        factory=dict, repr=False
    )
    function_aliases: Dict[str, str] = attrs.field(
        factory=dict, repr=False
    )
    nonfloat_functions: frozenset = attrs.field(
        factory=frozenset, repr=False
    )
    mass_matrix: Optional[Tuple[Tuple[float, ...], ...]] = attrs.field(
        default=None, repr=False
    )
    driver_derivatives: Dict[
        ir_expr.Sym, Tuple[ir_expr.Sym, int]
    ] = attrs.field(factory=dict, repr=False)

    def __iter__(self) -> Iterable[Tuple[ir_expr.Expr, ir_expr.Expr]]:
        """Iterate over all equations in the original evaluation order."""

        return iter(self.ordered)

    def __len__(self) -> int:
        """Return the number of stored equations."""

        return len(self.ordered)

    def __getitem__(
        self, index: int
    ) -> Tuple[ir_expr.Expr, ir_expr.Expr]:
        """Return the equation at ``index`` from the original ordering."""

        return self.ordered[index]

    def copy(self) -> Dict[ir_expr.Expr, ir_expr.Expr]:
        """Return a mapping copy compatible with ``topological_sort``."""

        return {lhs: rhs for lhs, rhs in self.ordered}

    def to_equation_list(
        self,
    ) -> list[Tuple[ir_expr.Expr, ir_expr.Expr]]:
        """Return the stored equations as a mutable list."""

        return list(self.ordered)

    @property
    def state_symbols(self) -> frozenset:
        """Return symbols representing derivative outputs."""

        return self._state_symbols

    @property
    def observable_symbols(self) -> frozenset:
        """Return symbols representing observable outputs."""

        return self._observable_symbols

    @property
    def auxiliary_symbols(self) -> frozenset:
        """Return symbols representing auxiliary assignments."""

        return self._auxiliary_symbols

    def non_observable_equations(
        self,
    ) -> list[Tuple[ir_expr.Expr, ir_expr.Expr]]:
        """Return equations whose outputs are not observables."""

        observable_syms = self.observable_symbols
        return [eq for eq in self.ordered if eq[0] not in observable_syms]

    @property
    def dxdt_equations(
        self,
    ) -> Tuple[Tuple[ir_expr.Expr, ir_expr.Expr], ...]:
        """Return equations required to evaluate ``dx/dt`` outputs."""

        return tuple(self.non_observable_equations())

    @property
    def observable_system(
        self,
    ) -> Tuple[Tuple[ir_expr.Expr, ir_expr.Expr], ...]:
        """Return equations contributing to observable evaluation."""

        return self.ordered

    @classmethod
    def from_equations(
        cls,
        equations: Iterable[Tuple[ir_expr.Expr, ir_expr.Expr]],
        layout: SystemLayout,
        derivative_names: Optional[Dict[str, str]] = None,
        function_aliases: Optional[Dict[str, str]] = None,
        nonfloat_functions: Optional[Iterable[str]] = None,
        mass_matrix: Optional[Tuple[Tuple[float, ...], ...]] = None,
        driver_derivatives: Optional[
            Dict[ir_expr.Sym, Tuple[ir_expr.Sym, int]]
        ] = None,
    ) -> "ParsedEquations":
        """Partition equations according to their assigned symbols."""

        if isinstance(equations, dict):
            items = list(equations.items())
        else:
            items = list(equations)
        ordered = tuple((lhs, rhs) for lhs, rhs in items)
        maps = buffer_maps(layout)
        state_symbols = frozenset(maps.dxdt_order)
        observable_symbols = frozenset(maps.observable_symbols)
        state_eqs = tuple(eq for eq in ordered if eq[0] in state_symbols)
        observable_eqs = tuple(
            eq for eq in ordered if eq[0] in observable_symbols
        )
        auxiliary_eqs = tuple(
            eq
            for eq in ordered
            if eq[0] not in state_symbols and eq[0] not in observable_symbols
        )
        auxiliary_symbols = frozenset(eq[0] for eq in auxiliary_eqs)
        return cls(
            ordered=ordered,
            state_derivatives=state_eqs,
            observables=observable_eqs,
            auxiliaries=auxiliary_eqs,
            state_symbols=state_symbols,
            observable_symbols=observable_symbols,
            auxiliary_symbols=auxiliary_symbols,
            derivative_names=dict(derivative_names or {}),
            function_aliases=dict(function_aliases or {}),
            nonfloat_functions=frozenset(nonfloat_functions or ()),
            mass_matrix=mass_matrix,
            driver_derivatives=dict(driver_derivatives or {}),
        )


class EquationWarning(Warning):
    """Warning raised for recoverable issues in equation definitions."""


_func_call_re = re.compile(r"\b([A-Za-z_]\w*)\s*\(")


# ---------------------------- Input cleaning ------------------------------- #
def _sanitise_input_math(expr_str: str) -> str:
    """Convert Python conditional syntax into SymPy-compatible constructs.

    Parameters
    ----------
    expr_str
        Expression string to sanitise before parsing.

    Returns
    -------
    str
        SymPy-compatible expression string.
    """
    expr_str = _replace_if(expr_str)
    return expr_str


def _replace_if(expr_str: str) -> str:
    """Recursively replace ternary conditionals with ``Piecewise`` blocks.

    Parameters
    ----------
    expr_str
        Expression string that may contain inline conditional expressions.

    Returns
    -------
    str
        Expression with ternary conditionals rewritten for SymPy parsing.
    """
    match = re.search(r"(.+?) if (.+?) else (.+)", expr_str)
    if match:
        true_str = _replace_if(match.group(1).strip())
        cond_str = _replace_if(match.group(2).strip())
        false_str = _replace_if(match.group(3).strip())
        return f"Piecewise(({true_str}, {cond_str}), ({false_str}, True))"
    return expr_str


def _normalise_indexed_tokens(lines: Iterable[str]) -> list[str]:
    """Collapse numeric index access into scalar-style symbol names.

    Parameters
    ----------
    lines
        Raw equation strings supplied by the user.

    Returns
    -------
    list[str]
        Lines with occurrences of ``name[index]`` rewritten as ``nameindex``
        whenever ``index`` is an integer literal.
    """

    def _replace(match: re.Match[str]) -> str:
        base = match.group("name")
        index = match.group("index")
        return f"{base}{index}"

    return [_INDEXED_NAME_PATTERN.sub(_replace, line) for line in lines]


# ---------------------------- Function handling --------------------------- #


def _rename_user_calls(
    lines: Iterable[str],
    user_functions: Optional[Dict[str, Callable]] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Rename user-defined callables to avoid collisions with SymPy names.

    Parameters
    ----------
    lines
        Raw equation strings to inspect for function calls.
    user_functions
        Mapping of user-defined names to callables referenced in the
        equations.

    Returns
    -------
    tuple
        Sanitised lines and a mapping from original names to suffixed names.
    """
    if not user_functions:
        return list(lines), {}
    rename = {name: f"{name}_" for name in user_functions.keys()}
    renamed_lines = []
    # Replace only function-call tokens: name( -> name_(
    for line in lines:
        new_line = line
        for name, underscored in rename.items():
            new_line = re.sub(rf"\b{name}\s*\(", f"{underscored}(", new_line)
        renamed_lines.append(new_line)
    return renamed_lines, rename


def ordered_derivatives(
    entry: Union[Callable, Sequence[Callable]],
) -> Tuple[Callable, ...]:
    """Return a user function's derivative helpers, lowest order first.

    Parameters
    ----------
    entry
        One callable, which evaluates the first derivative, or a list
        or tuple of callables evaluating the first, second, ...
        derivatives. The order-``n`` helper takes the function's
        arguments followed by ``n`` argument indices.

    Returns
    -------
    tuple of callable
        The helpers in increasing derivative order.

    Raises
    ------
    TypeError
        ``entry`` is neither a callable nor a non-empty list or tuple
        of callables.
    """

    if callable(entry):
        return (entry,)
    if (
        not isinstance(entry, (list, tuple))
        or not entry
        or not all(callable(fn) for fn in entry)
    ):
        raise TypeError(
            "A user_function_derivatives entry must be a callable or a "
            f"non-empty list of callables; got {entry!r}."
        )
    return tuple(entry)


def derivative_helpers(
    user_function_derivatives: Optional[
        Dict[str, Union[Callable, Sequence[Callable]]]
    ],
) -> List[Callable]:
    """Return every user function's derivative helpers.

    Parameters
    ----------
    user_function_derivatives
        User-function name to its helper or list of helpers.

    Returns
    -------
    list of callable
        Every helper, grouped by function and in increasing order.
    """

    return [
        fn
        for entry in (user_function_derivatives or {}).values()
        for fn in ordered_derivatives(entry)
    ]


def _derivative_names_by_function(
    function_aliases: Dict[str, str],
    derivative_names: Dict[str, str],
) -> Dict[str, List[str]]:
    """Return each user function's call name followed by its helpers.

    Parameters
    ----------
    function_aliases
        Maps the name each function is called by to the user's name
        for it.
    derivative_names
        Maps the name of each user function, and of each helper, to the
        name of the helper for its next derivative.

    Returns
    -------
    dict
        User function name to a list holding the name it is called by,
        then its helpers' names in increasing order.
    """

    helpers = set(derivative_names.values())
    by_function = {}
    for name, user_name in function_aliases.items():
        if name in helpers:
            continue
        names = [name]
        while names[-1] in derivative_names:
            names.append(derivative_names[names[-1]])
        # A renamed function also appears under its original name;
        # keep whichever spelling has the helpers attached.
        if len(names) > len(by_function.get(user_name, ())):
            by_function[user_name] = names
    return by_function


def _call_names(expressions: Iterable[ir_expr.Expr]) -> set:
    """Return the name of every function called in ``expressions``.

    Parameters
    ----------
    expressions
        IR expressions to walk.

    Returns
    -------
    set of str
        Names of the called functions.
    """

    names = set()
    seen = set()
    stack = list(expressions)
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if isinstance(node, ir_expr.Call):
            names.add(node.name)
        stack.extend(ir_expr._children(node))
    return names


def check_derivative_orders(
    expressions: Iterable[ir_expr.Expr],
    function_aliases: Dict[str, str],
    derivative_names: Dict[str, str],
    generating: str,
) -> None:
    """Raise when ``expressions`` need a derivative no helper supplies.

    When cubie differentiates a user function past its last supplied
    helper, it emits a ``d_<name>`` placeholder call that no generated
    module can evaluate. Count the ``d_`` prefixes on each unresolved
    call to determine the highest derivative order the user must supply.

    Parameters
    ----------
    expressions
        IR expressions to scan for unresolved ``d_<name>`` calls.
    function_aliases
        Mapping from each internal call name to the user's function
        name.
    derivative_names
        Mapping from each user function or helper name to the name of
        the helper for its next derivative.
    generating
        Label for the code being generated, included in the error
        message.

    Raises
    ------
    ValueError
        If any user function is differentiated past its last supplied
        derivative helper.
    """

    by_function = _derivative_names_by_function(
        function_aliases, derivative_names
    )
    orders = {}
    for user_name, names in by_function.items():
        for order, name in enumerate(names):
            orders.setdefault(name.rstrip("_"), (user_name, order))
    needed = {}
    for name in _call_names(expressions):
        base, extra_order = name, 0
        while base not in orders and base.startswith("d_"):
            base, extra_order = base[2:], extra_order + 1
        if extra_order and base in orders:
            user_name, order = orders[base]
            needed[user_name] = max(
                needed.get(user_name, 0), order + extra_order
            )
    if not needed:
        return
    user_name = min(needed)
    count = needed[user_name]
    given = by_function[user_name][1:]
    entries = given + [
        f"<order-{order} derivative>"
        for order in range(len(given) + 1, count + 1)
    ]
    times = "once" if count == 1 else f"{count} times"
    raise ValueError(
        f'The supplied function "{user_name}" gets differentiated '
        f"{times} when generating the {generating}; you will need "
        f"to provide derivative functions up to order {count} as a "
        f"list, like: user_function_derivatives="
        f'{{"{user_name}": [{", ".join(entries)}]}}'
    )


def _build_sympy_user_functions(
    user_functions: Optional[Dict[str, Callable]],
    rename: Dict[str, str],
    user_function_derivatives: Optional[
        Dict[str, Union[Callable, Sequence[Callable]]]
    ] = None,
) -> Tuple[Dict[str, object], Dict[str, str], Dict[str, bool]]:
    """Create SymPy ``Function`` placeholders for user-defined callables.

    Parameters
    ----------
    user_functions
        Mapping of user-provided callable names to their implementations.
    rename
        Mapping from original user function names to temporary suffixed names
        used during parsing.
    user_function_derivatives
        Mapping from user function names to callables that evaluate analytic
        derivatives. A value may be one callable, for the first
        derivative, or a list of callables for the first, second, ...
        derivatives (see :func:`ordered_derivatives`).

    Returns
    -------
    tuple
        Parsing locals, pretty-name aliases, and device-function flags.

    Notes
    -----
    For device functions or user functions with derivative helpers,
    cubie wraps each function in a dynamic ``Function`` subclass whose
    ``fdiff`` returns a symbolic derivative placeholder so downstream
    code generation can emit calls to the derivative helper.
    """
    parse_locals = {}
    alias_map = {}
    is_device_map = {}

    for orig_name, func in (user_functions or {}).items():
        sym_name = rename.get(orig_name, orig_name)
        alias_map[sym_name] = orig_name
        dev = is_devfunc(func)
        is_device_map[sym_name] = dev
        # Resolve derivative print name (if provided)
        deriv_callable = None
        if (
            user_function_derivatives
            and orig_name in user_function_derivatives
        ):
            deriv_callable = ordered_derivatives(
                user_function_derivatives[orig_name]
            )[0]
        deriv_print_name = None
        if deriv_callable is not None:
            try:
                deriv_print_name = deriv_callable.__name__
            except Exception:
                deriv_print_name = None
        should_wrap = dev or deriv_callable is not None
        if should_wrap:
            # Build a dynamic Function subclass with name sym_name and fdiff
            # that generates <deriv_print_name or d_orig>(args..., argindex-1)
            def _make_class(
                sym_name=sym_name,
                orig_name=orig_name,
                deriv_print_name=deriv_print_name,
            ):
                class _UserDevFunc(sp.Function):
                    nargs = None

                    @classmethod
                    def eval(cls, *args):
                        return None

                    def fdiff(self, argindex=1):
                        target_name = deriv_print_name or f"d_{orig_name}"
                        deriv_func = sp.Function(target_name)
                        return deriv_func(*self.args, sp.Integer(argindex - 1))

                _UserDevFunc.__name__ = sym_name
                return _UserDevFunc

            parse_locals[sym_name] = _make_class()
        else:
            parse_locals[sym_name] = sp.Function(sym_name)
    return parse_locals, alias_map, is_device_map


def _inline_nondevice_calls(
    expr: sp.Expr,
    user_functions: Dict[str, Callable],
    rename: Dict[str, str],
) -> sp.Expr:
    """Inline callable results for non-device user functions when possible.

    Parameters
    ----------
    expr
        Expression potentially containing calls to user-defined functions.
    user_functions
        Mapping from user-provided function names to their implementations.
    rename
        Mapping from original user function names to suffixed parser names.

    Returns
    -------
    sympy.Expr
        Expression with inlineable calls replaced by their evaluated result.
    """
    if not user_functions:
        return expr

    def _try_inline(applied):
        # applied is an AppliedUndef or similar; get its name
        name = applied.func.__name__
        # reverse-map if this is an underscored user function
        orig_name = None
        for k, v in rename.items():
            if v == name:
                orig_name = k
                break
        fn = user_functions.get(orig_name)
        if fn is None or is_devfunc(fn):
            return applied
        try:
            # Try evaluate on SymPy args
            val = fn(*applied.args)
            # Ensure it's a SymPy expression
            if isinstance(val, (sp.Expr, sp.Symbol)):
                return val
            # Fall back to keeping symbolic call
            return applied
        except Exception:
            return applied

    # Replace any AppliedUndef whose name matches an underscored function
    for _, sym_name in rename.items():
        f = sp.Function(sym_name)
        expr = expr.replace(
            lambda e: isinstance(e, AppliedUndef) and e.func == f, _try_inline
        )
    return expr
