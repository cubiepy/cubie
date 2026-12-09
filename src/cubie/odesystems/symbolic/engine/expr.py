"""Define the interned expression tree used by code generation."""

import math
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Tuple, Union
from weakref import WeakValueDictionary

__all__ = [
    "Expr",
    "Num",
    "Sym",
    "Local",
    "Arr",
    "Add",
    "Mul",
    "Pow",
    "Call",
    "Piecewise",
    "Rel",
    "BoolOp",
    "BoolConst",
    "num",
    "sym",
    "local",
    "arr",
    "add",
    "mul",
    "sub",
    "div",
    "neg",
    "pow_",
    "call",
    "piecewise",
    "rel",
    "bool_op",
    "TRUE",
    "FALSE",
    "ZERO",
    "ONE",
    "NEG_ONE",
    "xreplace",
    "expand",
    "rationalize",
    "diff",
    "free_atoms",
    "count_ops",
    "DifferentiationError",
]

NumberLike = Union[int, float, Fraction]

_INTERN = WeakValueDictionary()


def _intern(key: tuple, factory: Callable[[], "Expr"]) -> "Expr":
    """Return the interned node for ``key``, creating it when absent."""
    node = _INTERN.get(key)
    if node is None:
        node = factory()
        _INTERN[key] = node
    return node


class Expr:
    """Abstract immutable expression node.

    Attributes
    ----------
    sort_key
        Structural total-order key that cubie uses to order commutative
        arguments deterministically across processes.
    """

    __slots__ = ("sort_key", "_free", "__weakref__")

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other

    # Convenience operators used by generator code -----------------
    def __add__(self, other: "ExprLike") -> "Expr":
        return add(self, other)

    def __radd__(self, other: "ExprLike") -> "Expr":
        return add(other, self)

    def __sub__(self, other: "ExprLike") -> "Expr":
        return sub(self, other)

    def __rsub__(self, other: "ExprLike") -> "Expr":
        return sub(other, self)

    def __mul__(self, other: "ExprLike") -> "Expr":
        return mul(self, other)

    def __rmul__(self, other: "ExprLike") -> "Expr":
        return mul(other, self)

    def __truediv__(self, other: "ExprLike") -> "Expr":
        return div(self, other)

    def __rtruediv__(self, other: "ExprLike") -> "Expr":
        return div(other, self)

    def __pow__(self, other: "ExprLike") -> "Expr":
        return pow_(self, other)

    def __neg__(self) -> "Expr":
        return neg(self)


ExprLike = Union[Expr, int, float, Fraction]


class Num(Expr):
    """Interned numeric literal node.

    Attributes
    ----------
    value
        Normalised numeric payload (``int``, ``float`` or
        ``fractions.Fraction``).
    """

    __slots__ = ("value",)

    def __init__(self, value: NumberLike) -> None:
        self.value = value
        self.sort_key = (
            0,
            _num_sort_value(value),
            _num_type_rank(value),
            str(value),
        )

    def __repr__(self) -> str:
        return f"Num({self.value!r})"

    def __reduce__(self):
        return (num, (self.value,))


class Sym(Expr):
    """Named scalar symbol node.

    Attributes
    ----------
    name
        Scalar symbol name.
    """

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name
        self.sort_key = (1, name)

    def __repr__(self) -> str:
        return f"Sym({self.name})"

    def __reduce__(self):
        return (sym, (self.name,))


class Local(Expr):
    """Generated scalar temporary node.

    Attributes
    ----------
    name
        Generated local variable name.
    """

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name
        self.sort_key = (2, name)

    def __repr__(self) -> str:
        return f"Local({self.name})"

    def __reduce__(self):
        return (local, (self.name,))


class Arr(Expr):
    """Array element reference ``name[index]`` with a fixed index.

    Attributes
    ----------
    name
        Buffer array name.
    index
        Non-negative integer element index.
    """

    __slots__ = ("name", "index")

    def __init__(self, name: str, index: int) -> None:
        self.name = name
        self.index = index
        self.sort_key = (2, name, index)

    def __repr__(self) -> str:
        return f"Arr({self.name}[{self.index}])"

    def __reduce__(self):
        return (arr, (self.name, self.index))


class Add(Expr):
    """N-ary sum node.

    Attributes
    ----------
    args
        Summands stored in structural sort-key order, with any folded
        numeric constant term placed last.
    """

    __slots__ = ("args",)

    def __init__(self, args: Tuple[Expr, ...]) -> None:
        self.args = args
        self.sort_key = (5, tuple(a.sort_key for a in args))

    def __repr__(self) -> str:
        return f"Add({', '.join(map(repr, self.args))})"

    def __reduce__(self):
        return (add, tuple(self.args))


class Mul(Expr):
    """N-ary product node.

    Attributes
    ----------
    args
        Factors stored in structural sort-key order.
    """

    __slots__ = ("args",)

    def __init__(self, args: Tuple[Expr, ...]) -> None:
        self.args = args
        self.sort_key = (6, tuple(a.sort_key for a in args))

    def __repr__(self) -> str:
        return f"Mul({', '.join(map(repr, self.args))})"

    def __reduce__(self):
        return (mul, tuple(self.args))


class Pow(Expr):
    """Power node representing ``base ** exp``.

    Attributes
    ----------
    base
        Base expression.
    exp
        Exponent expression.
    """

    __slots__ = ("base", "exp")

    def __init__(self, base: Expr, exp: Expr) -> None:
        self.base = base
        self.exp = exp
        self.sort_key = (7, base.sort_key, exp.sort_key)

    def __repr__(self) -> str:
        return f"Pow({self.base!r}, {self.exp!r})"

    def __reduce__(self):
        return (pow_, (self.base, self.exp))


class Call(Expr):
    """Applied function node representing ``name(args...)``.

    Attributes
    ----------
    name
        Printed lookup key: a known math function name (such as
        ``"exp"`` or ``"sin"``), a renamed user function (``"foo_"``)
        or a derivative placeholder (``"d_foo"``).
    args
        Positional argument expressions.
    """

    __slots__ = ("name", "args")

    def __init__(self, name: str, args: Tuple[Expr, ...]) -> None:
        self.name = name
        self.args = args
        self.sort_key = (8, name, tuple(a.sort_key for a in args))

    def __repr__(self) -> str:
        return f"Call({self.name}, {', '.join(map(repr, self.args))})"

    def __reduce__(self):
        return (call, (self.name,) + tuple(self.args))


class Piecewise(Expr):
    """Ordered ``(value, condition)`` selection node.

    Attributes
    ----------
    pairs
        Tuple of ``(value, condition)`` pairs whose final condition is
        :data:`~cubie.odesystems.symbolic.engine.TRUE`.
    """

    __slots__ = ("pairs",)

    def __init__(self, pairs: Tuple[Tuple[Expr, Expr], ...]) -> None:
        self.pairs = pairs
        self.sort_key = (
            9,
            tuple((v.sort_key, c.sort_key) for v, c in pairs),
        )

    def __repr__(self) -> str:
        return f"Piecewise({self.pairs!r})"

    def __reduce__(self):
        return (piecewise, tuple(self.pairs))


class Rel(Expr):
    """Binary comparison node representing ``lhs <op> rhs``.

    Attributes
    ----------
    op
        Comparison operator (``"<"``, ``"<="``, ``">"``, ``">="``,
        ``"=="`` or ``"!="``).
    lhs
        Left-hand operand expression.
    rhs
        Right-hand operand expression.
    """

    __slots__ = ("op", "lhs", "rhs")

    def __init__(self, op: str, lhs: Expr, rhs: Expr) -> None:
        self.op = op
        self.lhs = lhs
        self.rhs = rhs
        self.sort_key = (10, op, lhs.sort_key, rhs.sort_key)

    def __repr__(self) -> str:
        return f"Rel({self.lhs!r} {self.op} {self.rhs!r})"

    def __reduce__(self):
        return (rel, (self.op, self.lhs, self.rhs))


class BoolOp(Expr):
    """Boolean combination node.

    Attributes
    ----------
    kind
        Operator kind (``"and"``, ``"or"`` or ``"not"``).
    args
        Operand expressions.
    """

    __slots__ = ("kind", "args")

    def __init__(self, kind: str, args: Tuple[Expr, ...]) -> None:
        self.kind = kind
        self.args = args
        self.sort_key = (11, kind, tuple(a.sort_key for a in args))

    def __repr__(self) -> str:
        return f"BoolOp({self.kind}, {self.args!r})"

    def __reduce__(self):
        return (bool_op, (self.kind,) + tuple(self.args))


class BoolConst(Expr):
    """Boolean literal node.

    Cubie interns the two singletons as
    :data:`~cubie.odesystems.symbolic.engine.TRUE` and
    :data:`~cubie.odesystems.symbolic.engine.FALSE`.

    Attributes
    ----------
    value
        Boolean truth value.
    """

    __slots__ = ("value",)

    def __init__(self, value: bool) -> None:
        self.value = value
        self.sort_key = (12, value)

    def __repr__(self) -> str:
        return f"BoolConst({self.value})"

    def __reduce__(self):
        return (_bool_const, (self.value,))


def _num_sort_value(value: NumberLike) -> float:
    """Return ``float(value)`` for ordering, saturating on overflow.

    Cubie appends ``str(value)`` to the sort key so the order stays
    total when two distinct payloads saturate to the same float.
    """
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _num_type_rank(value: NumberLike) -> int:
    """Rank numeric payload types to keep equal values distinct."""
    if isinstance(value, bool):
        raise TypeError("bool is not a numeric literal")
    if isinstance(value, int):
        return 0
    if isinstance(value, Fraction):
        return 1
    return 2


def _norm_number(value: NumberLike) -> NumberLike:
    """Normalise a numeric payload to a builtin numeric type.

    Cubie coerces numeric subclasses (such as ``numpy.float64``) to
    builtin ``int``, ``Fraction`` or ``float`` so cubie emits plain
    literals from ``repr`` in the printer.
    """
    if isinstance(value, bool):
        raise TypeError("bool is not a numeric literal")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return int(value)
        return value
    if isinstance(value, float):
        return float(value)
    item = getattr(value, "item", None)
    if item is not None:
        # NumPy scalar outside the float/int subclass hierarchy
        # (e.g. float32); .item() yields the closest builtin.
        return _norm_number(item())
    raise TypeError(f"unsupported numeric type: {type(value)!r}")


def num(value: NumberLike) -> Num:
    """Return the interned numeric literal for ``value``."""
    value = _norm_number(value)
    key = ("num", type(value).__name__, value)
    return _intern(key, lambda: Num(value))


ZERO = num(0)
ONE = num(1)
NEG_ONE = num(-1)


def sym(name: str) -> Sym:
    """Return the interned scalar symbol named ``name``."""
    key = ("sym", name)
    return _intern(key, lambda: Sym(name))


def local(name: str) -> Local:
    """Return the generated local named ``name``."""
    key = ("local", name)
    return _intern(key, lambda: Local(name))


def arr(name: str, index: int) -> Arr:
    """Return the interned array reference ``name[index]``."""
    if not isinstance(index, int) or isinstance(index, bool):
        raise TypeError(
            f"array index must be a plain int, got {index!r}"
        )
    key = ("arr", name, index)
    return _intern(key, lambda: Arr(name, index))


TRUE = _intern(("bool", True), lambda: BoolConst(True))
FALSE = _intern(("bool", False), lambda: BoolConst(False))


def _bool_const(value: bool) -> "BoolConst":
    """Return the interned boolean literal (pickle restore hook)."""
    return TRUE if value else FALSE


def _as_expr(value: ExprLike) -> Expr:
    """Coerce a Python number to an interned numeric literal node."""
    if isinstance(value, Expr):
        return value
    return num(value)


def is_zero(node: Expr) -> bool:
    """Return whether ``node`` is a numeric zero of any payload type."""
    return isinstance(node, Num) and node.value == 0


def is_one(node: Expr) -> bool:
    """Return whether ``node`` is a numeric one of any payload type."""
    return isinstance(node, Num) and node.value == 1


def int_value(node: Expr) -> Optional[int]:
    """Return the integer value of a numeric literal, or ``None``."""
    if not isinstance(node, Num):
        return None
    value = node.value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, int):
        return value
    return None


def _num_add(a: NumberLike, b: NumberLike) -> NumberLike:
    if isinstance(a, float) or isinstance(b, float):
        return float(a) + float(b)
    return _norm_number(Fraction(a) + Fraction(b))


def _num_mul(a: NumberLike, b: NumberLike) -> NumberLike:
    if isinstance(a, float) or isinstance(b, float):
        return float(a) * float(b)
    return _norm_number(Fraction(a) * Fraction(b))


def add(*terms: ExprLike) -> Expr:
    """Return the folded, interned sum of ``terms``.

    Cubie flattens nested sums, folds numeric terms, drops zeros and
    collects like terms by their non-numeric factor.
    """
    const: NumberLike = 0
    # coeff accumulation keyed by the non-numeric part of each term
    coeffs: Dict[Expr, NumberLike] = {}
    order: List[Expr] = []

    def absorb(node: Expr) -> None:
        nonlocal const
        if isinstance(node, Num):
            const = _num_add(const, node.value)
            return
        if isinstance(node, Add):
            for sub_arg in node.args:
                absorb(sub_arg)
            return
        coeff: NumberLike = 1
        rest = node
        if isinstance(node, Mul) and isinstance(node.args[0], Num):
            coeff = node.args[0].value
            remaining = node.args[1:]
            if len(remaining) == 1:
                rest = remaining[0]
            else:
                rest = _raw_mul(remaining)
        if rest in coeffs:
            coeffs[rest] = _num_add(coeffs[rest], coeff)
        else:
            coeffs[rest] = coeff
            order.append(rest)

    for term in terms:
        absorb(_as_expr(term))

    args: List[Expr] = []
    for rest in order:
        coeff = coeffs[rest]
        if coeff == 0:
            continue
        if coeff == 1:
            args.append(rest)
        else:
            args.append(_raw_mul_with_coeff(coeff, rest))
    args.sort(key=lambda node: node.sort_key)
    if const != 0:
        # Numeric term goes last so sums print naturally
        # (``x + precision(5)``); the position is canonical because
        # folding leaves at most one numeric term.
        args.append(num(const))
    if not args:
        return ZERO
    if len(args) == 1:
        return args[0]
    key = ("add", tuple(id(a) for a in args))
    args_tuple = tuple(args)
    return _intern(key, lambda: Add(args_tuple))


def _raw_mul(factors: Tuple[Expr, ...]) -> Expr:
    """Build an interned Mul from pre-folded factors (len >= 2)."""
    ordered = sorted(factors, key=lambda node: node.sort_key)
    key = ("mul", tuple(id(a) for a in ordered))
    ordered_tuple = tuple(ordered)
    return _intern(key, lambda: Mul(ordered_tuple))


def _raw_mul_with_coeff(coeff: NumberLike, rest: Expr) -> Expr:
    """Build ``coeff * rest`` without re-running full mul folding."""
    if isinstance(rest, Mul):
        return _raw_mul((num(coeff),) + rest.args)
    return _raw_mul((num(coeff), rest))


def mul(*factors: ExprLike) -> Expr:
    """Return the folded, interned product of ``factors``.

    Cubie flattens nested products, folds numeric factors,
    short-circuits on zero, drops ones and combines powers of identical
    bases.
    """
    const: NumberLike = 1
    exps: Dict[Expr, List[Expr]] = {}
    order: List[Expr] = []

    def absorb(node: Expr) -> None:
        nonlocal const
        if isinstance(node, Num):
            const = _num_mul(const, node.value)
            return
        if isinstance(node, Mul):
            for sub_arg in node.args:
                absorb(sub_arg)
            return
        base = node
        exponent: Expr = ONE
        if isinstance(node, Pow):
            base = node.base
            exponent = node.exp
        if base in exps:
            exps[base].append(exponent)
        else:
            exps[base] = [exponent]
            order.append(base)

    for factor in factors:
        absorb(_as_expr(factor))

    if const == 0:
        return ZERO

    args: List[Expr] = []
    for base in order:
        exponent = add(*exps[base]) if len(exps[base]) > 1 else exps[base][0]
        factor = pow_(base, exponent)
        if factor is ONE:
            continue
        if isinstance(factor, Num):
            const = _num_mul(const, factor.value)
            continue
        args.append(factor)

    if const == 0:
        # Power combination can fold a factor to a numeric zero
        # (e.g. ``0**x * 0**(2 - x)``), so re-check after folding.
        return ZERO
    const_is_one = const == 1
    if not args:
        return num(const)
    if not const_is_one:
        args.append(num(const))
    if len(args) == 1:
        return args[0]
    args.sort(key=lambda node: node.sort_key)
    key = ("mul", tuple(id(a) for a in args))
    args_tuple = tuple(args)
    return _intern(key, lambda: Mul(args_tuple))


def neg(value: ExprLike) -> Expr:
    """Return ``-value``."""
    return mul(NEG_ONE, value)


def sub(a: ExprLike, b: ExprLike) -> Expr:
    """Return ``a - b``."""
    return add(a, mul(NEG_ONE, b))


def div(a: ExprLike, b: ExprLike) -> Expr:
    """Return ``a / b`` as ``a * b**-1``."""
    return mul(a, pow_(b, NEG_ONE))


def pow_(base: ExprLike, exp: ExprLike) -> Expr:
    """Return the folded, interned power ``base ** exp``.

    Cubie folds zero and unit exponents, folds representable numeric
    powers and combines integer powers of powers.
    """
    base = _as_expr(base)
    exp = _as_expr(exp)

    if isinstance(exp, Num):
        if exp.value == 0:
            return ONE
        if exp.value == 1:
            return base
        if isinstance(base, Num):
            folded = _fold_numeric_pow(base.value, exp.value)
            if folded is not None:
                return num(folded)
        if isinstance(base, Pow) and isinstance(exp.value, int):
            # (b**e1)**n -> b**(e1*n) is exact for integer n
            return pow_(base.base, mul(base.exp, exp))
    if isinstance(base, Num) and base.value == 1:
        return ONE
    key = ("pow", id(base), id(exp))
    return _intern(key, lambda: Pow(base, exp))


def _fold_numeric_pow(
    base: NumberLike, exp: NumberLike
) -> Optional[NumberLike]:
    """Fold a numeric power when the result is exactly representable."""
    if isinstance(exp, int):
        if isinstance(base, int):
            if exp >= 0:
                return base**exp
            if base != 0:
                return _norm_number(Fraction(base) ** exp)
            return None
        if isinstance(base, Fraction):
            if base != 0 or exp >= 0:
                return _norm_number(base**exp)
            return None
        # 0.0**-n stays a Pow node; IEEE inf at runtime.
        try:
            return float(base) ** exp
        except (OverflowError, ZeroDivisionError):
            return None
    if isinstance(base, float) or isinstance(exp, float):
        try:
            result = float(base) ** float(exp)
        except (OverflowError, ValueError, ZeroDivisionError):
            return None
        if isinstance(result, complex):
            return None
        return result
    return None


def _sign_value(value: NumberLike) -> NumberLike:
    """Evaluate ``sign`` by the same rules as the printed selection."""
    if value == 0:
        return 0
    return math.copysign(1.0, value)


def _mod_value(a: NumberLike, b: NumberLike) -> NumberLike:
    """Evaluate ``Mod`` with the printed ``%`` operator semantics."""
    return a % b


# Call-fold rules evaluated on the stored payloads, type-preserving.
_EXACT_CALL_FOLDS: Dict[str, Callable] = {
    "Abs": abs,
    "floor": math.floor,
    "ceiling": math.ceil,
    "Min": min,
    "Max": max,
    "sign": _sign_value,
    "Mod": _mod_value,
}
# Call-fold rules evaluated on float-coerced arguments.
_FLOAT_CALL_FOLDS: Dict[str, Callable] = {
    "exp": math.exp,
    "expm1": math.expm1,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "log1p": math.log1p,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "asinh": math.asinh,
    "acosh": math.acosh,
    "atanh": math.atanh,
    "erf": math.erf,
    "erfc": math.erfc,
    "gamma": math.gamma,
    "loggamma": math.lgamma,
    "hypot": math.hypot,
    "copysign": math.copysign,
    "fmod": math.fmod,
    "remainder": math.remainder,
    "pow": math.pow,
}


def _fold_numeric_call(
    name: str, values: Tuple[NumberLike, ...]
) -> Optional[NumberLike]:
    """Fold a known function applied to numeric literals.

    Cubie returns ``None`` for unknown names, arity mismatches, domain
    errors and non-finite results, leaving the call node in place.
    """
    exact = _EXACT_CALL_FOLDS.get(name)
    if exact is not None:
        try:
            result = exact(*values)
        except (ArithmeticError, ValueError, TypeError):
            return None
        if isinstance(result, float) and not math.isfinite(result):
            return None
        return result
    fn = _FLOAT_CALL_FOLDS.get(name)
    if fn is None:
        return None
    try:
        result = fn(*(float(v) for v in values))
    except (ArithmeticError, ValueError, TypeError):
        return None
    if not math.isfinite(result):
        return None
    return result


def call(name: str, *args: ExprLike) -> Expr:
    """Return the interned function application ``name(args...)``.

    When you pass numeric literals to a known math function, cubie
    evaluates the call to a
    :class:`~cubie.odesystems.symbolic.engine.Num` if the result is
    finite.
    """
    arg_nodes = tuple(_as_expr(a) for a in args)
    if arg_nodes and all(isinstance(a, Num) for a in arg_nodes):
        folded = _fold_numeric_call(
            name, tuple(a.value for a in arg_nodes)
        )
        if folded is not None:
            return num(folded)
    key = ("call", name, tuple(id(a) for a in arg_nodes))
    return _intern(key, lambda: Call(name, arg_nodes))


def piecewise(*pairs: Tuple[ExprLike, Expr]) -> Expr:
    """Return the interned piecewise selection over ``(value, cond)``.

    Cubie drops :data:`~cubie.odesystems.symbolic.engine.FALSE`
    branches, stops after the first
    :data:`~cubie.odesystems.symbolic.engine.TRUE` branch and merges
    trailing branches whose value matches the default into the default.

    Raises
    ------
    ValueError
        If no live branch remains or the final condition is not
        :data:`~cubie.odesystems.symbolic.engine.TRUE`.
    """
    norm: List[Tuple[Expr, Expr]] = []
    for value, cond in pairs:
        value = _as_expr(value)
        if cond is FALSE:
            continue
        norm.append((value, cond))
        if cond is TRUE:
            break
    if not norm:
        raise ValueError("piecewise requires at least one live branch")
    if norm[-1][1] is not TRUE:
        raise ValueError("piecewise requires a final true branch")
    while len(norm) >= 2 and norm[-2][0] is norm[-1][0]:
        norm.pop(-2)
    if len(norm) == 1:
        return norm[0][0]
    pairs_tuple = tuple(norm)
    key = (
        "piecewise",
        tuple((id(v), id(c)) for v, c in pairs_tuple),
    )
    return _intern(key, lambda: Piecewise(pairs_tuple))


_REL_FOLDS = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


def rel(op: str, lhs: ExprLike, rhs: ExprLike) -> Expr:
    """Return the interned relation ``lhs <op> rhs``.

    When both operands are numeric literals, cubie folds the comparison
    to :data:`~cubie.odesystems.symbolic.engine.TRUE` or
    :data:`~cubie.odesystems.symbolic.engine.FALSE`.

    Raises
    ------
    ValueError
        If ``op`` is not one of ``"<"``, ``"<="``, ``">"``, ``">="``,
        ``"=="`` or ``"!="``.
    """
    if op not in ("<", "<=", ">", ">=", "==", "!="):
        raise ValueError(f"unsupported relational operator: {op}")
    lhs = _as_expr(lhs)
    rhs = _as_expr(rhs)
    if isinstance(lhs, Num) and isinstance(rhs, Num):
        return _bool_const(_REL_FOLDS[op](lhs.value, rhs.value))
    key = ("rel", op, id(lhs), id(rhs))
    return _intern(key, lambda: Rel(op, lhs, rhs))


def bool_op(kind: str, *args: Expr) -> Expr:
    """Return the interned boolean combination of ``args``.

    Cubie folds :data:`~cubie.odesystems.symbolic.engine.TRUE` and
    :data:`~cubie.odesystems.symbolic.engine.FALSE` arguments directly.

    Raises
    ------
    ValueError
        If ``kind`` is not ``"and"``, ``"or"`` or ``"not"``, or if
        ``"not"`` does not receive exactly one argument.
    """
    if kind not in ("and", "or", "not"):
        raise ValueError(f"unsupported boolean operator: {kind}")
    if kind == "not" and len(args) != 1:
        raise ValueError("'not' takes exactly one argument")
    if kind == "not":
        if args[0] is TRUE:
            return FALSE
        if args[0] is FALSE:
            return TRUE
    elif kind == "and":
        if any(arg is FALSE for arg in args):
            return FALSE
        live = [arg for arg in args if arg is not TRUE]
        if not live:
            return TRUE
        if len(live) == 1:
            return live[0]
        args = tuple(live)
    else:
        if any(arg is TRUE for arg in args):
            return TRUE
        live = [arg for arg in args if arg is not FALSE]
        if not live:
            return FALSE
        if len(live) == 1:
            return live[0]
        args = tuple(live)
    key = ("boolop", kind, tuple(id(a) for a in args))
    args_tuple = tuple(args)
    return _intern(key, lambda: BoolOp(kind, args_tuple))


# ----------------------------------------------------------------
# Traversals
# ----------------------------------------------------------------


def _children(node: Expr) -> Tuple[Expr, ...]:
    """Return the direct children of ``node``."""
    if isinstance(node, (Add, Mul, Call, BoolOp)):
        return node.args
    if isinstance(node, Pow):
        return (node.base, node.exp)
    if isinstance(node, Piecewise):
        flat: List[Expr] = []
        for value, cond in node.pairs:
            flat.append(value)
            flat.append(cond)
        return tuple(flat)
    if isinstance(node, Rel):
        return (node.lhs, node.rhs)
    return ()


def _rebuild(node: Expr, children: Tuple[Expr, ...]) -> Expr:
    """Rebuild ``node`` with replacement ``children``."""
    if isinstance(node, Add):
        return add(*children)
    if isinstance(node, Mul):
        return mul(*children)
    if isinstance(node, Pow):
        return pow_(children[0], children[1])
    if isinstance(node, Call):
        return call(node.name, *children)
    if isinstance(node, Piecewise):
        pairs = tuple(
            (children[i], children[i + 1])
            for i in range(0, len(children), 2)
        )
        return piecewise(*pairs)
    if isinstance(node, Rel):
        return rel(node.op, children[0], children[1])
    if isinstance(node, BoolOp):
        return bool_op(node.kind, *children)
    return node


def xreplace(
    node: Expr,
    mapping: Dict[Expr, Expr],
    memo: Optional[Dict[Expr, Expr]] = None,
) -> Expr:
    """Replace nodes appearing in ``mapping`` in one simultaneous pass.

    Parameters
    ----------
    node
        Expression to rewrite.
    mapping
        Node-for-node replacements. Cubie matches keys by interned
        identity, top-down, without revisiting replacement images.
    memo
        Optional shared memo dictionary. When you pass one dictionary
        across several calls that share the same ``mapping``, cubie
        reuses earlier rewrites.

    Returns
    -------
    Expr
        Rewritten expression, or ``node`` itself if nothing matched.
    """
    if not mapping:
        return node
    if memo is None:
        memo = {}

    def walk(current: Expr) -> Expr:
        hit = mapping.get(current)
        if hit is not None:
            return hit
        cached = memo.get(current)
        if cached is not None:
            return cached
        children = _children(current)
        if not children:
            memo[current] = current
            return current
        new_children = tuple(walk(child) for child in children)
        if new_children == children:
            result = current
        else:
            result = _rebuild(current, new_children)
        memo[current] = result
        return result

    return walk(node)


def _distribute(factors: Tuple[Expr, ...]) -> Expr:
    """Multiply out ``factors`` into a sum with no sum factors."""
    terms: List[Tuple[Expr, ...]] = [()]
    for factor in factors:
        summands = factor.args if isinstance(factor, Add) else (factor,)
        terms = [term + (summand,) for term in terms for summand in summands]
    return add(*(mul(*term) for term in terms))


def expand(node: Expr) -> Expr:
    """Distribute products over sums and integer powers over products.

    Cubie also expands positive integer powers of sums.
    """
    memo: Dict[Expr, Expr] = {}

    def walk(current: Expr) -> Expr:
        cached = memo.get(current)
        if cached is not None:
            return cached
        if isinstance(current, Add):
            result = add(*(walk(arg) for arg in current.args))
        elif isinstance(current, Mul):
            result = _distribute(tuple(walk(arg) for arg in current.args))
        elif (
            isinstance(current, Pow)
            and isinstance(current.exp, Num)
            and isinstance(current.exp.value, int)
        ):
            base = walk(current.base)
            if isinstance(base, Mul):
                result = _distribute(
                    tuple(walk(pow_(arg, current.exp)) for arg in base.args)
                )
            elif isinstance(base, Add) and current.exp.value > 0:
                result = _distribute((base,) * current.exp.value)
            else:
                result = pow_(base, current.exp)
        else:
            result = current
        memo[current] = result
        return result

    return walk(node)


def rationalize(node: Expr) -> Expr:
    """Replace finite float literals with exact rational values."""
    memo: Dict[Expr, Expr] = {}

    def walk(current: Expr) -> Expr:
        cached = memo.get(current)
        if cached is not None:
            return cached
        if isinstance(current, Num):
            value = current.value
            if isinstance(value, float) and math.isfinite(value):
                result = num(Fraction(value))
            else:
                result = current
        else:
            children = _children(current)
            new_children = tuple(walk(child) for child in children)
            if new_children == children:
                result = current
            else:
                result = _rebuild(current, new_children)
        memo[current] = result
        return result

    return walk(node)


def free_atoms(node: Expr) -> frozenset:
    """Return the leaf symbols referenced by ``node``.

    Cubie collects all :class:`~cubie.odesystems.symbolic.engine.Sym`,
    :class:`~cubie.odesystems.symbolic.engine.Local` and
    :class:`~cubie.odesystems.symbolic.engine.Arr` leaves in ``node``
    and caches the result on each node across the shared DAG so
    repeated queries over large assignment lists stay cheap.
    """
    cached = getattr(node, "_free", None)
    if cached is not None:
        return cached
    if isinstance(node, (Sym, Local, Arr)):
        result = frozenset((node,))
    else:
        result = frozenset().union(
            *(free_atoms(child) for child in _children(node))
        )
    node._free = result
    return result


def count_ops(node: Expr, memo: Optional[Dict[Expr, int]] = None) -> int:
    """Return an arithmetic operation count for ``node``.

    Cubie counts one operation per binary combination in sums and
    products, one per power, function call, relation and piecewise
    branch test, and one per operand in boolean combinations. Cubie
    tracks tree size as a relative cost heuristic for the
    auxiliary-cache planner rather than an exact FLOP model.
    """
    if memo is None:
        memo = {}
    cached = memo.get(node)
    if cached is not None:
        return cached
    if isinstance(node, (Num, Sym, Local, Arr, BoolConst)):
        result = 0
    elif isinstance(node, (Add, Mul)):
        result = len(node.args) - 1 + sum(
            count_ops(a, memo) for a in node.args
        )
    elif isinstance(node, Pow):
        result = (
            1
            + count_ops(node.base, memo)
            + count_ops(node.exp, memo)
        )
    elif isinstance(node, Call):
        result = 1 + sum(count_ops(a, memo) for a in node.args)
    elif isinstance(node, Piecewise):
        result = 0
        for value, cond in node.pairs:
            result += 1 + count_ops(value, memo) + count_ops(cond, memo)
    elif isinstance(node, Rel):
        result = (
            1
            + count_ops(node.lhs, memo)
            + count_ops(node.rhs, memo)
        )
    elif isinstance(node, BoolOp):
        result = len(node.args) + sum(
            count_ops(a, memo) for a in node.args
        )
    else:
        raise TypeError(f"unknown node type: {type(node)!r}")
    memo[node] = result
    return result


# Relative device throughput costs; an add or multiply is 1.
DEVICE_WEIGHT_DIVIDE = 4
DEVICE_WEIGHT_SQRT = 8
DEVICE_WEIGHT_TRANSCENDENTAL = 16
DEVICE_CALL_WEIGHTS: Dict[str, int] = {
    name: 1
    for name in (
        "abs",
        "fabs",
        "min",
        "max",
        "fmin",
        "fmax",
        "floor",
        "ceil",
        "trunc",
        "round",
        "copysign",
        "sign",
    )
}
DEVICE_CALL_WEIGHTS["sqrt"] = DEVICE_WEIGHT_SQRT

# Largest integer exponent printed as a multiplication chain.
_POW_CHAIN_LIMIT = 8


def _pow_device_weight(exp: Expr) -> int:
    """Return the device cost of raising a value to ``exp``."""
    if isinstance(exp, Num):
        value = exp.value
        if value == 0.5:
            return DEVICE_WEIGHT_SQRT
        if value == -0.5:
            return DEVICE_WEIGHT_SQRT + DEVICE_WEIGHT_DIVIDE
        integer = int_value(exp)
        if integer is not None and abs(integer) <= _POW_CHAIN_LIMIT:
            cost = max(abs(integer) - 1, 0)
            if integer < 0:
                cost += DEVICE_WEIGHT_DIVIDE
            return cost
    return DEVICE_WEIGHT_TRANSCENDENTAL


def count_device_ops(
    node: Expr, memo: Optional[Dict[Expr, int]] = None
) -> int:
    """Return a device-weighted operation count for ``node``.

    Cubie assigns unit weight to additions, multiplications and simple
    comparisons, models small integer powers as multiplication chains,
    applies mid-range weights to divisions and square roots, and gives
    transcendental calls and general powers the highest weight.
    """
    if memo is None:
        memo = {}
    cached = memo.get(node)
    if cached is not None:
        return cached
    if isinstance(node, (Num, Sym, Local, Arr, BoolConst)):
        result = 0
    elif isinstance(node, (Add, Mul)):
        result = len(node.args) - 1 + sum(
            count_device_ops(a, memo) for a in node.args
        )
    elif isinstance(node, Pow):
        result = (
            _pow_device_weight(node.exp)
            + count_device_ops(node.base, memo)
            + count_device_ops(node.exp, memo)
        )
    elif isinstance(node, Call):
        result = DEVICE_CALL_WEIGHTS.get(
            node.name, DEVICE_WEIGHT_TRANSCENDENTAL
        ) + sum(count_device_ops(a, memo) for a in node.args)
    elif isinstance(node, Piecewise):
        result = 0
        for value, cond in node.pairs:
            result += (
                1
                + count_device_ops(value, memo)
                + count_device_ops(cond, memo)
            )
    elif isinstance(node, Rel):
        result = (
            1
            + count_device_ops(node.lhs, memo)
            + count_device_ops(node.rhs, memo)
        )
    elif isinstance(node, BoolOp):
        result = len(node.args) + sum(
            count_device_ops(a, memo) for a in node.args
        )
    else:
        raise TypeError(f"unknown node type: {type(node)!r}")
    memo[node] = result
    return result


# ----------------------------------------------------------------
# Differentiation
# ----------------------------------------------------------------


class DifferentiationError(NotImplementedError):
    """Error raised when cubie has no analytic derivative rule."""


_SQRT_PI = 1.7724538509055159  # float(sqrt(pi)), used by erf/erfc
_LN2 = 0.6931471805599453
_LN10 = 2.302585092994046


def _d_exp(args, dargs):
    return mul(call("exp", args[0]), dargs[0])


def _d_expm1(args, dargs):
    return mul(call("exp", args[0]), dargs[0])


def _d_log(args, dargs):
    return div(dargs[0], args[0])


def _d_log2(args, dargs):
    return div(dargs[0], mul(num(_LN2), args[0]))


def _d_log10(args, dargs):
    return div(dargs[0], mul(num(_LN10), args[0]))


def _d_log1p(args, dargs):
    return div(dargs[0], add(ONE, args[0]))


def _d_sqrt(args, dargs):
    return div(dargs[0], mul(num(2), call("sqrt", args[0])))


def _d_sin(args, dargs):
    return mul(call("cos", args[0]), dargs[0])


def _d_cos(args, dargs):
    return mul(NEG_ONE, call("sin", args[0]), dargs[0])


def _d_tan(args, dargs):
    return mul(
        add(ONE, pow_(call("tan", args[0]), num(2))), dargs[0]
    )


def _d_asin(args, dargs):
    return div(
        dargs[0],
        call("sqrt", sub(ONE, pow_(args[0], num(2)))),
    )


def _d_acos(args, dargs):
    return neg(
        div(
            dargs[0],
            call("sqrt", sub(ONE, pow_(args[0], num(2)))),
        )
    )


def _d_atan(args, dargs):
    return div(dargs[0], add(ONE, pow_(args[0], num(2))))


def _d_atan2(args, dargs):
    y, x = args
    dy, dx = dargs
    denom = add(pow_(x, num(2)), pow_(y, num(2)))
    return div(sub(mul(x, dy), mul(y, dx)), denom)


def _d_sinh(args, dargs):
    return mul(call("cosh", args[0]), dargs[0])


def _d_cosh(args, dargs):
    return mul(call("sinh", args[0]), dargs[0])


def _d_tanh(args, dargs):
    return mul(
        sub(ONE, pow_(call("tanh", args[0]), num(2))), dargs[0]
    )


def _d_asinh(args, dargs):
    return div(
        dargs[0],
        call("sqrt", add(pow_(args[0], num(2)), ONE)),
    )


def _d_acosh(args, dargs):
    return div(
        dargs[0],
        call("sqrt", sub(pow_(args[0], num(2)), ONE)),
    )


def _d_atanh(args, dargs):
    return div(dargs[0], sub(ONE, pow_(args[0], num(2))))


def _d_erf(args, dargs):
    gauss = call("exp", neg(pow_(args[0], num(2))))
    return mul(num(2.0 / _SQRT_PI), gauss, dargs[0])


def _d_erfc(args, dargs):
    gauss = call("exp", neg(pow_(args[0], num(2))))
    return mul(num(-2.0 / _SQRT_PI), gauss, dargs[0])


def _d_abs(args, dargs):
    return mul(call("sign", args[0]), dargs[0])


def _d_zero(args, dargs):
    return ZERO


def _d_mod(args, dargs):
    # Mod(a, b) = a - b*floor(a/b); floor differentiates to zero
    # almost everywhere.
    a, b = args
    da, db = dargs
    return sub(da, mul(call("floor", div(a, b)), db))


def _d_min(args, dargs):
    return _minmax_derivative(args, dargs, "<=")


def _d_max(args, dargs):
    return _minmax_derivative(args, dargs, ">=")


def _minmax_derivative(args, dargs, op):
    """Return the piecewise derivative for n-ary Min or Max calls."""
    value, dvalue = args[0], dargs[0]
    for other, dother in zip(args[1:], dargs[1:]):
        cond = rel(op, value, other)
        dvalue = piecewise((dvalue, cond), (dother, TRUE))
        value = piecewise((value, cond), (other, TRUE))
    return dvalue


_DERIVATIVES: Dict[str, Callable] = {
    "exp": _d_exp,
    "expm1": _d_expm1,
    "log": _d_log,
    "log2": _d_log2,
    "log10": _d_log10,
    "log1p": _d_log1p,
    "sqrt": _d_sqrt,
    "sin": _d_sin,
    "cos": _d_cos,
    "tan": _d_tan,
    "asin": _d_asin,
    "acos": _d_acos,
    "atan": _d_atan,
    "atan2": _d_atan2,
    "sinh": _d_sinh,
    "cosh": _d_cosh,
    "tanh": _d_tanh,
    "asinh": _d_asinh,
    "acosh": _d_acosh,
    "atanh": _d_atanh,
    "erf": _d_erf,
    "erfc": _d_erfc,
    "Abs": _d_abs,
    "sign": _d_zero,
    "floor": _d_zero,
    "ceiling": _d_zero,
    "Min": _d_min,
    "Max": _d_max,
    "Mod": _d_mod,
}

_NO_DERIVATIVE = frozenset(
    ("gamma", "loggamma", "hypot", "fmod", "remainder", "copysign")
)


def diff(
    node: Expr,
    var: Union[Sym, Arr],
    memo: Optional[Dict[Expr, Expr]] = None,
    derivative_names: Optional[Dict[str, str]] = None,
) -> Expr:
    """Differentiate ``node`` with respect to ``var``.

    Parameters
    ----------
    node
        Expression to differentiate.
    var
        Scalar symbol or array reference treated as the differentiation
        variable. Cubie treats all other leaves as constants.
    memo
        Optional memo dictionary keyed by node. When you pass one
        dictionary across calls that share the same ``var``, cubie
        reuses intermediate derivatives across the DAG.
    derivative_names
        Optional mapping from user-function name to its
        derivative-placeholder print name. For an unknown function
        absent from this mapping, cubie emits
        ``d_<name>(args..., arg_index)`` (stripping trailing
        underscores from ``name``).

    Returns
    -------
    Expr
        Analytic derivative folded through the interning constructors.

    Raises
    ------
    DifferentiationError
        If cubie attempts to differentiate a boolean expression
        (``Rel`` or ``BoolOp``), or a known math function with no
        analytic derivative rule (such as ``gamma`` or ``loggamma``).
        Cubie keeps ``Piecewise`` conditions intact and differentiates
        only their branch values.
    """
    if memo is None:
        memo = {}
    names = derivative_names or {}

    def walk(current: Expr) -> Expr:
        if current is var:
            return ONE
        if isinstance(current, (Num, Sym, Local, Arr, BoolConst)):
            return ZERO
        cached = memo.get(current)
        if cached is not None:
            return cached
        if isinstance(current, Add):
            result = add(*(walk(a) for a in current.args))
        elif isinstance(current, Mul):
            terms = []
            args = current.args
            for i, factor in enumerate(args):
                dfactor = walk(factor)
                if dfactor is ZERO:
                    continue
                rest = args[:i] + args[i + 1:]
                terms.append(mul(dfactor, *rest))
            result = add(*terms) if terms else ZERO
        elif isinstance(current, Pow):
            base, exponent = current.base, current.exp
            dbase = walk(base)
            dexp = walk(exponent)
            terms = []
            if dbase is not ZERO:
                terms.append(
                    mul(
                        exponent,
                        pow_(base, sub(exponent, ONE)),
                        dbase,
                    )
                )
            if dexp is not ZERO:
                terms.append(
                    mul(current, call("log", base), dexp)
                )
            result = add(*terms) if terms else ZERO
        elif isinstance(current, Call):
            dargs = [walk(a) for a in current.args]
            if all(d is ZERO for d in dargs):
                result = ZERO
            else:
                rule = _DERIVATIVES.get(current.name)
                if rule is not None:
                    result = rule(current.args, dargs)
                elif current.name in _NO_DERIVATIVE:
                    raise DifferentiationError(
                        f"no analytic derivative rule for "
                        f"'{current.name}'"
                    )
                else:
                    # User function: chain rule through derivative
                    # placeholders d_<name>(args..., arg_index).
                    target = names.get(
                        current.name, f"d_{current.name.rstrip('_')}"
                    )
                    terms = []
                    for i, dArg in enumerate(dargs):
                        if dArg is ZERO:
                            continue
                        partial = call(
                            target, *current.args, num(i)
                        )
                        terms.append(mul(partial, dArg))
                    result = add(*terms) if terms else ZERO
        elif isinstance(current, Piecewise):
            result = piecewise(
                *((walk(v), c) for v, c in current.pairs)
            )
        elif isinstance(current, (Rel, BoolOp)):
            raise DifferentiationError(
                "cannot differentiate a boolean expression"
            )
        else:
            raise TypeError(f"unknown node type: {type(current)!r}")
        memo[current] = result
        return result

    return walk(node)
