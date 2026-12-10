"""Emit CUDA factory code for direct sparse LU linear solves.

Published Functions
-------------------
:func:`generate_lu_solve_code`
    Emit the direct solve CUDA factory for one helper variant.

:func:`generate_init_lu_solve_code`
    Emit the direct solve factory for the consistent-initialisation
    matrix.

:func:`generate_lu_prepare_blocks_code`
    Emit the step-start block factorisation factory filling
    ``cached_aux``.

:func:`generate_lu_smoothing_solve_code`
    Emit the error-smoothing solve sharing the real eigenvalue block.

Cubie stores the inverse pivot in each diagonal factor slot (the
reciprocal for real blocks and ``conj(p)/|p|**2`` for complex blocks)
so eliminations and substitutions multiply instead of dividing. Cubie
selects static row and column pivots through
:func:`~cubie.odesystems.symbolic.codegen.lu_pivoting.best_ordering`
to minimise factor nonzeros, preferring entries inside a stage block on
stacked FIRK matrices, and raises ``ValueError`` if the pattern is
structurally singular. For prefactored variants, cubie compacts the
``cached_aux`` layout identically across preparation, solve, and
smoothing factories so structurally zero entries read as literal zero
and duplicate entries alias the first slot storing their value.
"""

from typing import (
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import sympy as sp

from cubie.odesystems.solver_helpers import HelperVariant
from cubie.odesystems.symbolic.engine import expr as ir
from cubie.odesystems.symbolic.engine.adapter import SystemIR, system_ir
from cubie.odesystems.symbolic.engine.assignments import (
    cse_and_stack,
    prune_unused,
    topological_sort,
)
from cubie.odesystems.symbolic.engine.printer import (
    print_cuda_multiple,
)
from cubie.odesystems.symbolic.codegen.linear_operators import (
    _resolve_jacobian,
    _resolve_jvp,
    _state_increment_subs,
    hoisted_scale,
)
from cubie.odesystems.symbolic.codegen.nonlinear_residuals import (
    build_stage_substitutions,
)
from cubie.odesystems.symbolic.parsing.jvp_equations import JVPEquations
from cubie.odesystems.symbolic.parsing import (
    ParsedEquations,
)
from cubie.odesystems.layout import SystemLayout
from cubie.odesystems.symbolic.codegen._matrix_utils import (
    block_eigenstructure,
    mass_diagonal_flags,
)
from cubie.odesystems.symbolic.codegen.lu_pivoting import (
    best_ordering,
)
from cubie.odesystems.symbolic.codegen._stage_utils import (
    build_stage_metadata,
    prepare_stage_data,
)
from cubie._env import operation_ordering_default
from cubie.time_logger import default_timelogger

for _variant in HelperVariant:
    default_timelogger.register_event(
        f"codegen_lu_solve_{_variant.value}",
        "codegen",
        f"Codegen time for the {_variant.value} direct LU solve",
    )
    default_timelogger.register_event(
        f"codegen_lu_prepare_blocks_{_variant.value}",
        "codegen",
        f"Codegen time for the {_variant.value} LU block preparation",
    )
default_timelogger.register_event(
    "codegen_lu_smoothing_solve",
    "codegen",
    "Codegen time for the LU smoothing solve",
)
default_timelogger.register_event(
    "codegen_init_lu_solve",
    "codegen",
    "Codegen time for generate_init_lu_solve_code",
)

LU_SOLVE_TEMPLATE = (
    "\n"
    "# AUTO-GENERATED DIRECT LU SOLVE FACTORY\n"
    "def {func_name}(precision, lineinfo=None):\n"
    '    """Auto-generated direct sparse LU solve.\n'
    "    Solves (beta * M - gamma * a_ij * h * J) @ x = rhs with a\n"
    "    static symbolic factorisation; beta and gamma are baked in\n"
    "    as numeric literals and J is evaluated at\n"
    "    {eval_point}.\n"
    "    Returns device function:\n"
    "      lu_solve(state, parameters, drivers, cached_aux, base_state,\n"
    "               t, h, a_ij, rhs, x, factor) -> int32\n"
    "    Pivots are structurally nonzero by the static row and\n"
    "    column pivot order; always returns int32(0).\n"
    "    rhs is read-only; x is written unconditionally.\n"
    '    """\n'
    "    @cuda.jit(\n"
    "        device=True,\n"
    "        inline=True,\n"
    "        **get_jit_kwargs(lineinfo))\n"
    "    def lu_solve(\n"
    "        state, parameters, drivers, cached_aux, base_state, t,\n"
    "        _cubie_codegen_h, _cubie_codegen_a_ij, rhs, x, factor\n"
    "    ):\n"
    "{body}\n"
    "        return int32(0)\n"
    "    return lu_solve\n"
    "# Buffer sizes read by the helper registry\n"
    "{func_name}.aux_count = None\n"
    "{func_name}.lu_nnz = {lu_nnz}\n"
)


LU_SUBSTITUTE_TEMPLATE = (
    "\n"
    "# AUTO-GENERATED PREFACTORED LU SUBSTITUTION FACTORY\n"
    "def {func_name}(precision, lineinfo=None):\n"
    '    """Auto-generated prefactored LU substitution.\n'
    "    {description}\n"
    "    Factors are read from cached_aux, filled by the companion\n"
    "    lu_prepare_blocks helper at step start.\n"
    "    Returns device function:\n"
    "      lu_solve(state, parameters, drivers, cached_aux,\n"
    "               base_state, t, h, a_ij, rhs, x, factor) -> int32\n"
    "    rhs is read-only; x is written unconditionally.\n"
    '    """\n'
    "{preamble}"
    "    @cuda.jit(\n"
    "        device=True,\n"
    "        inline=True,\n"
    "        **get_jit_kwargs(lineinfo))\n"
    "    def lu_solve(\n"
    "        state, parameters, drivers, cached_aux, base_state, t,\n"
    "        _cubie_codegen_h, _cubie_codegen_a_ij, rhs, x, factor\n"
    "    ):\n"
    "{body}\n"
    "        return int32(0)\n"
    "    return lu_solve\n"
    "# Buffer sizes read by the helper registry\n"
    "{func_name}.aux_count = None\n"
    "{func_name}.lu_nnz = {lu_nnz}\n"
)


LU_PREPARE_TEMPLATE = (
    "\n"
    "# AUTO-GENERATED LU BLOCK PREPARATION FACTORY\n"
    "def {func_name}(precision, lineinfo=None):\n"
    '    """Auto-generated step-start LU block factorisation.\n'
    "    {description}\n"
    "    Evaluates J once at the given state and stores every block's\n"
    "    L/U entries into cached_aux at literal offsets. Diagonal\n"
    "    slots hold reciprocal (real) or inverse (complex) pivots.\n"
    "    Returns device function:\n"
    "      prepare_lu(state, parameters, drivers, t, h, cached_aux)\n"
    "          -> int32\n"
    "    Pivots are structurally nonzero by the static row and\n"
    "    column pivot order; always returns int32(0).\n"
    '    """\n'
    "    @cuda.jit(\n"
    "        device=True,\n"
    "        inline=True,\n"
    "        **get_jit_kwargs(lineinfo))\n"
    "    def prepare_lu(\n"
    "        state, parameters, drivers, t, _cubie_codegen_h,"
    " cached_aux\n"
    "    ):\n"
    "{body}\n"
    "        return int32(0)\n"
    "    return prepare_lu\n"
    "# Buffer sizes read by the helper registry\n"
    "{func_name}.aux_count = {aux_count}\n"
    "{func_name}.lu_nnz = None\n"
)


def _mass_strong_entries(
    mass_diag: Tuple[bool, ...],
    n: int,
) -> Set[Tuple[int, int]]:
    """Return diagonal indices whose mass-matrix entry is nonzero."""
    return {(i, i) for i in range(n) if mass_diag[i]}


def _real_factor_core(
    lu_pattern: Set[Tuple[int, int]],
    w_lookup: Callable[[int, int], ir.Expr],
    read_ref: Callable[[int, int], ir.Expr],
    store: Callable[[int, int, ir.Expr], None],
    bind: Callable[[str, ir.Expr], ir.Expr],
    name_prefix: str,
) -> None:
    """Run one real block's elimination through the callbacks.

    Cubie stores the reciprocal of each pivot in its diagonal slot.
    """
    for (a, b) in sorted(lu_pattern):
        terms = [w_lookup(a, b)]
        for m in range(min(a, b)):
            if (a, m) in lu_pattern and (m, b) in lu_pattern:
                terms.append(
                    ir.mul(
                        ir.num(-1),
                        read_ref(a, m),
                        read_ref(m, b),
                    )
                )
        total = ir.add(*terms)
        if a > b:
            store(a, b, ir.mul(total, read_ref(b, b)))
        elif a == b:
            pivot = bind(f"{name_prefix}_d_{a}", total)
            store(a, a, ir.div(ir.ONE, pivot))
        else:
            store(a, b, total)


def _real_factor_exprs(
    lu_pattern: Set[Tuple[int, int]],
    w_lookup: Callable[[int, int], ir.Expr],
    write_ref: Callable[[int, int], ir.Expr],
    read_ref: Callable[[int, int], ir.Expr],
    name_prefix: str,
) -> List[Tuple[ir.Expr, ir.Expr]]:
    """Return one real block's elimination assignments."""
    exprs: List[Tuple[ir.Expr, ir.Expr]] = []

    def bind(name: str, value: ir.Expr) -> ir.Expr:
        named = ir.sym(name)
        exprs.append((named, value))
        return named

    def store(a: int, b: int, value: ir.Expr) -> None:
        exprs.append((write_ref(a, b), value))

    _real_factor_core(
        lu_pattern, w_lookup, read_ref, store, bind, name_prefix
    )
    return exprs


def _real_factor_values(
    lu_pattern: Set[Tuple[int, int]],
    w_lookup: Callable[[int, int], ir.Expr],
) -> Dict[Tuple[int, int], ir.Expr]:
    """Return one real block's folded factor values by entry."""
    values: Dict[Tuple[int, int], ir.Expr] = {}

    def bind(name: str, value: ir.Expr) -> ir.Expr:
        return value

    def store(a: int, b: int, value: ir.Expr) -> None:
        values[(a, b)] = value

    def read_ref(a: int, b: int) -> ir.Expr:
        return values[(a, b)]

    _real_factor_core(
        lu_pattern, w_lookup, read_ref, store, bind, ""
    )
    return values


def _real_substitution_exprs(
    lu_pattern: Set[Tuple[int, int]],
    col_perm: List[int],
    read_ref: Callable[[int, int], ir.Expr],
    rhs_read: Callable[[int], ir.Expr],
    out_write: Callable[[int, ir.Expr], Tuple[ir.Expr, ir.Expr]],
    name_prefix: str,
) -> List[Tuple[ir.Expr, ir.Expr]]:
    """Return forward and back substitution for one real block.

    Cubie passes original column indices to ``out_write``.
    """
    n = len(col_perm)
    exprs: List[Tuple[ir.Expr, ir.Expr]] = []
    y_syms: List[ir.Expr] = []
    for a in range(n):
        terms = [rhs_read(a)]
        for b in range(a):
            if (a, b) in lu_pattern:
                terms.append(
                    ir.mul(ir.num(-1), read_ref(a, b), y_syms[b])
                )
        if len(terms) == 1:
            # No eliminated rows feed this one; read rhs directly.
            y_syms.append(terms[0])
        else:
            y_sym = ir.sym(f"{name_prefix}_y_{a}")
            y_syms.append(y_sym)
            exprs.append((y_sym, ir.add(*terms)))
    x_syms = [ir.sym(f"{name_prefix}_xs_{a}") for a in range(n)]
    for a in range(n - 1, -1, -1):
        terms = [y_syms[a]]
        for b in range(a + 1, n):
            if (a, b) in lu_pattern:
                terms.append(
                    ir.mul(ir.num(-1), read_ref(a, b), x_syms[b])
                )
        exprs.append(
            (x_syms[a], ir.mul(ir.add(*terms), read_ref(a, a)))
        )
    for a in range(n):
        exprs.append(out_write(col_perm[a], x_syms[a]))
    return exprs


def _complex_factor_core(
    lu_pattern: Set[Tuple[int, int]],
    w_lookup: Callable[[int, int], Tuple[ir.Expr, ir.Expr]],
    read_pair: Callable[[int, int], Tuple[ir.Expr, ir.Expr]],
    store: Callable[[int, int, ir.Expr, ir.Expr], None],
    bind: Callable[[str, ir.Expr], ir.Expr],
    name_prefix: str,
) -> None:
    """Run one complex block's elimination through the callbacks.

    Cubie stores the inverse pivot ``conj(p)/|p|**2`` in each diagonal
    slot.
    """
    for (a, b) in sorted(lu_pattern):
        base_re, base_im = w_lookup(a, b)
        terms_re = [base_re]
        terms_im = [base_im]
        for m in range(min(a, b)):
            if (a, m) in lu_pattern and (m, b) in lu_pattern:
                l_re, l_im = read_pair(a, m)
                u_re, u_im = read_pair(m, b)
                terms_re.append(
                    ir.mul(ir.num(-1), l_re, u_re)
                )
                terms_re.append(ir.mul(l_im, u_im))
                terms_im.append(
                    ir.mul(ir.num(-1), l_re, u_im)
                )
                terms_im.append(
                    ir.mul(ir.num(-1), l_im, u_re)
                )
        total_re = bind(
            f"{name_prefix}_t_{a}_{b}_re", ir.add(*terms_re)
        )
        total_im = bind(
            f"{name_prefix}_t_{a}_{b}_im", ir.add(*terms_im)
        )
        if a > b:
            inv_re, inv_im = read_pair(b, b)
            store(
                a,
                b,
                ir.sub(
                    ir.mul(total_re, inv_re),
                    ir.mul(total_im, inv_im),
                ),
                ir.add(
                    ir.mul(total_re, inv_im),
                    ir.mul(total_im, inv_re),
                ),
            )
        elif a == b:
            magnitude = bind(
                f"{name_prefix}_dmag_{a}",
                ir.add(
                    ir.mul(total_re, total_re),
                    ir.mul(total_im, total_im),
                ),
            )
            binv = bind(
                f"{name_prefix}_binv_{a}",
                ir.div(ir.ONE, magnitude),
            )
            store(
                a,
                a,
                ir.mul(total_re, binv),
                ir.neg(ir.mul(total_im, binv)),
            )
        else:
            store(a, b, total_re, total_im)


def _complex_factor_exprs(
    lu_pattern: Set[Tuple[int, int]],
    w_lookup: Callable[[int, int], Tuple[ir.Expr, ir.Expr]],
    write_pair: Callable[[int, int], Tuple[ir.Expr, ir.Expr]],
    read_pair: Callable[[int, int], Tuple[ir.Expr, ir.Expr]],
    name_prefix: str,
) -> List[Tuple[ir.Expr, ir.Expr]]:
    """Return one complex block's elimination as (re, im) pairs."""
    exprs: List[Tuple[ir.Expr, ir.Expr]] = []

    def bind(name: str, value: ir.Expr) -> ir.Expr:
        named = ir.sym(name)
        exprs.append((named, value))
        return named

    def store(
        a: int, b: int, value_re: ir.Expr, value_im: ir.Expr
    ) -> None:
        dest_re, dest_im = write_pair(a, b)
        exprs.append((dest_re, value_re))
        exprs.append((dest_im, value_im))

    _complex_factor_core(
        lu_pattern, w_lookup, read_pair, store, bind, name_prefix
    )
    return exprs


def _complex_factor_values(
    lu_pattern: Set[Tuple[int, int]],
    w_lookup: Callable[[int, int], Tuple[ir.Expr, ir.Expr]],
) -> Dict[Tuple[int, int], Tuple[ir.Expr, ir.Expr]]:
    """Return one complex block's folded factor values by entry."""
    values: Dict[Tuple[int, int], Tuple[ir.Expr, ir.Expr]] = {}

    def bind(name: str, value: ir.Expr) -> ir.Expr:
        return value

    def store(
        a: int, b: int, value_re: ir.Expr, value_im: ir.Expr
    ) -> None:
        values[(a, b)] = (value_re, value_im)

    def read_pair(a: int, b: int) -> Tuple[ir.Expr, ir.Expr]:
        return values[(a, b)]

    _complex_factor_core(
        lu_pattern, w_lookup, read_pair, store, bind, ""
    )
    return values


def _complex_substitution_exprs(
    lu_pattern: Set[Tuple[int, int]],
    col_perm: List[int],
    read_pair: Callable[[int, int], Tuple[ir.Expr, ir.Expr]],
    rhs_read: Callable[[int], Tuple[ir.Expr, ir.Expr]],
    out_write: Callable[
        [int, ir.Expr, ir.Expr],
        List[Tuple[ir.Expr, ir.Expr]],
    ],
    name_prefix: str,
) -> List[Tuple[ir.Expr, ir.Expr]]:
    """Return forward and back substitution for one complex block.

    Cubie passes original column indices to ``out_write``.
    """
    n = len(col_perm)
    exprs: List[Tuple[ir.Expr, ir.Expr]] = []
    y_re: List[ir.Expr] = []
    y_im: List[ir.Expr] = []
    for a in range(n):
        rhs_re_val, rhs_im_val = rhs_read(a)
        terms_re = [rhs_re_val]
        terms_im = [rhs_im_val]
        for b in range(a):
            if (a, b) in lu_pattern:
                l_re, l_im = read_pair(a, b)
                terms_re.append(
                    ir.mul(ir.num(-1), l_re, y_re[b])
                )
                terms_re.append(ir.mul(l_im, y_im[b]))
                terms_im.append(
                    ir.mul(ir.num(-1), l_re, y_im[b])
                )
                terms_im.append(
                    ir.mul(ir.num(-1), l_im, y_re[b])
                )
        if len(terms_re) == 1:
            # No eliminated rows feed this one; read rhs directly.
            y_re.append(terms_re[0])
            y_im.append(terms_im[0])
        else:
            re_sym = ir.sym(f"{name_prefix}_y_{a}_re")
            im_sym = ir.sym(f"{name_prefix}_y_{a}_im")
            y_re.append(re_sym)
            y_im.append(im_sym)
            exprs.append((re_sym, ir.add(*terms_re)))
            exprs.append((im_sym, ir.add(*terms_im)))
    x_re = [ir.sym(f"{name_prefix}_xs_{a}_re") for a in range(n)]
    x_im = [ir.sym(f"{name_prefix}_xs_{a}_im") for a in range(n)]
    for a in range(n - 1, -1, -1):
        terms_re = [y_re[a]]
        terms_im = [y_im[a]]
        for b in range(a + 1, n):
            if (a, b) in lu_pattern:
                u_re, u_im = read_pair(a, b)
                terms_re.append(
                    ir.mul(ir.num(-1), u_re, x_re[b])
                )
                terms_re.append(ir.mul(u_im, x_im[b]))
                terms_im.append(
                    ir.mul(ir.num(-1), u_re, x_im[b])
                )
                terms_im.append(
                    ir.mul(ir.num(-1), u_im, x_re[b])
                )
        num_re = ir.sym(f"{name_prefix}_n_{a}_re")
        num_im = ir.sym(f"{name_prefix}_n_{a}_im")
        exprs.append((num_re, ir.add(*terms_re)))
        exprs.append((num_im, ir.add(*terms_im)))
        inv_re, inv_im = read_pair(a, a)
        exprs.append(
            (
                x_re[a],
                ir.sub(
                    ir.mul(num_re, inv_re),
                    ir.mul(num_im, inv_im),
                ),
            )
        )
        exprs.append(
            (
                x_im[a],
                ir.add(
                    ir.mul(num_re, inv_im),
                    ir.mul(num_im, inv_re),
                ),
            )
        )
    for a in range(n):
        exprs.extend(out_write(col_perm[a], x_re[a], x_im[a]))
    return exprs


def _lu_body_from_entries(
    sysir: SystemIR,
    entry_exprs: Dict[Tuple[int, int], ir.Expr],
    mass_diag: Tuple[bool, ...],
    prefix_assigns: List[Tuple[ir.Expr, ir.Expr]],
    operation_ordering: str,
    beta: float,
    gamma: float,
    cse: bool = True,
    width: Optional[int] = None,
    jac_scale_exprs: Optional[Tuple[ir.Expr, ...]] = None,
) -> Tuple[str, int]:
    """Build the solve body from per-entry Jacobian expressions.

    Cubie builds the matrix ``beta * M - scale * J`` from the
    structurally nonzero Jacobian entries in ``entry_exprs`` and the
    auxiliary assignments in ``prefix_assigns``, folding ``beta`` and
    ``gamma`` in as numeric literals. When ``jac_scale_exprs`` is
    omitted, cubie scales ``J`` by ``gamma * a_ij * h``.

    Returns
    -------
    tuple of (str, int)
        Printed CUDA solve body and the factor buffer length.
    """
    system_n = len(sysir.state_symbols)
    n = width if width is not None else system_n
    strong = _mass_strong_entries(mass_diag, n)
    pattern = set(entry_exprs) | strong
    block_size = system_n if n != system_n else None
    row_perm, col_perm, lu_pattern, _ = best_ordering(
        pattern, n, strong, block_size
    )
    nnz = len(lu_pattern)
    slots = {
        entry: idx for idx, entry in enumerate(sorted(lu_pattern))
    }

    def factor_ref(a: int, b: int) -> ir.Expr:
        return ir.arr("factor", slots[(a, b)])

    beta_num = ir.num(beta)
    gamma_num = ir.num(gamma)
    a_ij_sym = ir.sym("_cubie_codegen_a_ij")
    h_sym = ir.sym("_cubie_codegen_h")
    if jac_scale_exprs is None:
        jac_scale_exprs = (gamma_num, a_ij_sym, h_sym)
    scale_assigns, scale = hoisted_scale(
        "_cubie_codegen_lu_scale", *jac_scale_exprs
    )

    w_syms: Dict[Tuple[int, int], ir.Expr] = {}
    w_assigns: List[Tuple[ir.Expr, ir.Expr]] = list(scale_assigns)
    row_position = {orig: k for k, orig in enumerate(row_perm)}
    col_position = {orig: k for k, orig in enumerate(col_perm)}
    for (i, j) in sorted(pattern):
        a, b = row_position[i], col_position[j]
        mass_term = (
            beta_num if (i == j and mass_diag[i]) else ir.ZERO
        )
        jac_term = entry_exprs.get((i, j), ir.ZERO)
        value = ir.sub(
            mass_term,
            ir.mul(scale, jac_term),
        )
        w_sym = ir.sym(f"_cubie_codegen_lu_w_{a}_{b}")
        w_syms[(a, b)] = w_sym
        w_assigns.append((w_sym, value))

    factor_exprs = _real_factor_exprs(
        lu_pattern,
        w_lookup=lambda a, b: w_syms.get((a, b), ir.ZERO),
        write_ref=factor_ref,
        read_ref=factor_ref,
        name_prefix="_cubie_codegen_lu",
    )
    exprs = list(prefix_assigns) + w_assigns + factor_exprs
    exprs.extend(
        _real_substitution_exprs(
            lu_pattern,
            col_perm,
            read_ref=factor_ref,
            rhs_read=lambda a: ir.arr("rhs", row_perm[a]),
            out_write=lambda orig, value: (
                ir.arr("x", orig),
                value,
            ),
            name_prefix="_cubie_codegen_lu",
        )
    )

    if cse:
        exprs = cse_and_stack(
            exprs, operation_ordering=operation_ordering
        )
    else:
        exprs = topological_sort(
            exprs, operation_ordering=operation_ordering
        )

    outputs = [ir.arr("x", i) for i in range(n)]
    exprs = prune_unused(exprs, output_symbols=outputs)

    lines = print_cuda_multiple(
        exprs,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    body = "\n".join("        " + ln for ln in lines)
    return body, nnz


def _inline_entry_exprs(
    sysir: SystemIR,
    jac: List[List[ir.Expr]],
    state_is_increment: bool,
    a_ij_expr: Optional[ir.Expr] = None,
) -> Tuple[
    Dict[Tuple[int, int], ir.Expr],
    List[Tuple[ir.Expr, ir.Expr]],
]:
    """Return substituted Jacobian entries plus their auxiliaries.

    Cubie renames derivative and observable outputs to codegen locals.
    When ``state_is_increment`` is ``True``, cubie evaluates every
    state symbol at ``base_state + a_ij * state``, replacing the
    runtime ``a_ij`` argument with ``a_ij_expr`` when supplied.
    """
    n = len(sysir.state_symbols)
    subs_map: Dict[ir.Expr, ir.Expr] = {}
    for idx, dx_sym in enumerate(sysir.dxdt_symbols):
        subs_map[dx_sym] = ir.sym(f"_cubie_codegen_dx_{idx}")
    for idx, obs_sym in enumerate(sysir.observable_symbols):
        subs_map[obs_sym] = ir.sym(
            f"_cubie_codegen_aux_{idx + 1}"
        )
    if state_is_increment:
        subs_map.update(_state_increment_subs(sysir, a_ij_expr))

    memo: dict = {}
    prefix_assigns = [
        (
            ir.xreplace(lhs, subs_map, memo),
            ir.xreplace(rhs, subs_map, memo),
        )
        for lhs, rhs in sysir.equations
    ]

    entry_exprs: Dict[Tuple[int, int], ir.Expr] = {}
    for i in range(n):
        for j in range(n):
            entry = jac[i][j]
            if ir.is_zero(entry):
                continue
            entry_exprs[(i, j)] = ir.xreplace(
                entry, subs_map, memo
            )
    return entry_exprs, prefix_assigns


def _cached_entry_exprs(
    sysir: SystemIR,
    jvp_equations: JVPEquations,
) -> Tuple[
    Dict[Tuple[int, int], ir.Expr],
    List[Tuple[ir.Expr, ir.Expr]],
]:
    """Return the graph's entry symbols over the cached-slot chain."""
    n = len(sysir.state_symbols)
    prefix_assigns = jvp_equations.cached_runtime_assignments()
    entry_exprs: Dict[Tuple[int, int], ir.Expr] = {}
    for i in range(n):
        for j in range(n):
            entry = jvp_equations.jacobian_entry(i, j)
            if ir.is_zero(entry):
                continue
            entry_exprs[(i, j)] = entry
    return entry_exprs, prefix_assigns


def _stacked_entry_exprs(
    sysir: SystemIR,
    jac: List[List[ir.Expr]],
    coeff_matrix: List[List[ir.Expr]],
    node_values: Tuple[ir.Expr, ...],
) -> Tuple[
    Dict[Tuple[int, int], ir.Expr],
    List[Tuple[ir.Expr, ir.Expr]],
]:
    """Return coupled-matrix entries ``a[bi][bj] * J(Y_bi)``."""
    n = len(sysir.state_symbols)
    stage_count = len(coeff_matrix)
    metadata_exprs, coeff_symbols, node_symbols = (
        build_stage_metadata(coeff_matrix, node_values)
    )
    prefix_assigns: List[Tuple[ir.Expr, ir.Expr]] = list(
        metadata_exprs
    )
    entry_exprs: Dict[Tuple[int, int], ir.Expr] = {}
    for bi in range(stage_count):
        subs_map = build_stage_substitutions(
            sysir,
            bi,
            coeff_symbols,
            node_symbols,
            coeff_matrix,
            state_vector_name="state",
        )
        memo: dict = {}
        prefix_assigns.extend(
            (
                ir.xreplace(lhs, subs_map, memo),
                ir.xreplace(rhs, subs_map, memo),
            )
            for lhs, rhs in sysir.equations
        )
        stage_entries: Dict[Tuple[int, int], ir.Expr] = {}
        for i in range(n):
            for j in range(n):
                entry = jac[i][j]
                if ir.is_zero(entry):
                    continue
                stage_entries[(i, j)] = ir.xreplace(
                    entry, subs_map, memo
                )
        for bj in range(stage_count):
            if ir.is_zero(coeff_matrix[bi][bj]):
                continue
            coeff_sym = coeff_symbols[bi][bj]
            for (i, j), value in stage_entries.items():
                entry_exprs[(bi * n + i, bj * n + j)] = ir.mul(
                    coeff_sym, value
                )
    return entry_exprs, prefix_assigns


def _coefficient_floats(
    stage_coefficients: Sequence[Sequence[Union[float, object]]],
) -> Tuple[Tuple[float, ...], ...]:
    """Return the tableau ``A`` matrix as float rows."""
    return tuple(
        tuple(float(sp.sympify(entry)) for entry in row)
        for row in stage_coefficients
    )


def _distinct_diagonals(
    coeff_floats: Tuple[Tuple[float, ...], ...],
) -> List[float]:
    """Return the distinct nonzero tableau diagonals in ascending order.

    Parameters
    ----------
    coeff_floats
        Tableau ``A`` matrix rows as floats.

    Returns
    -------
    list of float
        The distinct nonzero diagonal entries, or ``[1.0]`` when every
        diagonal entry is zero.
    """
    values: List[float] = []
    for idx, row in enumerate(coeff_floats):
        entry = row[idx] if idx < len(row) else 0.0
        if entry == 0.0:
            continue
        if entry not in values:
            values.append(entry)
    return sorted(values) if values else [1.0]


def _system_pattern_structure(
    sysir: SystemIR,
    jac: List[List[ir.Expr]],
    mass_diag: Tuple[bool, ...],
) -> Tuple[
    List[int],
    List[int],
    Set[Tuple[int, int]],
    Dict[Tuple[int, int], int],
    int,
    int,
]:
    """Return the pivot structure of the system's own pattern."""
    n = len(sysir.state_symbols)
    strong = _mass_strong_entries(mass_diag, n)
    pattern = {
        (i, j)
        for i in range(n)
        for j in range(n)
        if not ir.is_zero(jac[i][j])
    } | strong
    row_perm, col_perm, lu_pattern, flops = best_ordering(
        pattern, n, strong
    )
    slots = {
        entry: idx for idx, entry in enumerate(sorted(lu_pattern))
    }
    return (
        row_perm,
        col_perm,
        lu_pattern,
        slots,
        len(lu_pattern),
        flops,
    )


def _finalise_prepare_body(
    exprs: List[Tuple[ir.Expr, ir.Expr]],
    total_reals: int,
    sysir: SystemIR,
    operation_ordering: str,
    cse: bool,
) -> str:
    """Sort, prune, and print a block-preparation body."""
    exprs = list(exprs)
    if cse:
        exprs = cse_and_stack(
            exprs, operation_ordering=operation_ordering
        )
    else:
        exprs = topological_sort(
            exprs, operation_ordering=operation_ordering
        )
    outputs = [
        ir.arr("cached_aux", idx) for idx in range(total_reals)
    ]
    exprs = prune_unused(exprs, output_symbols=outputs)
    lines = print_cuda_multiple(
        exprs,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    return "\n".join("        " + ln for ln in lines)


def _prefactored_slot_plan(
    sysir: SystemIR,
    jac: List[List[ir.Expr]],
    coeff_floats: Tuple[Tuple[float, ...], ...],
    mass_diag: Tuple[bool, ...],
    beta: float,
    gamma: float,
    stacked: bool,
    row_perm: List[int],
    col_perm: List[int],
    lu_pattern: Set[Tuple[int, int]],
) -> Tuple[Dict[tuple, ir.Expr], Dict[tuple, int], int]:
    """Classify prefactored ``cached_aux`` slots.

    Cubie runs each block's elimination on folded IR values and assigns
    compact slot indices: structurally zero entries read as literal
    zero, duplicate entries alias the first slot storing their value,
    and remaining entries receive distinct slots. You must supply the
    permutations and ``L + U`` pattern returned by
    :func:`_system_pattern_structure` for the same system.

    Returns
    -------
    tuple
        Three-tuple of read expressions per entry key, stored-slot
        indices per kept key, and the compacted ``cached_aux`` length.
        Real keys have the form ``(block, a, b)``, and complex keys
        append ``"re"`` or ``"im"``.
    """
    entry_exprs, _ = _inline_entry_exprs(
        sysir, jac, state_is_increment=False
    )

    def permuted_entry(a: int, b: int) -> ir.Expr:
        return entry_exprs.get(
            (row_perm[a], col_perm[b]), ir.ZERO
        )

    h_sym = ir.sym("_cubie_codegen_h")
    beta_num = ir.num(beta)
    ordered: List[Tuple[tuple, ir.Expr]] = []

    if not stacked:
        for block, diag in enumerate(
            _distinct_diagonals(coeff_floats)
        ):
            scale = ir.mul(ir.num(gamma), h_sym, ir.num(diag))

            def w_lookup(a: int, b: int, _s=scale) -> ir.Expr:
                i, j = row_perm[a], col_perm[b]
                mass_term = (
                    beta_num
                    if (i == j and mass_diag[i])
                    else ir.ZERO
                )
                return ir.sub(
                    mass_term, ir.mul(_s, permuted_entry(a, b))
                )

            values = _real_factor_values(lu_pattern, w_lookup)
            for (a, b) in sorted(lu_pattern):
                ordered.append(
                    ((("d", block), a, b), values[(a, b)])
                )
    else:
        real_values, pair_values, _, _ = block_eigenstructure(
            coeff_floats
        )
        ghinv = ir.div(ir.ONE, ir.mul(ir.num(gamma), h_sym))
        for k, lam in enumerate(real_values):
            mu = ir.mul(beta_num, ir.num(lam), ghinv)

            def w_lookup(a: int, b: int, _mu=mu) -> ir.Expr:
                i, j = row_perm[a], col_perm[b]
                mass_term = (
                    _mu if (i == j and mass_diag[i]) else ir.ZERO
                )
                return ir.sub(mass_term, permuted_entry(a, b))

            values = _real_factor_values(lu_pattern, w_lookup)
            for (a, b) in sorted(lu_pattern):
                ordered.append(
                    ((("r", k), a, b), values[(a, b)])
                )
        for p, (alpha, beta_im) in enumerate(pair_values):
            mu_re = ir.mul(beta_num, ir.num(alpha), ghinv)
            mu_im = ir.mul(beta_num, ir.num(beta_im), ghinv)

            def w_pair(
                a: int, b: int, _re=mu_re, _im=mu_im
            ) -> Tuple[ir.Expr, ir.Expr]:
                i, j = row_perm[a], col_perm[b]
                if i == j and mass_diag[i]:
                    return (
                        ir.sub(_re, permuted_entry(a, b)),
                        _im,
                    )
                return (
                    ir.sub(ir.ZERO, permuted_entry(a, b)),
                    ir.ZERO,
                )

            values_c = _complex_factor_values(lu_pattern, w_pair)
            for (a, b) in sorted(lu_pattern):
                value_re, value_im = values_c[(a, b)]
                ordered.append(
                    ((("c", p), a, b, "re"), value_re)
                )
                ordered.append(
                    ((("c", p), a, b, "im"), value_im)
                )

    reads: Dict[tuple, ir.Expr] = {}
    kept: Dict[tuple, int] = {}
    canonical: Dict[ir.Expr, int] = {}
    next_index = 0
    for key, value in ordered:
        if ir.is_zero(value):
            reads[key] = ir.ZERO
            continue
        existing = canonical.get(value)
        if existing is not None:
            reads[key] = ir.arr("cached_aux", existing)
            continue
        canonical[value] = next_index
        kept[key] = next_index
        reads[key] = ir.arr("cached_aux", next_index)
        next_index += 1
    return reads, kept, next_index


def _finalise_solve_lines(
    exprs: List[Tuple[ir.Expr, ir.Expr]],
    width: int,
    sysir: SystemIR,
    operation_ordering: str,
    cse: bool = True,
) -> List[str]:
    """Sort, prune to ``x``, and print a substitution-solve body."""
    if cse:
        exprs = cse_and_stack(
            exprs, operation_ordering=operation_ordering
        )
    else:
        exprs = topological_sort(
            exprs, operation_ordering=operation_ordering
        )
    outputs = [ir.arr("x", i) for i in range(width)]
    exprs = prune_unused(exprs, output_symbols=outputs)
    return print_cuda_multiple(
        exprs,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )


def _prefactored_solve_source(
    sysir: SystemIR,
    jac: List[List[ir.Expr]],
    coeff_floats: Tuple[Tuple[float, ...], ...],
    mass_diag: Tuple[bool, ...],
    beta: float,
    gamma: float,
    func_name: str,
    operation_ordering: str,
    cse: bool = True,
) -> Tuple[str, int]:
    """Emit the per-diagonal prefactored substitution factory."""
    row_perm, col_perm, lu_pattern, slots, nnz, _ = (
        _system_pattern_structure(sysir, jac, mass_diag)
    )
    diagonals = _distinct_diagonals(coeff_floats)
    plan_reads, _, _ = _prefactored_slot_plan(
        sysir, jac, coeff_floats, mass_diag, beta, gamma,
        stacked=False, row_perm=row_perm, col_perm=col_perm,
        lu_pattern=lu_pattern,
    )

    branch_bodies: List[List[str]] = []
    for block, _diag in enumerate(diagonals):

        def read_ref(a: int, b: int, _blk=block) -> ir.Expr:
            return plan_reads[(("d", _blk), a, b)]

        exprs = _real_substitution_exprs(
            lu_pattern,
            col_perm,
            read_ref=read_ref,
            rhs_read=lambda a: ir.arr("rhs", row_perm[a]),
            out_write=lambda orig, value: (
                ir.arr("x", orig),
                value,
            ),
            name_prefix="_cubie_codegen_lu",
        )
        lines = _finalise_solve_lines(
            exprs, len(col_perm), sysir, operation_ordering,
            cse=cse,
        )
        branch_bodies.append(lines)

    # Bind only the diagonals the dispatch branches compare.
    preamble_lines = [
        f"    _cubie_codegen_lu_diag_{k} = precision({diag!r})\n"
        for k, diag in enumerate(diagonals[:-1])
    ]
    preamble = "".join(preamble_lines)

    if len(diagonals) == 1:
        body = "\n".join(
            "        " + ln for ln in branch_bodies[0]
        )
    else:
        chunks: List[str] = []
        for k in range(len(diagonals) - 1):
            keyword = "if" if k == 0 else "elif"
            chunks.append(
                f"        {keyword} _cubie_codegen_a_ij == "
                f"_cubie_codegen_lu_diag_{k}:"
            )
            chunks.extend(
                "            " + ln for ln in branch_bodies[k]
            )
        chunks.append("        else:")
        chunks.extend(
            "            " + ln for ln in branch_bodies[-1]
        )
        body = "\n".join(chunks)

    description = (
        "Substitutes rhs against the step-start factor of\n"
        "    beta*M - gamma*h*d_k*J(y_n) for the tableau diagonal\n"
        "    d_k selected by a_ij."
    )
    code = LU_SUBSTITUTE_TEMPLATE.format(
        func_name=func_name,
        description=description,
        preamble=preamble,
        body=body,
        lu_nnz=0,
    )
    return code, 0


def _transformed_solve_source(
    sysir: SystemIR,
    jac: List[List[ir.Expr]],
    coeff_floats: Tuple[Tuple[float, ...], ...],
    mass_diag: Tuple[bool, ...],
    beta: float,
    func_name: str,
    operation_ordering: str,
    gamma: float,
    cse: bool = True,
) -> Tuple[str, int]:
    """Emit the eigenvalue block-transform substitution factory."""
    n = len(sysir.state_symbols)
    stage_count = len(coeff_floats)
    row_perm, col_perm, lu_pattern, slots, nnz, _ = (
        _system_pattern_structure(sysir, jac, mass_diag)
    )
    plan_reads, _, _ = _prefactored_slot_plan(
        sysir, jac, coeff_floats, mass_diag, beta, gamma,
        stacked=True, row_perm=row_perm, col_perm=col_perm,
        lu_pattern=lu_pattern,
    )
    real_values, pair_values, transform, inverse_transform = (
        block_eigenstructure(coeff_floats)
    )
    n_real = len(real_values)
    lam = [
        [0.0] * stage_count for _ in range(stage_count)
    ]
    for k, value in enumerate(real_values):
        lam[k][k] = value
    for p, (alpha, beta_im) in enumerate(pair_values):
        row = n_real + 2 * p
        lam[row][row] = alpha
        lam[row][row + 1] = beta_im
        lam[row + 1][row] = -beta_im
        lam[row + 1][row + 1] = alpha
    # Plain-Python product keeps the baked literals machine-independent.
    lam_inv_t = [
        [
            sum(
                lam[row][k] * inverse_transform[k][col]
                for k in range(stage_count)
            )
            for col in range(stage_count)
        ]
        for row in range(stage_count)
    ]

    h_sym = ir.sym("_cubie_codegen_h")
    ghinv = ir.sym("_cubie_codegen_lu_ghinv")
    exprs: List[Tuple[ir.Expr, ir.Expr]] = [
        (ghinv, ir.div(ir.ONE, ir.mul(ir.num(gamma), h_sym)))
    ]

    # Transformed right-hand side: b' = (L T^-1 (x) I) b / (gamma*h).
    def bp_sym(row: int, comp: int) -> ir.Expr:
        return ir.sym(f"_cubie_codegen_lu_bp_{row}_{comp}")

    for row in range(stage_count):
        for comp in range(n):
            terms = [
                ir.mul(
                    ir.num(float(lam_inv_t[row][j])),
                    ir.arr("rhs", j * n + comp),
                )
                for j in range(stage_count)
                if lam_inv_t[row][j] != 0.0
            ]
            combo = ir.add(*terms) if terms else ir.ZERO
            exprs.append((bp_sym(row, comp), ir.mul(ghinv, combo)))

    def xp_sym(row: int, comp: int) -> ir.Expr:
        return ir.sym(f"_cubie_codegen_lu_xp_{row}_{comp}")

    # Real blocks.
    for k in range(n_real):

        def read_ref(a: int, b: int, _blk=k) -> ir.Expr:
            return plan_reads[(("r", _blk), a, b)]

        exprs.extend(
            _real_substitution_exprs(
                lu_pattern,
                col_perm,
                read_ref=read_ref,
                rhs_read=lambda a, _row=k: bp_sym(
                    _row, row_perm[a]
                ),
                out_write=lambda orig, value, _row=k: (
                    xp_sym(_row, orig),
                    value,
                ),
                name_prefix=f"_cubie_codegen_lu_r{k}",
            )
        )

    # Pair solve: (mu*M - J0) z = b'1 - i*b'2; x' rows are Re z, -Im z.
    for p in range(len(pair_values)):
        row_a = n_real + 2 * p
        row_b = row_a + 1

        def read_pair(
            a: int, b: int, _blk=p
        ) -> Tuple[ir.Expr, ir.Expr]:
            return (
                plan_reads[(("c", _blk), a, b, "re")],
                plan_reads[(("c", _blk), a, b, "im")],
            )

        def rhs_read(
            a: int, _ra=row_a, _rb=row_b
        ) -> Tuple[ir.Expr, ir.Expr]:
            return (
                bp_sym(_ra, row_perm[a]),
                ir.mul(ir.num(-1), bp_sym(_rb, row_perm[a])),
            )

        def out_write(
            orig: int,
            re_val: ir.Expr,
            im_val: ir.Expr,
            _ra=row_a,
            _rb=row_b,
        ) -> List[Tuple[ir.Expr, ir.Expr]]:
            return [
                (xp_sym(_ra, orig), re_val),
                (
                    xp_sym(_rb, orig),
                    ir.mul(ir.num(-1), im_val),
                ),
            ]

        exprs.extend(
            _complex_substitution_exprs(
                lu_pattern,
                col_perm,
                read_pair=read_pair,
                rhs_read=rhs_read,
                out_write=out_write,
                name_prefix=f"_cubie_codegen_lu_c{p}",
            )
        )

    # Inverse transform: x = (T (x) I) x'.
    transform_rows = transform
    for j in range(stage_count):
        for comp in range(n):
            terms = [
                ir.mul(
                    ir.num(float(transform_rows[j][k])),
                    xp_sym(k, comp),
                )
                for k in range(stage_count)
                if transform_rows[j][k] != 0.0
            ]
            combo = ir.add(*terms) if terms else ir.ZERO
            exprs.append((ir.arr("x", j * n + comp), combo))

    lines = _finalise_solve_lines(
        exprs, stage_count * n, sysir, operation_ordering, cse=cse
    )
    body = "\n".join("        " + ln for ln in lines)
    description = (
        "Solves the coupled frozen-Jacobian FIRK system through the\n"
        "    real block-diagonalising transform of inv(A): transform\n"
        "    the rhs, substitute against each eigenvalue block's\n"
        "    step-start factor, transform back."
    )
    code = LU_SUBSTITUTE_TEMPLATE.format(
        func_name=func_name,
        description=description,
        preamble="",
        body=body,
        lu_nnz=0,
    )
    return code, 0


def generate_lu_solve_code(
    equations: ParsedEquations,
    layout: SystemLayout,
    variant: HelperVariant = HelperVariant.PLAIN,
    M: Optional[Union[Iterable, object]] = None,
    stage_coefficients: Optional[
        Sequence[Sequence[Union[float, object]]]
    ] = None,
    stage_nodes: Optional[Sequence[Union[float, object]]] = None,
    func_name: str = "lu_solve_factory",
    cse: bool = True,
    jvp_equations: Optional[JVPEquations] = None,
    operation_ordering: str = operation_ordering_default(),
    beta: float = 1.0,
    gamma: float = 1.0,
    a_ij: Optional[float] = None,
    jacobian: Optional[List[List[ir.Expr]]] = None,
) -> Tuple[str, int]:
    """Generate the direct sparse LU solve CUDA factory for one variant.

    For ``PLAIN``, cubie evaluates ``J`` at
    ``base_state + a_ij * state``. For ``AT_STATE``, cubie evaluates
    ``J`` at ``state`` and uses ``a_ij`` only to scale the matrix. For
    ``CACHED``, cubie evaluates at ``state`` using auxiliaries from
    ``cached_aux``. For ``STACKED_STAGES``, cubie factorises the
    coupled ``s * n`` FIRK matrix with the Butcher tableau baked in.
    For ``PREFACTORED``, cubie substitutes against step-start
    per-diagonal factors. For ``PREFACTORED_STACKED``, cubie runs the
    eigenvalue block-transform solve against step-start block factors.

    Parameters
    ----------
    equations
        Parsed ODE equations.
    layout
        Buffer layout mapping each symbol to its device array slot.
    variant
        Helper variant selecting the evaluation point, caching mode,
        and factorisation or substitution strategy.
    M
        Optional 0/1 diagonal mass matrix. When you omit ``M``, cubie
        treats the mass matrix as the identity.
    stage_coefficients
        Butcher tableau ``A`` matrix for ``STACKED_STAGES``,
        ``PREFACTORED``, and ``PREFACTORED_STACKED`` variants.
    stage_nodes
        Butcher tableau ``c`` vector for ``STACKED_STAGES``,
        ``PREFACTORED``, and ``PREFACTORED_STACKED`` variants.
    func_name
        Name of the generated factory function.
    cse
        Whether cubie applies common-subexpression elimination before
        printing.
    jvp_equations
        Optional prebuilt JVP equations for the ``CACHED`` variant.
        When you omit this argument, cubie differentiates ``equations``
        on demand.
    operation_ordering
        Statement-ordering policy passed to the assignment scheduler.
    beta
        Mass-matrix shift scaling, folded in as a numeric literal.
    gamma
        Jacobian-term weight, folded in as a numeric literal.
    a_ij
        Optional stage diagonal folded in as a numeric literal. When
        ``None``, cubie reads ``a_ij`` as a runtime device argument.
    jacobian
        Optional prebuilt Jacobian of ``equations`` as IR rows. When
        you omit this argument, cubie differentiates ``equations`` on
        demand.

    Returns
    -------
    tuple of (str, int)
        Generated factory source and the factor buffer length
        (``0`` for substitution-only prefactored variants).

    Raises
    ------
    ValueError
        If the matrix pattern is structurally singular, or if a
        ``PREFACTORED_STACKED`` tableau does not admit a real block
        eigenstructure.
    """
    event = f"codegen_lu_solve_{variant.value}"
    default_timelogger.start_event(event)

    sysir = system_ir(equations, layout)
    n = len(sysir.state_symbols)
    mass_diag = mass_diagonal_flags(M, n)
    jac = _resolve_jacobian(
        equations, layout, jacobian, operation_ordering
    )
    if variant.takes_stage_data:
        coeff_matrix, node_values, stage_count = prepare_stage_data(
            stage_coefficients, stage_nodes
        )
    if variant is HelperVariant.PREFACTORED:
        code, lu_nnz = _prefactored_solve_source(
            sysir,
            jac,
            _coefficient_floats(stage_coefficients),
            mass_diag,
            beta,
            gamma,
            func_name,
            operation_ordering,
            cse=cse,
        )
        default_timelogger.stop_event(event)
        return code, lu_nnz
    if variant is HelperVariant.PREFACTORED_STACKED:
        code, lu_nnz = _transformed_solve_source(
            sysir,
            jac,
            _coefficient_floats(stage_coefficients),
            mass_diag,
            beta,
            func_name,
            operation_ordering,
            gamma=gamma,
            cse=cse,
        )
        default_timelogger.stop_event(event)
        return code, lu_nnz

    a_ij_expr = ir.num(a_ij) if a_ij is not None else None
    width = n
    jac_scale_exprs = None
    if variant.stacked_stages:
        entry_exprs, prefix_assigns = _stacked_entry_exprs(
            sysir, jac, coeff_matrix, node_values
        )
        width = stage_count * n
        mass_diag = mass_diag * stage_count
        jac_scale_exprs = (
            ir.num(gamma),
            ir.sym("_cubie_codegen_h"),
        )
        eval_point = (
            "each stage's base_state + sum(a_ik * state_k) with the "
            "tableau baked in (a_ij unused)"
        )
    elif variant.cached:
        jvp_equations = _resolve_jvp(
            equations,
            layout,
            cse,
            jvp_equations,
            operation_ordering,
        )
        entry_exprs, prefix_assigns = _cached_entry_exprs(
            sysir, jvp_equations
        )
        eval_point = "state, auxiliaries from cached_aux"
    else:
        entry_exprs, prefix_assigns = _inline_entry_exprs(
            sysir,
            jac,
            variant is HelperVariant.PLAIN,
            a_ij_expr=a_ij_expr,
        )
        eval_point = (
            "base_state + a_ij * state"
            if variant is HelperVariant.PLAIN
            else "state"
        )
        if a_ij is not None:
            eval_point += f" with a_ij baked in as {a_ij!r}"
    if a_ij_expr is not None and jac_scale_exprs is None:
        jac_scale_exprs = (
            ir.num(gamma),
            a_ij_expr,
            ir.sym("_cubie_codegen_h"),
        )
    body, lu_nnz = _lu_body_from_entries(
        sysir=sysir,
        entry_exprs=entry_exprs,
        mass_diag=mass_diag,
        prefix_assigns=prefix_assigns,
        operation_ordering=operation_ordering,
        beta=beta,
        gamma=gamma,
        cse=cse,
        width=width,
        jac_scale_exprs=jac_scale_exprs,
    )
    code = LU_SOLVE_TEMPLATE.format(
        func_name=func_name,
        body=body,
        lu_nnz=lu_nnz,
        eval_point=eval_point,
    )
    default_timelogger.stop_event(event)
    return code, lu_nnz


def generate_init_lu_solve_code(
    equations: ParsedEquations,
    layout: SystemLayout,
    M: Optional[Union[Iterable, object]] = None,
    func_name: str = "init_lu_solve_factory",
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
    jacobian: Optional[List[List[ir.Expr]]] = None,
) -> Tuple[str, int]:
    """Generate the consistent-initialisation direct LU solve factory.

    Cubie builds a matrix with identity rows for differential
    (mass-1) states and ``-J`` rows for algebraic (mass-0) states,
    evaluated at ``base_state + state``.

    Parameters
    ----------
    equations
        Parsed ODE equations.
    layout
        Buffer layout mapping each symbol to its device array slot.
    M
        Optional 0/1 diagonal mass matrix. When you omit ``M``, cubie
        treats the mass matrix as the identity.
    func_name
        Name of the generated factory function.
    cse
        Whether cubie applies common-subexpression elimination before
        printing.
    operation_ordering
        Statement-ordering policy passed to the assignment scheduler.
    jacobian
        Optional prebuilt Jacobian of ``equations`` as IR rows. When
        you omit this argument, cubie differentiates ``equations`` on
        demand.

    Returns
    -------
    tuple of (str, int)
        Generated factory source and the factor buffer length.

    Raises
    ------
    ValueError
        If the initialisation matrix pattern is structurally singular.
    """
    default_timelogger.start_event("codegen_init_lu_solve")

    sysir = system_ir(equations, layout)
    n = len(sysir.state_symbols)
    mass_diag = mass_diagonal_flags(M, n)
    jac = _resolve_jacobian(
        equations, layout, jacobian, operation_ordering
    )
    entry_exprs, prefix_assigns = _inline_entry_exprs(
        sysir,
        jac,
        True,
        a_ij_expr=ir.num(1.0),
    )
    # Identity-mass rows keep only their beta diagonal.
    entry_exprs = {
        (i, j): expr
        for (i, j), expr in entry_exprs.items()
        if not mass_diag[i]
    }
    body, lu_nnz = _lu_body_from_entries(
        sysir=sysir,
        entry_exprs=entry_exprs,
        mass_diag=mass_diag,
        prefix_assigns=prefix_assigns,
        operation_ordering=operation_ordering,
        beta=1.0,
        gamma=1.0,
        cse=cse,
        jac_scale_exprs=(ir.num(1.0),),
    )
    code = LU_SOLVE_TEMPLATE.format(
        func_name=func_name,
        body=body,
        lu_nnz=lu_nnz,
        eval_point=(
            "base_state + state (consistent-initialisation matrix; "
            "h and a_ij unused)"
        ),
    )
    default_timelogger.stop_event("codegen_init_lu_solve")
    return code, lu_nnz


def generate_lu_prepare_blocks_code(
    equations: ParsedEquations,
    layout: SystemLayout,
    variant: HelperVariant = HelperVariant.PREFACTORED,
    M: Optional[Union[Iterable, object]] = None,
    stage_coefficients: Optional[
        Sequence[Sequence[Union[float, object]]]
    ] = None,
    stage_nodes: Optional[Sequence[Union[float, object]]] = None,
    func_name: str = "lu_prepare_blocks_factory",
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
    beta: float = 1.0,
    gamma: float = 1.0,
    jacobian: Optional[List[List[ir.Expr]]] = None,
) -> Tuple[str, int]:
    """Generate the step-start LU block factorisation CUDA factory.

    For ``PREFACTORED``, cubie factorises
    ``beta*M - gamma*h*d_k*J(state)`` for each distinct nonzero tableau
    diagonal ``d_k`` and stores the compacted entries in
    ``cached_aux``. When every tableau diagonal is zero (as in a
    Rosenbrock-W tableau), cubie factorises one block with ``d_k = 1``.
    For ``PREFACTORED_STACKED``, cubie factorises the block transform's
    eigenvalue blocks ``(beta*lambda/(gamma*h))*M - J(state)``, storing
    real blocks first and then one complex block per conjugate pair
    with interleaved real and imaginary entries. Cubie folds ``beta``
    and ``gamma`` in as numeric literals.

    Parameters
    ----------
    equations
        Parsed ODE equations.
    layout
        Buffer layout mapping each symbol to its device array slot.
    variant
        Helper variant (``PREFACTORED`` or ``PREFACTORED_STACKED``).
    M
        Optional 0/1 diagonal mass matrix. When you omit ``M``, cubie
        treats the mass matrix as the identity.
    stage_coefficients
        Butcher tableau ``A`` matrix used to extract distinct diagonals
        or the block eigenstructure of ``inv(A)``.
    stage_nodes
        Optional Butcher tableau ``c`` vector (unused during block
        preparation, accepted for interface uniformity).
    func_name
        Name of the generated factory function.
    cse
        Whether cubie applies common-subexpression elimination before
        printing.
    operation_ordering
        Statement-ordering policy passed to the assignment scheduler.
    beta
        Mass-matrix shift scaling, folded in as a numeric literal.
    gamma
        Jacobian-term weight, folded in as a numeric literal.
    jacobian
        Optional prebuilt Jacobian of ``equations`` as IR rows. When
        you omit this argument, cubie differentiates ``equations`` on
        demand.

    Returns
    -------
    tuple of (str, int)
        Generated factory source and the compacted ``cached_aux``
        length in real numbers.

    Raises
    ------
    ValueError
        If the matrix pattern is structurally singular, or if a
        ``PREFACTORED_STACKED`` tableau does not admit a real block
        eigenstructure.
    """
    event = f"codegen_lu_prepare_blocks_{variant.value}"
    default_timelogger.start_event(event)

    sysir = system_ir(equations, layout)
    n = len(sysir.state_symbols)
    mass_diag = mass_diagonal_flags(M, n)
    jac = _resolve_jacobian(
        equations, layout, jacobian, operation_ordering
    )
    row_perm, col_perm, lu_pattern, slots, nnz, _ = (
        _system_pattern_structure(sysir, jac, mass_diag)
    )
    coeff_floats = _coefficient_floats(stage_coefficients)
    plan_reads, plan_kept, total_reals = _prefactored_slot_plan(
        sysir,
        jac,
        coeff_floats,
        mass_diag,
        beta,
        gamma,
        stacked=variant is HelperVariant.PREFACTORED_STACKED,
        row_perm=row_perm,
        col_perm=col_perm,
        lu_pattern=lu_pattern,
    )
    entry_exprs, prefix_assigns = _inline_entry_exprs(
        sysir, jac, state_is_increment=False
    )
    pattern_positions = sorted(
        {
            (a, b)
            for (a, b) in lu_pattern
            if (row_perm[a], col_perm[b]) in entry_exprs
            or (
                row_perm[a] == col_perm[b]
                and mass_diag[row_perm[a]]
            )
        }
    )

    def permuted_entry(a: int, b: int) -> ir.Expr:
        return entry_exprs.get(
            (row_perm[a], col_perm[b]), ir.ZERO
        )

    beta_num = ir.num(beta)
    h_sym = ir.sym("_cubie_codegen_h")

    exprs: List[Tuple[ir.Expr, ir.Expr]] = list(prefix_assigns)

    if variant is HelperVariant.PREFACTORED:
        diagonals = _distinct_diagonals(coeff_floats)
        for block, diag in enumerate(diagonals):
            scale = ir.sym(f"_cubie_codegen_lu_b{block}_scale")
            exprs.append(
                (
                    scale,
                    ir.mul(ir.num(gamma), h_sym, ir.num(diag)),
                )
            )
            w_syms: Dict[Tuple[int, int], ir.Expr] = {}
            for (a, b) in pattern_positions:
                i, j = row_perm[a], col_perm[b]
                mass_term = (
                    beta_num
                    if (i == j and mass_diag[i])
                    else ir.ZERO
                )
                value = ir.sub(
                    mass_term,
                    ir.mul(scale, permuted_entry(a, b)),
                )
                w_sym = ir.sym(
                    f"_cubie_codegen_lu_b{block}_w_{a}_{b}"
                )
                w_syms[(a, b)] = w_sym
                exprs.append((w_sym, value))

            def factor_read(
                a: int, b: int, _blk=block
            ) -> ir.Expr:
                return plan_reads[(("d", _blk), a, b)]

            def factor_write(
                a: int, b: int, _blk=block
            ) -> ir.Expr:
                index = plan_kept.get((("d", _blk), a, b))
                if index is None:
                    return ir.sym(
                        f"_cubie_codegen_lu_b{_blk}"
                        f"_drop_{a}_{b}"
                    )
                return ir.arr("cached_aux", index)

            block_exprs = _real_factor_exprs(
                lu_pattern,
                w_lookup=lambda a, b, _w=w_syms: _w.get(
                    (a, b), ir.ZERO
                ),
                write_ref=factor_write,
                read_ref=factor_read,
                name_prefix=f"_cubie_codegen_lu_b{block}",
            )
            exprs.extend(block_exprs)
        description = (
            "Factorises beta*M - gamma*h*d_k*J(state) for each distinct\n"
            "    nonzero tableau diagonal d_k, or beta*M - gamma*h*J(state)\n"
            "    as one block when the tableau diagonal is all zero."
        )
    else:
        real_values, pair_values, _, _ = block_eigenstructure(
            coeff_floats
        )
        ghinv = ir.sym("_cubie_codegen_lu_ghinv")
        exprs.append(
            (ghinv, ir.div(ir.ONE, ir.mul(ir.num(gamma), h_sym)))
        )
        for k, value in enumerate(real_values):
            mu = ir.sym(f"_cubie_codegen_lu_b{k}_mu")
            exprs.append(
                (
                    mu,
                    ir.mul(beta_num, ir.num(value), ghinv),
                )
            )
            w_syms = {}
            for (a, b) in pattern_positions:
                i, j = row_perm[a], col_perm[b]
                mass_term = (
                    mu if (i == j and mass_diag[i]) else ir.ZERO
                )
                value_expr = ir.sub(
                    mass_term, permuted_entry(a, b)
                )
                w_sym = ir.sym(
                    f"_cubie_codegen_lu_b{k}_w_{a}_{b}"
                )
                w_syms[(a, b)] = w_sym
                exprs.append((w_sym, value_expr))

            def factor_read(
                a: int, b: int, _blk=k
            ) -> ir.Expr:
                return plan_reads[(("r", _blk), a, b)]

            def factor_write(
                a: int, b: int, _blk=k
            ) -> ir.Expr:
                index = plan_kept.get((("r", _blk), a, b))
                if index is None:
                    return ir.sym(
                        f"_cubie_codegen_lu_b{_blk}"
                        f"_drop_{a}_{b}"
                    )
                return ir.arr("cached_aux", index)

            block_exprs = _real_factor_exprs(
                lu_pattern,
                w_lookup=lambda a, b, _w=w_syms: _w.get(
                    (a, b), ir.ZERO
                ),
                write_ref=factor_write,
                read_ref=factor_read,
                name_prefix=f"_cubie_codegen_lu_b{k}",
            )
            exprs.extend(block_exprs)
        for p, (alpha, beta_im) in enumerate(pair_values):
            mu_re = ir.sym(f"_cubie_codegen_lu_p{p}_mu_re")
            mu_im = ir.sym(f"_cubie_codegen_lu_p{p}_mu_im")
            exprs.append(
                (
                    mu_re,
                    ir.mul(beta_num, ir.num(alpha), ghinv),
                )
            )
            exprs.append(
                (
                    mu_im,
                    ir.mul(beta_num, ir.num(beta_im), ghinv),
                )
            )
            w_pairs: Dict[
                Tuple[int, int], Tuple[ir.Expr, ir.Expr]
            ] = {}
            for (a, b) in pattern_positions:
                i, j = row_perm[a], col_perm[b]
                if i == j and mass_diag[i]:
                    value_re = ir.sub(mu_re, permuted_entry(a, b))
                    value_im = mu_im
                else:
                    value_re = ir.sub(
                        ir.ZERO, permuted_entry(a, b)
                    )
                    value_im = ir.ZERO
                sym_re = ir.sym(
                    f"_cubie_codegen_lu_p{p}_w_{a}_{b}_re"
                )
                sym_im = ir.sym(
                    f"_cubie_codegen_lu_p{p}_w_{a}_{b}_im"
                )
                w_pairs[(a, b)] = (sym_re, sym_im)
                exprs.append((sym_re, value_re))
                exprs.append((sym_im, value_im))

            def pair_read(
                a: int, b: int, _blk=p
            ) -> Tuple[ir.Expr, ir.Expr]:
                return (
                    plan_reads[(("c", _blk), a, b, "re")],
                    plan_reads[(("c", _blk), a, b, "im")],
                )

            def pair_write(
                a: int, b: int, _blk=p
            ) -> Tuple[ir.Expr, ir.Expr]:
                lvalues = []
                for comp in ("re", "im"):
                    index = plan_kept.get(
                        (("c", _blk), a, b, comp)
                    )
                    if index is None:
                        lvalues.append(
                            ir.sym(
                                f"_cubie_codegen_lu_p{_blk}"
                                f"_drop_{a}_{b}_{comp}"
                            )
                        )
                    else:
                        lvalues.append(
                            ir.arr("cached_aux", index)
                        )
                return (lvalues[0], lvalues[1])

            block_exprs = _complex_factor_exprs(
                lu_pattern,
                w_lookup=lambda a, b, _w=w_pairs: _w.get(
                    (a, b), (ir.ZERO, ir.ZERO)
                ),
                write_pair=pair_write,
                read_pair=pair_read,
                name_prefix=f"_cubie_codegen_lu_p{p}",
            )
            exprs.extend(block_exprs)
        description = (
            "Factorises the block transform's eigenvalue blocks\n"
            "    (beta*lambda/(gamma*h))*M - J(state): real blocks\n"
            "    first, then interleaved re/im complex pair blocks."
        )

    body = _finalise_prepare_body(
        exprs,
        total_reals,
        sysir,
        operation_ordering,
        cse,
    )
    code = LU_PREPARE_TEMPLATE.format(
        func_name=func_name,
        description=description,
        body=body,
        aux_count=total_reals,
    )
    default_timelogger.stop_event(event)
    return code, total_reals


def generate_lu_smoothing_solve_code(
    equations: ParsedEquations,
    layout: SystemLayout,
    M: Optional[Union[Iterable, object]] = None,
    stage_coefficients: Optional[
        Sequence[Sequence[Union[float, object]]]
    ] = None,
    stage_nodes: Optional[Sequence[Union[float, object]]] = None,
    func_name: str = "lu_smoothing_solve_factory",
    operation_ordering: str = operation_ordering_default(),
    beta: float = 1.0,
    gamma: float = 1.0,
    jacobian: Optional[List[List[ir.Expr]]] = None,
) -> Tuple[str, int]:
    """Generate the smoothing LU solve sharing the real eigenblock.

    Cubie solves ``(beta*M - gamma*g*h*J(y_n)) x = rhs`` with
    ``g = 1/lambda_real`` by scaling ``rhs`` by
    ``lambda_real / (gamma * h)`` and substituting against the real
    eigenvalue block factor stored first in ``cached_aux`` by
    :func:`generate_lu_prepare_blocks_code`. Cubie folds ``beta`` and
    ``gamma`` in as numeric literals.

    Parameters
    ----------
    equations
        Parsed ODE equations.
    layout
        Buffer layout mapping each symbol to its device array slot.
    M
        Optional 0/1 diagonal mass matrix. When you omit ``M``, cubie
        treats the mass matrix as the identity.
    stage_coefficients
        Butcher tableau ``A`` matrix whose inverse has exactly one real
        eigenvalue.
    stage_nodes
        Optional Butcher tableau ``c`` vector (unused during smoothing,
        accepted for interface uniformity).
    func_name
        Name of the generated factory function.
    operation_ordering
        Statement-ordering policy passed to the assignment scheduler.
    beta
        Mass-matrix shift scaling, folded in as a numeric literal.
    gamma
        Jacobian-term weight, folded in as a numeric literal.
    jacobian
        Optional prebuilt Jacobian of ``equations`` as IR rows. When
        you omit this argument, cubie differentiates ``equations`` on
        demand.

    Returns
    -------
    tuple of (str, int)
        Generated factory source and ``0`` (no separate factor scratch
        buffer is needed).

    Raises
    ------
    ValueError
        If the matrix pattern is structurally singular, or if
        ``inv(A)`` does not have exactly one real eigenvalue.
    """
    default_timelogger.start_event("codegen_lu_smoothing_solve")

    sysir = system_ir(equations, layout)
    n = len(sysir.state_symbols)
    mass_diag = mass_diagonal_flags(M, n)
    jac = _resolve_jacobian(
        equations, layout, jacobian, operation_ordering
    )
    row_perm, col_perm, lu_pattern, slots, nnz, _ = (
        _system_pattern_structure(sysir, jac, mass_diag)
    )
    coeff_floats = _coefficient_floats(stage_coefficients)
    plan_reads, _, _ = _prefactored_slot_plan(
        sysir, jac, coeff_floats, mass_diag, beta, gamma,
        stacked=True, row_perm=row_perm, col_perm=col_perm,
        lu_pattern=lu_pattern,
    )
    real_values, _, _, _ = block_eigenstructure(coeff_floats)
    if len(real_values) != 1:
        raise ValueError(
            "The smoothing solve requires exactly one real "
            f"eigenvalue of inv(A); found {len(real_values)}."
        )
    lam_real = real_values[0]

    h_sym = ir.sym("_cubie_codegen_h")
    scale = ir.sym("_cubie_codegen_lu_scale")
    exprs: List[Tuple[ir.Expr, ir.Expr]] = [
        (
            scale,
            ir.div(
                ir.num(lam_real), ir.mul(ir.num(gamma), h_sym)
            ),
        )
    ]

    def read_ref(a: int, b: int) -> ir.Expr:
        return plan_reads[(("r", 0), a, b)]

    exprs.extend(
        _real_substitution_exprs(
            lu_pattern,
            col_perm,
            read_ref=read_ref,
            rhs_read=lambda a: ir.mul(
                scale, ir.arr("rhs", row_perm[a])
            ),
            out_write=lambda orig, value: (
                ir.arr("x", orig),
                value,
            ),
            name_prefix="_cubie_codegen_lu",
        )
    )
    lines = _finalise_solve_lines(
        exprs, len(col_perm), sysir, operation_ordering
    )
    body = "\n".join("        " + ln for ln in lines)
    description = (
        "Solves (beta*M - gamma*g*h*J(y_n)) x = rhs with\n"
        "    g = 1/lambda_real against the real eigenvalue block's\n"
        "    step-start factor."
    )
    code = LU_SUBSTITUTE_TEMPLATE.format(
        func_name=func_name,
        description=description,
        preamble="",
        body=body,
        lu_nnz=0,
    )
    default_timelogger.stop_event("codegen_lu_smoothing_solve")
    return code, 0


__all__ = [
    "generate_lu_solve_code",
    "generate_init_lu_solve_code",
    "generate_lu_prepare_blocks_code",
    "generate_lu_smoothing_solve_code",
]
