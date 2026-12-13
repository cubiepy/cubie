"""Emit CUDA factory code for nonlinear stage residual functions.

Published Functions
-------------------
:func:`generate_residual_code`
    Emit ``beta * M * u - gamma * h * f(t, base_state + a_ij * u)`` as
    a single-stage or flattened multi-stage factory.

:func:`generate_init_residual_code`
    Emit the consistent-initialisation residual factory for DAEs.

:func:`build_stage_substitutions`
    Build the per-stage IR substitution map used by multi-stage FIRK
    generators.

See Also
--------
:mod:`cubie.odesystems.symbolic.codegen.linear_operators`
    Companion linear operator code generators.
:mod:`cubie.odesystems.symbolic.codegen.preconditioners`
    Companion preconditioner code generators.
"""

from typing import Iterable, List, Optional, Sequence, Tuple, Union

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
from cubie._env import operation_ordering_default
from cubie.odesystems.symbolic.parsing import (
    ParsedEquations,
)
from cubie.odesystems.layout import SystemLayout
from cubie.time_logger import default_timelogger

from cubie.odesystems.symbolic.codegen._stage_utils import (
    build_stage_metadata,
    prepare_stage_data,
)
from cubie.odesystems.symbolic.codegen._matrix_utils import mass_diagonal_flags

# Register timing events for codegen functions
# Module-level registration required since codegen functions return code
# strings rather than cacheable objects that could auto-register
for _variant in HelperVariant:
    default_timelogger.register_event(
        f"codegen_residual_{_variant.value}",
        "codegen",
        f"Codegen time for the {_variant.value} residual",
    )
default_timelogger.register_event(
    "codegen_init_residual", "codegen",
    "Codegen time for generate_init_residual_code")

RESIDUAL_TEMPLATE = (
    "\n"
    "# AUTO-GENERATED NONLINEAR RESIDUAL FACTORY\n"
    "def {func_name}(precision, lineinfo=None):\n"
    '    """Auto-generated nonlinear residual for implicit updates.\n'
    "    Computes beta * M * u - gamma * h * f(t, base_state + a_ij * u)\n"
    "    with beta and gamma baked in as numeric literals.\n"
    '    """\n'
    "    @cuda.jit(\n"
    "        device=True,\n"
    "        inline=True,\n"
    "        **get_jit_kwargs(lineinfo))\n"
    "    def residual(\n"
    "        u, parameters, drivers, t,\n"
    "        _cubie_codegen_h, _cubie_codegen_a_ij, base_state, out,\n"
    "    ):\n"
    "{body}\n"
    "    return residual\n"
    "# Buffer sizes read by the helper registry\n"
    "{func_name}.aux_count = None\n"
    "{func_name}.lu_nnz = None\n"
)


def _residual_row_expr(
    mv: ir.Expr,
    dx_sym: ir.Expr,
    beta: float,
    gamma: float,
) -> ir.Expr:
    """Return ``beta*M*u - gamma*h*dx`` for one residual row."""
    return ir.sub(
        ir.mul(ir.num(beta), mv),
        ir.mul(
            ir.num(gamma),
            ir.sym("_cubie_codegen_h"),
            dx_sym,
        ),
    )


def _sorted_pruned_lines(
    eval_exprs: List[Tuple[ir.Expr, ir.Expr]],
    sysir: SystemIR,
    cse: bool,
    operation_ordering: str,
) -> str:
    """Sort, prune, and print the assembled residual body."""
    if cse:
        eval_exprs = cse_and_stack(
            eval_exprs,
            operation_ordering=operation_ordering,
        )
    else:
        eval_exprs = topological_sort(
            eval_exprs,
            operation_ordering=operation_ordering,
        )
    eval_exprs = prune_unused(eval_exprs, output_name="out")

    lines = print_cuda_multiple(
        eval_exprs,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    assert lines, "internal error: codegen produced an empty body"
    return "\n".join("        " + ln for ln in lines)


def _build_residual_lines(
    sysir: SystemIR,
    mass_diag: Tuple[bool, ...],
    beta: float,
    gamma: float,
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
    a_ij: Optional[float] = None,
) -> str:
    """Construct CUDA code lines for the stage-increment residual.

    When a mass-diagonal entry is zero, cubie omits the ``beta * u[i]``
    term for that row.
    """

    n = len(sysir.state_symbols)
    if a_ij is None:
        aij_sym = ir.sym("_cubie_codegen_a_ij")
    else:
        aij_sym = ir.num(a_ij)

    # dx/observable outputs become stage locals; states evaluate at
    # base_state + a_ij * u. Domains and images are disjoint, so one
    # simultaneous substitution covers all of it. Internal locals use
    # the reserved _cubie_codegen_ namespace so they can never merge
    # with a same-named user symbol in the hash-consed IR.
    subs_map = {}
    for i, dx_sym in enumerate(sysir.dxdt_symbols):
        subs_map[dx_sym] = ir.sym(f"_cubie_codegen_dx_{i}")
    for position, obs_sym in enumerate(sysir.observable_symbols):
        subs_map[obs_sym] = ir.sym(
            f"_cubie_codegen_aux_{position + 1}"
        )
    for i, state_sym in enumerate(sysir.state_symbols):
        subs_map[state_sym] = ir.add(
            ir.arr("base_state", i),
            ir.mul(aij_sym, ir.arr("u", i)),
        )

    memo: dict = {}
    eval_exprs: List[Tuple[ir.Expr, ir.Expr]] = [
        (
            ir.xreplace(lhs, subs_map, memo),
            ir.xreplace(rhs, subs_map, memo),
        )
        for lhs, rhs in sysir.equations
    ]

    for i in range(n):
        mv = ir.arr("u", i) if mass_diag[i] else ir.ZERO
        dx_sym = ir.sym(f"_cubie_codegen_dx_{i}")
        eval_exprs.append(
            (
                ir.arr("out", i),
                _residual_row_expr(mv, dx_sym, beta, gamma),
            )
        )

    return _sorted_pruned_lines(
        eval_exprs, sysir, cse, operation_ordering
    )


def build_stage_substitutions(
    sysir: SystemIR,
    stage_idx: int,
    coeff_symbols: List[List[ir.Sym]],
    node_symbols: List[ir.Sym],
    stage_coefficients: List[List[ir.Expr]],
    state_vector_name: str,
) -> dict:
    """Build the per-stage substitution map for FIRK builders.

    Cubie maps derivative, observable, and anonymous auxiliary symbols
    to stage-suffixed locals, maps the time symbol to the stage
    evaluation time, maps drivers to their stage-flattened slots, and
    maps state symbols to ``base_state + sum(a_ij * <vec>[j*n + i])``.

    Parameters
    ----------
    sysir
        Engine-IR system bundle built from the equations and layout.
    stage_idx
        Zero-based stage index to instantiate.
    coeff_symbols
        Stage coefficient symbols from ``build_stage_metadata``.
    node_symbols
        Stage node symbols from ``build_stage_metadata``.
    stage_coefficients
        IR Butcher tableau ``A`` matrix rows used to skip zero entries.
    state_vector_name
        Name of the flattened unknown vector (``"u"`` or ``"state"``).

    Returns
    -------
    dict
        Node-for-node IR substitution map for the stage.
    """
    state_count = len(sysir.state_symbols)
    stage_count = len(stage_coefficients)
    h_sym = ir.sym("_cubie_codegen_h")
    time_arg = ir.sym("t")

    subs_map = {}
    for idx, dx_sym in enumerate(sysir.dxdt_symbols):
        subs_map[dx_sym] = ir.sym(
            f"_cubie_codegen_dx_{stage_idx}_{idx}"
        )
    for idx, obs_sym in enumerate(sysir.observable_symbols):
        subs_map[obs_sym] = ir.sym(
            f"_cubie_codegen_aux_{stage_idx}_{idx + 1}"
        )
    # Anonymous auxiliaries must be stage-renamed too: repeated
    # left-hand sides across stages would otherwise collapse to a
    # single assignment during topological sorting, leaving early
    # stages reading another stage's values.
    named = set(subs_map)
    for lhs, _ in sysir.equations:
        if isinstance(lhs, ir.Sym) and lhs not in named:
            subs_map[lhs] = ir.sym(
                f"_cubie_codegen_s{stage_idx}_{lhs.name}"
            )
    subs_map[sysir.time_symbol] = ir.add(
        time_arg, ir.mul(h_sym, node_symbols[stage_idx])
    )

    driver_count = len(sysir.driver_symbols)
    if driver_count:
        stage_driver_offset = stage_idx * driver_count
        for driver_idx, driver_sym in enumerate(sysir.driver_symbols):
            subs_map[driver_sym] = ir.arr(
                "drivers", stage_driver_offset + driver_idx
            )

    for state_idx, state_sym in enumerate(sysir.state_symbols):
        terms: List[ir.Expr] = [ir.arr("base_state", state_idx)]
        for contrib_idx in range(stage_count):
            if ir.is_zero(
                stage_coefficients[stage_idx][contrib_idx]
            ):
                continue
            coeff_sym = coeff_symbols[stage_idx][contrib_idx]
            terms.append(
                ir.mul(
                    coeff_sym,
                    ir.arr(
                        state_vector_name,
                        contrib_idx * state_count + state_idx,
                    ),
                )
            )
        subs_map[state_sym] = ir.add(*terms)
    return subs_map


def _build_n_stage_residual_lines(
    sysir: SystemIR,
    mass_diag: Tuple[bool, ...],
    stage_coefficients: List[List[ir.Expr]],
    stage_nodes: Tuple[ir.Expr, ...],
    beta: float,
    gamma: float,
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
) -> str:
    """Construct CUDA statements for the FIRK n-stage residual."""

    metadata_exprs, coeff_symbols, node_symbols = build_stage_metadata(
        stage_coefficients, stage_nodes
    )
    state_count = len(sysir.state_symbols)
    stage_count = len(stage_coefficients)

    eval_exprs: List[Tuple[ir.Expr, ir.Expr]] = list(metadata_exprs)

    for stage_idx in range(stage_count):
        subs_map = build_stage_substitutions(
            sysir,
            stage_idx,
            coeff_symbols,
            node_symbols,
            stage_coefficients,
            state_vector_name="u",
        )
        memo: dict = {}
        substituted = [
            (
                ir.xreplace(lhs, subs_map, memo),
                ir.xreplace(rhs, subs_map, memo),
            )
            for lhs, rhs in sysir.equations
        ]
        eval_exprs.extend(substituted)

        stage_offset = stage_idx * state_count
        for comp_idx in range(state_count):
            if mass_diag[comp_idx]:
                mv = ir.arr("u", stage_offset + comp_idx)
            else:
                mv = ir.ZERO
            dx_symbol = ir.sym(
                f"_cubie_codegen_dx_{stage_idx}_{comp_idx}"
            )
            eval_exprs.append(
                (
                    ir.arr("out", stage_offset + comp_idx),
                    _residual_row_expr(mv, dx_symbol, beta, gamma),
                )
            )

    return _sorted_pruned_lines(
        eval_exprs, sysir, cse, operation_ordering
    )


def generate_residual_code(
    equations: ParsedEquations,
    layout: SystemLayout,
    variant: HelperVariant = HelperVariant.PLAIN,
    M: Optional[Union[Iterable, object]] = None,
    stage_coefficients: Optional[
        Sequence[Sequence[Union[float, object]]]
    ] = None,
    stage_nodes: Optional[Sequence[Union[float, object]]] = None,
    func_name: str = "residual_factory",
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
    beta: float = 1.0,
    gamma: float = 1.0,
    a_ij: Optional[float] = None,
) -> str:
    """Generate the stage-increment residual factory for one variant.

    Parameters
    ----------
    equations
        Parsed ODE equations.
    layout
        Buffer layout mapping each symbol to its device array slot.
    variant
        Helper variant selecting a single-stage or flattened
        multi-stage residual.
    M
        Optional 0/1 diagonal mass matrix. When you omit ``M``, cubie
        treats the mass matrix as the identity.
    stage_coefficients
        Butcher tableau ``A`` matrix for ``STACKED_STAGES`` variants.
    stage_nodes
        Butcher tableau ``c`` vector for ``STACKED_STAGES`` variants.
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
    a_ij
        Optional stage diagonal folded in as a numeric literal. When
        ``None``, cubie reads ``a_ij`` as a runtime device argument.

    Returns
    -------
    str
        Python source code defining the nonlinear residual CUDA factory.
    """
    event = f"codegen_residual_{variant.value}"
    default_timelogger.start_event(event)

    sysir = system_ir(equations, layout)
    mass_diag = mass_diagonal_flags(M, len(sysir.state_symbols))
    if variant.stacked_stages:
        coeff_matrix, node_values, _ = prepare_stage_data(
            stage_coefficients, stage_nodes
        )
        body = _build_n_stage_residual_lines(
            sysir=sysir,
            mass_diag=mass_diag,
            stage_coefficients=coeff_matrix,
            stage_nodes=node_values,
            beta=beta,
            gamma=gamma,
            cse=cse,
            operation_ordering=operation_ordering,
        )
    else:
        body = _build_residual_lines(
            sysir=sysir,
            mass_diag=mass_diag,
            beta=beta,
            gamma=gamma,
            cse=cse,
            operation_ordering=operation_ordering,
            a_ij=a_ij,
        )
    result = RESIDUAL_TEMPLATE.format(
        func_name=func_name,
        body=body,
    )
    default_timelogger.stop_event(event)
    return result


INIT_RESIDUAL_TEMPLATE = (
    "\n"
    "# AUTO-GENERATED CONSISTENT-INITIALISATION RESIDUAL FACTORY\n"
    "def {func_name}(precision, lineinfo=None):\n"
    '    """Auto-generated consistent-initialisation residual.\n'
    "    Differential rows pin the increment (out[i] = u[i]);\n"
    "    algebraic rows keep the unscaled constraint\n"
    "    (out[i] = -f_i(t, base_state + u)). h and a_ij are unused.\n"
    '    """\n'
    "    @cuda.jit(\n"
    "        device=True,\n"
    "        inline=True,\n"
    "        **get_jit_kwargs(lineinfo))\n"
    "    def residual(\n"
    "        u, parameters, drivers, t,\n"
    "        _cubie_codegen_h, _cubie_codegen_a_ij, base_state, out,\n"
    "    ):\n"
    "{body}\n"
    "    return residual\n"
    "# Buffer sizes read by the helper registry\n"
    "{func_name}.aux_count = None\n"
    "{func_name}.lu_nnz = None\n"
)


def _init_state_substitutions(sysir: SystemIR) -> dict:
    """Map outputs to locals and states to ``base_state + u``."""
    subs_map = {}
    for i, dx_sym in enumerate(sysir.dxdt_symbols):
        subs_map[dx_sym] = ir.sym(f"_cubie_codegen_dx_{i}")
    for position, obs_sym in enumerate(sysir.observable_symbols):
        subs_map[obs_sym] = ir.sym(
            f"_cubie_codegen_aux_{position + 1}"
        )
    for i, state_sym in enumerate(sysir.state_symbols):
        subs_map[state_sym] = ir.add(
            ir.arr("base_state", i), ir.arr("u", i)
        )
    return subs_map


def _build_init_residual_lines(
    sysir: SystemIR,
    mass_diag: Tuple[bool, ...],
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
) -> str:
    """Emit ``u[i]`` on identity-mass rows, ``-f_i`` on zero rows."""
    n = len(sysir.state_symbols)
    subs_map = _init_state_substitutions(sysir)

    memo: dict = {}
    eval_exprs: List[Tuple[ir.Expr, ir.Expr]] = [
        (
            ir.xreplace(lhs, subs_map, memo),
            ir.xreplace(rhs, subs_map, memo),
        )
        for lhs, rhs in sysir.equations
    ]

    for i in range(n):
        if mass_diag[i]:
            row = ir.arr("u", i)
        else:
            dx_sym = ir.sym(f"_cubie_codegen_dx_{i}")
            row = ir.sub(ir.ZERO, dx_sym)
        eval_exprs.append((ir.arr("out", i), row))

    return _sorted_pruned_lines(
        eval_exprs, sysir, cse, operation_ordering
    )


def generate_init_residual_code(
    equations: ParsedEquations,
    layout: SystemLayout,
    M: Optional[Union[Iterable, object]] = None,
    func_name: str = "init_residual_factory",
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
) -> str:
    """Generate the consistent-initialisation residual CUDA factory.

    For differential rows (mass 1), cubie pins the increment with
    ``out[i] = u[i]``. For algebraic rows (mass 0), cubie emits the
    unscaled constraint ``out[i] = -f_i(t, base_state + u)``.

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

    Returns
    -------
    str
        Python source code defining the consistent-initialisation
        residual factory.
    """
    default_timelogger.start_event("codegen_init_residual")

    sysir = system_ir(equations, layout)
    mass_diag = mass_diagonal_flags(M, len(sysir.state_symbols))
    body = _build_init_residual_lines(
        sysir=sysir,
        mass_diag=mass_diag,
        cse=cse,
        operation_ordering=operation_ordering,
    )
    result = INIT_RESIDUAL_TEMPLATE.format(
        func_name=func_name,
        body=body,
    )
    default_timelogger.stop_event("codegen_init_residual")
    return result


__all__ = [
    "generate_residual_code",
    "generate_init_residual_code",
    "build_stage_substitutions",
]
