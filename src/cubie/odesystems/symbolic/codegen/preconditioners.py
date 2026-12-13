"""Emit CUDA factory code for Neumann-series and Jacobi preconditioners.

Published Functions
-------------------
:func:`generate_neumann_preconditioner_code`
    Emit a truncated Neumann series approximating
    ``(beta*I - gamma*a_ij*h*J)^{-1} * v`` for one variant.

:func:`generate_jacobi_preconditioner_code`
    Emit pointwise inversion by ``diag(beta*M - gamma*a_ij*h*J)`` and
    an optional ``order``-term series on the same splitting for one
    variant.

:func:`generate_no_preconditioner_code`
    Emit an identity preconditioner (``out = v``) for a given vector
    width.

See Also
--------
:mod:`cubie.odesystems.symbolic.codegen.linear_operators`
    Companion linear operator code generators.
:mod:`cubie.odesystems.symbolic.codegen.jacobian`
    Module where cubie builds the JVP expressions for these
    preconditioners.
"""

from typing import List, Optional, Sequence, Tuple, Union

from cubie.odesystems.solver_helpers import HelperVariant
from cubie.odesystems.symbolic.engine import expr as ir
from cubie.odesystems.symbolic.engine.adapter import SystemIR, system_ir
from cubie.odesystems.symbolic.engine.assignments import (
    cse_and_stack,
    prune_unused,
    topological_sort,
)
from cubie.odesystems.symbolic.engine.printer import (
    indent_lines,
    print_cuda_multiple,
)
from cubie.odesystems.symbolic.codegen.linear_operators import (
    _resolve_jacobian,
    _resolve_jvp,
    _state_increment_subs,
    build_stage_cached_jvp_assignments,
    build_stage_jvp_assignments,
    cached_shared_assignments,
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
    mass_diagonal_flags,
)
from cubie._env import operation_ordering_default
from cubie.odesystems.symbolic.codegen._stage_utils import (
    build_stage_metadata,
    prepare_stage_data,
)
from cubie.time_logger import default_timelogger

# Register timing events for codegen functions
# Module-level registration required since codegen functions return code
# strings rather than cacheable objects that could auto-register
for _variant in HelperVariant:
    default_timelogger.register_event(
        f"codegen_neumann_preconditioner_{_variant.value}",
        "codegen",
        f"Codegen time for the {_variant.value} Neumann preconditioner",
    )
    default_timelogger.register_event(
        f"codegen_jacobi_preconditioner_{_variant.value}",
        "codegen",
        f"Codegen time for the {_variant.value} Jacobi preconditioner",
    )

NONE_TEMPLATE = (
    "\n"
    "# AUTO-GENERATED IDENTITY PRECONDITIONER FACTORY\n"
    "def {func_name}(precision, order=0, lineinfo=None,\n"
    "                unroll_solver_element=(True, None),\n"
    "                unroll_other_small=(True, None)):\n"
    '    """Identity preconditioner: copies ``v`` into ``out``."""\n'
    "    _cubie_codegen_n = int32({n_out})\n"
    "    _cubie_codegen_unroll_element = unroll_solver_element\n"
    "    @cuda.jit(\n"
    "        device=True,\n"
    "        inline=True,\n"
    "        **get_jit_kwargs(lineinfo))\n"
    "    def preconditioner(\n"
    "        state, parameters, drivers, cached_aux, base_state, t, "
    "_cubie_codegen_h, _cubie_codegen_a_ij, v, out, jvp\n"
    "    ):\n"
    "        for i in unroll_if(\n"
    "            range(_cubie_codegen_n),\n"
    "            _cubie_codegen_unroll_element,\n"
    "        ):\n"
    "            out[i] = v[i]\n"
    "    return preconditioner\n"
    "# Buffer sizes read by the helper registry\n"
    "{func_name}.aux_count = None\n"
    "{func_name}.lu_nnz = None\n"
)


def generate_no_preconditioner_code(
    n_out: int,
    func_name: str = "preconditioner",
):
    """Return identity-preconditioner factory source of width ``n_out``.

    Parameters
    ----------
    n_out
        Number of vector entries to copy from ``v`` to ``out``.
    func_name
        Name of the generated factory function.

    Returns
    -------
    str
        Python source code defining the identity preconditioner factory.
    """
    return NONE_TEMPLATE.format(func_name=func_name, n_out=n_out)


NEUMANN_TEMPLATE = (
    "\n"
    "# AUTO-GENERATED NEUMANN PRECONDITIONER FACTORY\n"
    "def {func_name}(precision, order=1, lineinfo=None,\n"
    "                unroll_solver_element=(True, None),\n"
    "                unroll_other_small=(True, None)):\n"
    '    """Auto-generated Neumann preconditioner.\n'
    "    Approximates (beta*I - gamma*a_ij*h*J)^[-1] via a truncated\n"
    "    Neumann series; beta and gamma are baked in as numeric\n"
    "    literals. Returns device function:\n"
    "      preconditioner(\n"
    "          state, parameters, drivers, cached_aux, base_state, t, h, "
    "a_ij, v, out, jvp\n"
    "      )\n"
    "    where `jvp` is a caller-provided buffer for J*v.\n"
    '    """\n'
    "    _cubie_codegen_n = int32({n_out})\n"
    "    _cubie_codegen_order = int32(order)\n"
    "    _cubie_codegen_unroll_element = unroll_solver_element\n"
    "    _cubie_codegen_unroll_small = unroll_other_small\n"
    "{beta_inv_bind}"
    "    _cubie_codegen_h_eff_factor = precision(\n"
    "        {h_eff_factor!r}\n"
    "    )\n"
    "    @cuda.jit(\n"
    "        device=True,\n"
    "        inline=True,\n"
    "        **get_jit_kwargs(lineinfo))\n"
    "    def preconditioner(\n"
    "        state, parameters, drivers, cached_aux, base_state, t, "
    "_cubie_codegen_h, _cubie_codegen_a_ij, v, out, jvp\n"
    "    ):\n"
    "        # Horner form: S[m] = v + T S[m-1], T = "
    "((gamma*a_ij)/beta) * h * J\n"
    "        # Accumulator lives in `out`. Uses caller-provided `jvp` for "
    "JVP.\n"
    "        for i in unroll_if(\n"
    "            range(_cubie_codegen_n),\n"
    "            _cubie_codegen_unroll_element,\n"
    "        ):\n"
    "            out[i] = v[i]\n"
    "        _cubie_codegen_h_eff = (\n"
    "            _cubie_codegen_h * _cubie_codegen_h_eff_factor{a_ij_factor}\n"
    "        )\n"
    "{jv_prefix}"
    "        for _ in unroll_if(\n"
    "            range(_cubie_codegen_order),\n"
    "            _cubie_codegen_unroll_small,\n"
    "        ):\n"
    "{jv_body}\n"
    "            for i in unroll_if(\n"
    "                range(_cubie_codegen_n),\n"
    "                _cubie_codegen_unroll_element,\n"
    "            ):\n"
    "                out[i] = v[i] + _cubie_codegen_h_eff * jvp[i]\n"
    "{beta_norm_loop}"
    "    return preconditioner\n"
    "# Buffer sizes read by the helper registry\n"
    "{func_name}.aux_count = None\n"
    "{func_name}.lu_nnz = None\n"
)


JACOBI_TEMPLATE = (
    "\n"
    "# AUTO-GENERATED DIAGONAL JACOBI PRECONDITIONER FACTORY\n"
    "def {func_name}(precision, order=0, lineinfo=None,\n"
    "                unroll_solver_element=(True, None),\n"
    "                unroll_other_small=(True, None)):\n"
    '    """Auto-generated diagonal Jacobi preconditioner.\n'
    "    Computes the diagonal ``D = diag(beta * M - gamma * a_ij * h *\n"
    "    J)`` and applies pointwise inversion: ``out[i] = v[i] / D[i]``.\n"
    "    With ``order > 0`` the same splitting carries a truncated\n"
    "    series, ``out = sum_[k=0..order] (D^[-1] N)^k D^[-1] v`` with\n"
    "    ``N = gamma * a_ij * h * (J - diag(J))``.\n"
    "    Returns device function:\n"
    "      preconditioner(\n"
    "          state, parameters, drivers, cached_aux, base_state, t, h, "
    "a_ij, v, out, jvp\n"
    "      )\n"
    '    """\n'
    "    _cubie_codegen_order = int32(order)\n"
    "    _cubie_codegen_unroll_element = unroll_solver_element\n"
    "    _cubie_codegen_unroll_small = unroll_other_small\n"
    "    if order > 0:\n"
    "        @cuda.jit(\n"
    "            device=True,\n"
    "            inline=True,\n"
    "            **get_jit_kwargs(lineinfo))\n"
    "        def preconditioner("
    "state, parameters, drivers, cached_aux, base_state,"
    " t, _cubie_codegen_h, _cubie_codegen_a_ij, v, out, jvp):\n"
    "{series_body}\n"
    "    else:\n"
    "        @cuda.jit(\n"
    "            device=True,\n"
    "            inline=True,\n"
    "            **get_jit_kwargs(lineinfo))\n"
    "        def preconditioner("
    "state, parameters, drivers, cached_aux, base_state,"
    " t, _cubie_codegen_h, _cubie_codegen_a_ij, v, out, jvp):\n"
    "{diag_body}\n"
    "    return preconditioner\n"
    "# Buffer sizes read by the helper registry\n"
    "{func_name}.aux_count = None\n"
    "{func_name}.lu_nnz = None\n"
)


def _split_loop_invariant(
    exprs: List[Tuple[ir.Expr, ir.Expr]],
) -> Tuple[
    List[Tuple[ir.Expr, ir.Expr]],
    List[Tuple[ir.Expr, ir.Expr]],
]:
    """Split assignments by transitive dependence on ``out``."""
    dependent_targets: set = set()
    invariant: List[Tuple[ir.Expr, ir.Expr]] = []
    dependent: List[Tuple[ir.Expr, ir.Expr]] = []
    for lhs, rhs in exprs:
        depends = any(
            (isinstance(atom, ir.Arr) and atom.name == "out")
            or atom in dependent_targets
            for atom in ir.free_atoms(rhs)
        )
        if depends:
            dependent_targets.add(lhs)
            dependent.append((lhs, rhs))
        else:
            invariant.append((lhs, rhs))
    return invariant, dependent


def _accumulator_reads(
    assignments: List[Tuple[ir.Expr, ir.Expr]],
    n_states: int,
) -> List[Tuple[ir.Expr, ir.Expr]]:
    """Rewrite direction reads ``v[i]`` to the ``out`` accumulator.

    Because cubie applies ``J`` to the running accumulator in ``out``
    inside the series loop while building JVP expressions against
    ``v``, cubie redirects those array references structurally in the
    IR.
    """
    v_to_out = {
        ir.arr("v", i): ir.arr("out", i) for i in range(n_states)
    }
    memo: dict = {}
    return [
        (lhs, ir.xreplace(rhs, v_to_out, memo))
        for lhs, rhs in assignments
    ]


def _build_jv_body(
    jvp_equations: JVPEquations,
    sysir: SystemIR,
    use_cached_aux: bool = False,
    state_is_increment: bool = True,
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
    a_ij_expr: Optional[ir.Expr] = None,
) -> Tuple[List[str], List[str]]:
    """Build the ``J @ v`` body applied to the series accumulator.

    Cubie returns a pair of lists containing the loop-invariant prefix
    lines and the per-iteration lines.
    """
    if use_cached_aux:
        exprs: List[Tuple[ir.Expr, ir.Expr]] = (
            jvp_equations.cached_runtime_assignments()
        )
        n_out = len(sysir.dxdt_symbols)
        for i in range(n_out):
            exprs.append(
                (ir.arr("jvp", i), jvp_equations.jvp_terms.get(i, ir.ZERO))
            )
    else:
        exprs = list(jvp_equations.ordered_assignments)
        if state_is_increment:
            state_subs = _state_increment_subs(sysir, a_ij_expr)
            memo: dict = {}
            exprs = [
                (lhs, ir.xreplace(rhs, state_subs, memo))
                for lhs, rhs in exprs
            ]

    exprs = _accumulator_reads(exprs, len(sysir.state_symbols))
    if cse:
        exprs = cse_and_stack(
            exprs, operation_ordering=operation_ordering
        )
    else:
        exprs = topological_sort(
            exprs, operation_ordering=operation_ordering
        )
    exprs = prune_unused(exprs, output_name="jvp")

    invariant, dependent = _split_loop_invariant(exprs)
    prefix_lines = print_cuda_multiple(
        invariant,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    lines = print_cuda_multiple(
        dependent,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    if not lines:
        lines = ["pass"]
    return prefix_lines, lines


def _build_n_stage_jv_lines(
    sysir: SystemIR,
    stage_coefficients: List[List[ir.Expr]],
    stage_nodes: Tuple[ir.Expr, ...],
    jvp_equations: JVPEquations,
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
) -> Tuple[List[str], List[str]]:
    """Construct CUDA statements computing ``J @ v`` for FIRK stages.

    Cubie returns a pair of lists containing the loop-invariant prefix
    lines and the per-iteration lines.
    """

    metadata_exprs, coeff_symbols, node_symbols = build_stage_metadata(
        stage_coefficients, stage_nodes
    )
    state_count = len(sysir.state_symbols)
    stage_count = len(stage_coefficients)

    eval_exprs: List[Tuple[ir.Expr, ir.Expr]] = list(metadata_exprs)

    for stage_idx in range(stage_count):
        # The series loop applies (A ⊗ J) to the accumulator in
        # ``out``, so the stage direction combos read ``out``.
        stage_assignments, stage_jvp_symbols = (
            build_stage_jvp_assignments(
                sysir,
                jvp_equations,
                stage_idx,
                coeff_symbols,
                node_symbols,
                stage_coefficients,
                direction_name="out",
            )
        )
        eval_exprs.extend(stage_assignments)

        stage_offset = stage_idx * state_count
        for comp_idx in range(state_count):
            jvp_value = stage_jvp_symbols.get(comp_idx, ir.ZERO)
            eval_exprs.append(
                (ir.arr("jvp", stage_offset + comp_idx), jvp_value)
            )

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

    eval_exprs = prune_unused(eval_exprs, output_name="jvp")

    invariant, dependent = _split_loop_invariant(eval_exprs)
    prefix_lines = print_cuda_multiple(
        invariant,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    lines = print_cuda_multiple(
        dependent,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    if not lines:
        lines = ["pass"]
    return prefix_lines, lines


def _build_cached_stacked_jv_lines(
    sysir: SystemIR,
    stage_coefficients: List[List[ir.Expr]],
    stage_nodes: Tuple[ir.Expr, ...],
    jvp_equations: JVPEquations,
    cse: bool = True,
    operation_ordering: str = operation_ordering_default(),
) -> Tuple[List[str], List[str]]:
    """Construct ``J @ v`` statements for flattened stages on frozen J.

    Cubie returns a pair of lists containing the loop-invariant prefix
    lines and the per-iteration lines.
    """
    metadata_exprs, coeff_symbols, _ = build_stage_metadata(
        stage_coefficients, stage_nodes
    )
    state_count = len(sysir.state_symbols)
    stage_count = len(stage_coefficients)

    eval_exprs: List[Tuple[ir.Expr, ir.Expr]] = list(metadata_exprs)
    eval_exprs.extend(cached_shared_assignments(jvp_equations))

    for stage_idx in range(stage_count):
        stage_assignments, stage_jvp_symbols = (
            build_stage_cached_jvp_assignments(
                sysir,
                jvp_equations,
                stage_idx,
                coeff_symbols,
                stage_coefficients,
                direction_name="out",
            )
        )
        eval_exprs.extend(stage_assignments)

        stage_offset = stage_idx * state_count
        for comp_idx in range(state_count):
            jvp_value = stage_jvp_symbols.get(comp_idx, ir.ZERO)
            eval_exprs.append(
                (ir.arr("jvp", stage_offset + comp_idx), jvp_value)
            )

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

    eval_exprs = prune_unused(eval_exprs, output_name="jvp")

    invariant, dependent = _split_loop_invariant(eval_exprs)
    prefix_lines = print_cuda_multiple(
        invariant,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    lines = print_cuda_multiple(
        dependent,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    if not lines:
        lines = ["pass"]
    return prefix_lines, lines


def generate_neumann_preconditioner_code(
    equations: ParsedEquations,
    layout: SystemLayout,
    variant: HelperVariant = HelperVariant.PLAIN,
    stage_coefficients: Optional[
        Sequence[Sequence[Union[float, object]]]
    ] = None,
    stage_nodes: Optional[Sequence[Union[float, object]]] = None,
    func_name: str = "neumann_preconditioner_factory",
    cse: bool = True,
    jvp_equations: Optional[JVPEquations] = None,
    operation_ordering: str = operation_ordering_default(),
    beta: float = 1.0,
    gamma: float = 1.0,
    a_ij: Optional[float] = None,
) -> str:
    """Generate the Neumann preconditioner CUDA factory for one variant.

    Parameters
    ----------
    equations
        Parsed ODE equations.
    layout
        Buffer layout mapping each symbol to its device array slot.
    variant
        Helper variant selecting the evaluation point, caching mode,
        and single-stage or stacked-stage layout.
    stage_coefficients
        Butcher tableau ``A`` matrix for ``STACKED_STAGES`` and
        ``CACHED_STACKED`` variants.
    stage_nodes
        Butcher tableau ``c`` vector for ``STACKED_STAGES`` and
        ``CACHED_STACKED`` variants.
    func_name
        Name of the generated factory function.
    cse
        Whether cubie applies common-subexpression elimination before
        printing.
    jvp_equations
        Optional prebuilt JVP expressions. When you omit this argument,
        cubie differentiates ``equations`` on demand.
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
        Python source code defining the Neumann preconditioner factory.
    """
    event = f"codegen_neumann_preconditioner_{variant.value}"
    default_timelogger.start_event(event)

    sysir = system_ir(equations, layout)
    jvp_equations = _resolve_jvp(
        equations,
        layout,
        cse,
        jvp_equations,
        operation_ordering,
    )
    if variant.takes_stage_data:
        coeff_matrix, node_values, stage_count = prepare_stage_data(
            stage_coefficients, stage_nodes
        )
        if variant is HelperVariant.CACHED_STACKED:
            jv_prefix, jv_body = _build_cached_stacked_jv_lines(
                sysir=sysir,
                stage_coefficients=coeff_matrix,
                stage_nodes=node_values,
                jvp_equations=jvp_equations,
                cse=cse,
                operation_ordering=operation_ordering,
            )
        else:
            jv_prefix, jv_body = _build_n_stage_jv_lines(
                sysir=sysir,
                stage_coefficients=coeff_matrix,
                stage_nodes=node_values,
                jvp_equations=jvp_equations,
                cse=cse,
                operation_ordering=operation_ordering,
            )
        n_out = stage_count * len(sysir.state_symbols)
        # The tableau is baked into the stage coupling, so a_ij does
        # not scale the flattened series.
        a_ij_factor = ""
    else:
        a_ij_expr = None if a_ij is None else ir.num(a_ij)
        jv_prefix, jv_body = _build_jv_body(
            jvp_equations,
            sysir,
            use_cached_aux=variant.cached,
            state_is_increment=variant is HelperVariant.PLAIN,
            cse=cse,
            operation_ordering=operation_ordering,
            a_ij_expr=a_ij_expr,
        )
        n_out = len(sysir.dxdt_symbols)
        # A baked diagonal folds into the series scaling factor.
        a_ij_factor = "" if a_ij is not None else " * _cubie_codegen_a_ij"
    h_eff_factor = gamma / beta if a_ij is None else gamma * a_ij / beta
    beta_inv = 1.0 / beta
    if beta_inv == 1.0:
        beta_inv_bind = ""
        beta_norm_loop = ""
    else:
        beta_inv_bind = (
            f"    _cubie_codegen_beta_inv = precision({beta_inv!r})\n"
        )
        beta_norm_loop = (
            "        for i in unroll_if(\n"
            "            range(_cubie_codegen_n),\n"
            "            _cubie_codegen_unroll_element,\n"
            "        ):\n"
            "            out[i] = _cubie_codegen_beta_inv * out[i]\n"
        )
    jv_prefix_block = (
        indent_lines(jv_prefix, 8) + "\n" if jv_prefix else ""
    )
    result = NEUMANN_TEMPLATE.format(
        func_name=func_name,
        n_out=n_out,
        a_ij_factor=a_ij_factor,
        jv_prefix=jv_prefix_block,
        jv_body=indent_lines(jv_body, 12),
        beta_inv_bind=beta_inv_bind,
        beta_norm_loop=beta_norm_loop,
        h_eff_factor=h_eff_factor,
    )
    default_timelogger.stop_event(event)
    return result


DIAG_DIVISION_FLOOR = 1e-16
"""Magnitude floor applied to Jacobi diagonals before division."""


def _jacobi_output_symbols(
    state_count: int,
    stage_count: int = 1,
    stacked: bool = False,
    series: bool = False,
) -> List[ir.Expr]:
    """Return the ``out`` entries plus series reciprocal locals."""
    outputs: List[ir.Expr] = []
    for stage_idx in range(stage_count):
        for comp_idx in range(state_count):
            slot = stage_idx * state_count + comp_idx
            outputs.append(ir.arr("out", slot))
            if not series:
                continue
            suffix = (
                f"{stage_idx}_{comp_idx}" if stacked else f"{comp_idx}"
            )
            outputs.append(
                ir.sym(f"_cubie_codegen_inv_diag_{suffix}")
            )
    return outputs


def _single_stage_h_eff(gamma: float, a_ij: Optional[float]) -> str:
    """Series scaling for single-stage helpers: ``gamma * h * a_ij``."""
    if a_ij is not None:
        return f"precision({gamma * a_ij!r}) * _cubie_codegen_h"
    return (
        f"precision({gamma!r}) * _cubie_codegen_h"
        " * _cubie_codegen_a_ij"
    )


def _n_stage_h_eff(gamma: float) -> str:
    """Return series scaling for FIRK helpers (``a_ij`` in the JVP)."""
    return f"precision({gamma!r}) * _cubie_codegen_h"


def _build_jacobi_series_body(
    diag_lines: Sequence[str],
    jvp_prefix_lines: Sequence[str],
    jvp_lines: Sequence[str],
    mass_diag: Tuple[bool, ...],
    h_eff_expr: str,
    beta: float,
    stage_count: int = 1,
    stacked: bool = False,
) -> List[str]:
    """Assemble the order-``p`` Jacobi device-function body."""
    state_count = len(mass_diag)
    lines = list(diag_lines)
    lines.append(f"_cubie_codegen_h_eff = {h_eff_expr}")
    lines.extend(jvp_prefix_lines)
    lines.append("for _ in unroll_if(")
    lines.append("    range(_cubie_codegen_order),")
    lines.append("    _cubie_codegen_unroll_small,")
    lines.append("):")
    lines.extend("    " + line for line in jvp_lines)
    for stage_idx in range(stage_count):
        for comp_idx in range(state_count):
            slot = stage_idx * state_count + comp_idx
            suffix = (
                f"{stage_idx}_{comp_idx}" if stacked else f"{comp_idx}"
            )
            terms = (
                f"v[{slot}] + _cubie_codegen_h_eff * jvp[{slot}]"
            )
            if mass_diag[comp_idx]:
                if beta == 1.0:
                    terms += f" - out[{slot}]"
                else:
                    terms += (
                        f" - precision({beta!r}) * out[{slot}]"
                    )
            lines.append(
                f"    out[{slot}] = out[{slot}] + ({terms})"
                f" * _cubie_codegen_inv_diag_{suffix}"
            )
    return lines


def _diag_row_exprs(
    j_ii: ir.Expr,
    has_mass: bool,
    scale_expr: ir.Expr,
    out_idx: int,
    suffix: str,
    beta: float,
    series: bool = False,
) -> List[Tuple[ir.Expr, ir.Expr]]:
    """Return the guarded-diagonal application for one row.

    Parameters
    ----------
    j_ii
        Jacobian diagonal expression at the row's evaluation point.
    has_mass
        Whether the row's 0/1 mass diagonal entry is one. When ``True``,
        cubie adds ``beta`` to the diagonal entry.
    scale_expr
        Expression scaling ``j_ii`` in the diagonal.
    out_idx
        Flattened output index of the row.
    suffix
        Name suffix for the reciprocal local variable.
    beta
        Mass-matrix shift scaling.
    series
        Whether cubie emits a named reciprocal local for reuse in the
        series loop.

    Returns
    -------
    list of tuple
        IR assignments computing ``out[i] = v[i] / d[i]`` on the
        magnitude-floored diagonal, or naming the reciprocal and
        multiplying when ``series`` is ``True``.
    """
    mass_term = ir.num(beta) if has_mass else ir.ZERO
    diag_val = ir.sub(mass_term, ir.mul(scale_expr, j_ii))
    floor = ir.num(DIAG_DIVISION_FLOOR)
    guarded = ir.piecewise(
        (diag_val, ir.rel(">=", ir.call("Abs", diag_val), floor)),
        (floor, ir.TRUE),
    )
    if series:
        inv_sym = ir.sym(f"_cubie_codegen_inv_diag_{suffix}")
        return [
            (inv_sym, ir.div(ir.ONE, guarded)),
            (
                ir.arr("out", out_idx),
                ir.mul(ir.arr("v", out_idx), inv_sym),
            ),
        ]
    return [
        (
            ir.arr("out", out_idx),
            ir.div(ir.arr("v", out_idx), guarded),
        ),
    ]


def _finalise_diag_body(
    eval_exprs: List[Tuple[ir.Expr, ir.Expr]],
    sysir: SystemIR,
    cse: bool,
    operation_ordering: str,
    output_symbols: List[ir.Expr],
) -> List[str]:
    """Sort, prune, and print the assembled Jacobi diagonal body."""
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
    eval_exprs = prune_unused(
        eval_exprs, output_symbols=output_symbols
    )

    lines = print_cuda_multiple(
        eval_exprs,
        symbol_map=sysir.arrayrefs,
        function_aliases=sysir.function_aliases,
        nonfloat_functions=sysir.nonfloat_functions,
    )
    if not lines:
        lines = ["pass"]
    return lines


def _build_jacobi_body(
    equations: ParsedEquations,
    layout: SystemLayout,
    beta: float,
    gamma: float,
    cse: bool = True,
    M: Optional[Union[Sequence, object]] = None,
    use_cached_aux: bool = False,
    state_is_increment: bool = True,
    jvp_equations: Optional[JVPEquations] = None,
    operation_ordering: str = operation_ordering_default(),
    a_ij: Optional[float] = None,
    series: bool = False,
    jacobian: Optional[List[List[ir.Expr]]] = None,
) -> List[str]:
    """Build the single-system Jacobi diagonal body for one variant.

    The diagonal is ``beta*M_ii - gamma*h*a_ij*J_ii``.
    """
    sysir = system_ir(equations, layout)
    state_count = len(sysir.state_symbols)

    h_sym = ir.sym("_cubie_codegen_h")
    if a_ij is None:
        a_ij_expr = ir.sym("_cubie_codegen_a_ij")
    else:
        a_ij_expr = ir.num(a_ij)
    scale_assigns, scale = hoisted_scale(
        "_cubie_codegen_jac_scale", ir.num(gamma), h_sym, a_ij_expr
    )

    eval_exprs: List[Tuple[ir.Expr, ir.Expr]] = list(scale_assigns)
    memo: dict = {}
    if use_cached_aux:
        eval_exprs.extend(jvp_equations.cached_runtime_assignments())

        def _row_j_ii(comp_idx):
            return jvp_equations.jacobian_entry(comp_idx, comp_idx)

    else:
        jac = _resolve_jacobian(
            equations, layout, jacobian, operation_ordering
        )
        # dx/observable outputs become locals; states evaluate at
        # base_state + a_ij * state when state is a Newton increment,
        # at state directly otherwise.
        subs_map = {}
        for idx, dx_sym in enumerate(sysir.dxdt_symbols):
            subs_map[dx_sym] = ir.sym(f"_cubie_codegen_dx_{idx}")
        for idx, obs_sym in enumerate(sysir.observable_symbols):
            subs_map[obs_sym] = ir.sym(f"_cubie_codegen_aux_{idx + 1}")
        if state_is_increment:
            subs_map.update(_state_increment_subs(sysir, a_ij_expr))

        eval_exprs.extend(
            (
                ir.xreplace(lhs, subs_map, memo),
                ir.xreplace(rhs, subs_map, memo),
            )
            for lhs, rhs in sysir.equations
        )

        def _row_j_ii(comp_idx):
            return ir.xreplace(jac[comp_idx][comp_idx], subs_map, memo)

    mass_diag = mass_diagonal_flags(M, state_count)
    for comp_idx in range(state_count):
        eval_exprs.extend(
            _diag_row_exprs(
                j_ii=_row_j_ii(comp_idx),
                has_mass=mass_diag[comp_idx],
                scale_expr=scale,
                out_idx=comp_idx,
                suffix=f"{comp_idx}",
                beta=beta,
                series=series,
            )
        )

    return _finalise_diag_body(
        eval_exprs,
        sysir,
        cse,
        operation_ordering,
        output_symbols=_jacobi_output_symbols(
            state_count, series=series
        ),
    )


def _build_n_stage_jacobi_lines(
    equations: ParsedEquations,
    layout: SystemLayout,
    stage_coefficients: List[List[ir.Expr]],
    stage_nodes: Tuple[ir.Expr, ...],
    beta: float,
    gamma: float,
    cse: bool = True,
    M: Optional[Union[Sequence, object]] = None,
    operation_ordering: str = operation_ordering_default(),
    series: bool = False,
    jacobian: Optional[List[List[ir.Expr]]] = None,
) -> List[str]:
    """Build the diagonal Jacobi preconditioner body for n-stage FIRK.

    Cubie extracts ``J_ii = df_i/dy_i`` for each state, evaluates it at
    each stage point, forms ``d = beta*M_ii - gamma*h*a_ss*J_ii`` from
    the 0/1 mass diagonal, and applies ``out[k] = v[k] / d[k]``.
    """
    sysir = system_ir(equations, layout)
    metadata_exprs, coeff_symbols, node_symbols = build_stage_metadata(
        stage_coefficients, stage_nodes
    )
    state_count = len(sysir.state_symbols)
    stage_count = len(stage_coefficients)

    jac = _resolve_jacobian(
        equations, layout, jacobian, operation_ordering
    )

    h_sym = ir.sym("_cubie_codegen_h")
    gamma_num = ir.num(gamma)

    mass_diag = mass_diagonal_flags(M, state_count)
    eval_exprs: List[Tuple[ir.Expr, ir.Expr]] = list(metadata_exprs)

    for stage_idx in range(stage_count):
        subs_map = build_stage_substitutions(
            sysir,
            stage_idx,
            coeff_symbols,
            node_symbols,
            stage_coefficients,
            state_vector_name="state",
        )
        memo: dict = {}
        # Emit the stage-renamed equation list so every intermediate
        # the diagonal needs is defined; pruning drops the rest.
        substituted_eqs = [
            (
                ir.xreplace(lhs, subs_map, memo),
                ir.xreplace(rhs, subs_map, memo),
            )
            for lhs, rhs in sysir.equations
        ]
        eval_exprs.extend(substituted_eqs)

        diag_coeff = coeff_symbols[stage_idx][stage_idx]
        scale_assigns, scale = hoisted_scale(
            f"_cubie_codegen_jac_scale_{stage_idx}",
            gamma_num,
            h_sym,
            diag_coeff,
        )
        eval_exprs.extend(scale_assigns)
        stage_offset = stage_idx * state_count
        for comp_idx in range(state_count):
            j_ii = ir.xreplace(
                jac[comp_idx][comp_idx], subs_map, memo
            )
            eval_exprs.extend(
                _diag_row_exprs(
                    j_ii=j_ii,
                    has_mass=mass_diag[comp_idx],
                    scale_expr=scale,
                    out_idx=stage_offset + comp_idx,
                    suffix=f"{stage_idx}_{comp_idx}",
                    beta=beta,
                    series=series,
                )
            )

    return _finalise_diag_body(
        eval_exprs,
        sysir,
        cse,
        operation_ordering,
        output_symbols=_jacobi_output_symbols(
            state_count,
            stage_count=stage_count,
            stacked=True,
            series=series,
        ),
    )


def _build_cached_stacked_jacobi_lines(
    sysir: SystemIR,
    jvp_equations: JVPEquations,
    stage_coefficients: List[List[ir.Expr]],
    stage_nodes: Tuple[ir.Expr, ...],
    beta: float,
    gamma: float,
    cse: bool = True,
    M: Optional[Union[Sequence, object]] = None,
    operation_ordering: str = operation_ordering_default(),
    series: bool = False,
) -> List[str]:
    """Build the frozen-Jacobian n-stage Jacobi diagonal body."""
    metadata_exprs, coeff_symbols, _ = build_stage_metadata(
        stage_coefficients, stage_nodes
    )
    state_count = len(sysir.state_symbols)
    stage_count = len(stage_coefficients)

    h_sym = ir.sym("_cubie_codegen_h")
    gamma_num = ir.num(gamma)

    mass_diag = mass_diagonal_flags(M, state_count)
    eval_exprs: List[Tuple[ir.Expr, ir.Expr]] = list(metadata_exprs)
    eval_exprs.extend(cached_shared_assignments(jvp_equations))

    for stage_idx in range(stage_count):
        diag_coeff = coeff_symbols[stage_idx][stage_idx]
        scale_assigns, scale = hoisted_scale(
            f"_cubie_codegen_jac_scale_{stage_idx}",
            gamma_num,
            h_sym,
            diag_coeff,
        )
        eval_exprs.extend(scale_assigns)
        stage_offset = stage_idx * state_count
        for comp_idx in range(state_count):
            eval_exprs.extend(
                _diag_row_exprs(
                    j_ii=jvp_equations.jacobian_entry(
                        comp_idx, comp_idx
                    ),
                    has_mass=mass_diag[comp_idx],
                    scale_expr=scale,
                    out_idx=stage_offset + comp_idx,
                    suffix=f"{stage_idx}_{comp_idx}",
                    beta=beta,
                    series=series,
                )
            )

    return _finalise_diag_body(
        eval_exprs,
        sysir,
        cse,
        operation_ordering,
        output_symbols=_jacobi_output_symbols(
            state_count,
            stage_count=stage_count,
            stacked=True,
            series=series,
        ),
    )


def generate_jacobi_preconditioner_code(
    equations: ParsedEquations,
    layout: SystemLayout,
    variant: HelperVariant = HelperVariant.PLAIN,
    M: Optional[Union[Sequence, object]] = None,
    stage_coefficients: Optional[
        Sequence[Sequence[Union[float, object]]]
    ] = None,
    stage_nodes: Optional[Sequence[Union[float, object]]] = None,
    func_name: str = "jacobi_preconditioner_factory",
    cse: bool = True,
    jvp_equations: Optional[JVPEquations] = None,
    operation_ordering: str = operation_ordering_default(),
    beta: float = 1.0,
    gamma: float = 1.0,
    a_ij: Optional[float] = None,
    jacobian: Optional[List[List[ir.Expr]]] = None,
) -> str:
    """Generate the diagonal Jacobi preconditioner for one variant.

    Cubie computes ``diag(beta*M - gamma*h*a_ij*J)`` and applies
    pointwise inversion. When you call the generated factory with
    ``order=0``, cubie returns the plain diagonal solve. When you pass
    ``order > 0``, cubie returns an ``order``-term series about that
    diagonal.

    Parameters
    ----------
    equations
        Parsed ODE equations.
    layout
        Buffer layout mapping each symbol to its device array slot.
    variant
        Helper variant selecting the evaluation point, caching mode,
        and single-stage or stacked-stage layout.
    M
        Optional 0/1 diagonal mass matrix. When you omit ``M``, cubie
        treats the mass matrix as the identity.
    stage_coefficients
        Butcher tableau ``A`` matrix for ``STACKED_STAGES`` and
        ``CACHED_STACKED`` variants.
    stage_nodes
        Butcher tableau ``c`` vector for ``STACKED_STAGES`` and
        ``CACHED_STACKED`` variants.
    func_name
        Name of the generated factory function.
    cse
        Whether cubie applies common-subexpression elimination before
        printing.
    jvp_equations
        Optional prebuilt JVP expressions for the series terms. When
        you omit this argument, cubie differentiates ``equations`` on
        demand.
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
    str
        Python source code defining the Jacobi preconditioner factory.
    """
    event = f"codegen_jacobi_preconditioner_{variant.value}"
    default_timelogger.start_event(event)

    sysir = system_ir(equations, layout)
    state_count = len(sysir.state_symbols)
    mass_diag = mass_diagonal_flags(M, state_count)
    jvp_equations = _resolve_jvp(
        equations,
        layout,
        cse,
        jvp_equations,
        operation_ordering,
    )
    if variant is HelperVariant.CACHED_STACKED:
        coeff_matrix, node_values, stage_count = prepare_stage_data(
            stage_coefficients, stage_nodes
        )

        def build_diag(series: bool) -> List[str]:
            return _build_cached_stacked_jacobi_lines(
                sysir=sysir,
                jvp_equations=jvp_equations,
                stage_coefficients=coeff_matrix,
                stage_nodes=node_values,
                beta=beta,
                gamma=gamma,
                cse=cse,
                M=M,
                operation_ordering=operation_ordering,
                series=series,
            )

        diag_body = build_diag(False)
        jvp_prefix, jvp_lines = _build_cached_stacked_jv_lines(
            sysir=sysir,
            stage_coefficients=coeff_matrix,
            stage_nodes=node_values,
            jvp_equations=jvp_equations,
            cse=cse,
            operation_ordering=operation_ordering,
        )
        series_body = _build_jacobi_series_body(
            build_diag(True),
            jvp_prefix,
            jvp_lines,
            mass_diag,
            _n_stage_h_eff(gamma),
            beta=beta,
            stage_count=stage_count,
            stacked=True,
        )
    elif variant.stacked_stages:
        coeff_matrix, node_values, stage_count = prepare_stage_data(
            stage_coefficients, stage_nodes
        )

        def build_diag(series: bool) -> List[str]:
            return _build_n_stage_jacobi_lines(
                equations=equations,
                layout=layout,
                stage_coefficients=coeff_matrix,
                stage_nodes=node_values,
                beta=beta,
                gamma=gamma,
                cse=cse,
                M=M,
                operation_ordering=operation_ordering,
                series=series,
                jacobian=jacobian,
            )

        diag_body = build_diag(False)
        jvp_prefix, jvp_lines = _build_n_stage_jv_lines(
            sysir=sysir,
            stage_coefficients=coeff_matrix,
            stage_nodes=node_values,
            jvp_equations=jvp_equations,
            cse=cse,
            operation_ordering=operation_ordering,
        )
        series_body = _build_jacobi_series_body(
            build_diag(True),
            jvp_prefix,
            jvp_lines,
            mass_diag,
            _n_stage_h_eff(gamma),
            beta=beta,
            stage_count=stage_count,
            stacked=True,
        )
    else:

        def build_diag(series: bool) -> List[str]:
            return _build_jacobi_body(
                equations,
                layout,
                beta,
                gamma,
                cse,
                M=M,
                use_cached_aux=variant.cached,
                state_is_increment=variant is HelperVariant.PLAIN,
                jvp_equations=jvp_equations,
                operation_ordering=operation_ordering,
                a_ij=a_ij,
                series=series,
                jacobian=jacobian,
            )

        diag_body = build_diag(False)
        jvp_prefix, jvp_lines = _build_jv_body(
            jvp_equations,
            sysir,
            use_cached_aux=variant.cached,
            state_is_increment=variant is HelperVariant.PLAIN,
            cse=cse,
            operation_ordering=operation_ordering,
            a_ij_expr=None if a_ij is None else ir.num(a_ij),
        )
        series_body = _build_jacobi_series_body(
            build_diag(True),
            jvp_prefix,
            jvp_lines,
            mass_diag,
            _single_stage_h_eff(gamma, a_ij),
            beta=beta,
        )
    result = JACOBI_TEMPLATE.format(
        func_name=func_name,
        diag_body=indent_lines(diag_body, 12),
        series_body=indent_lines(series_body, 12),
    )
    default_timelogger.stop_event(event)
    return result


__all__ = [
    "generate_neumann_preconditioner_code",
    "generate_jacobi_preconditioner_code",
    "generate_no_preconditioner_code",
]
