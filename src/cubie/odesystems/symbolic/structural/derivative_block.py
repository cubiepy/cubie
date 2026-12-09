"""Dependent derivative rows rewritten as algebraic constraints.

Not ported. When an equation's derivative terms are an exact linear
combination of pivot equations' derivative terms, cubie replaces
that equation with the derivative-free constraint implied by that
combination.

Published Functions
-------------------
:func:`eliminate_singular_derivative_blocks`
    Replace dependent derivative rows with the implied constraints.
"""

from typing import Dict, List, Tuple

from cubie.odesystems.symbolic.engine import expr as ir
from cubie.odesystems.symbolic.structural.symbolics import (
    linear_dependencies,
    linear_expansion,
)
from cubie.odesystems.symbolic.structural.system_structure import (
    StructuralState,
)


def _derivative_rows(
    state: StructuralState,
) -> List[Tuple[int, Dict[int, ir.Expr], ir.Expr]]:
    """Collect equations linear in derivatives with known coefficients.

    Cubie returns ``(equation_index, {derivative: coeff}, remainder)``
    for each qualifying equation, sorted so cubie chooses pivots that
    reference the fewest algebraic variables first.
    """

    graph = state.graph
    unknowns = set(state.var2idx) | {state.time_symbol}
    rows = []
    for ieq in range(graph.nsrcs()):
        dvars = [
            v
            for v in graph.s_neighbors(ieq)
            if state.primal_of(v) is not None
        ]
        if not dvars:
            continue
        lhs, rhs = state.eqs[ieq]
        term = ir.sub(rhs, lhs)
        coeffs = {}
        known = True
        for v in dvars:
            a, b, islinear = linear_expansion(term, state.fullvars[v])
            if not islinear or ir.free_atoms(a) & unknowns:
                known = False
                break
            if not ir.is_zero(a):
                coeffs[v] = ir.rationalize(a)
            term = b
        if not known or not coeffs:
            continue
        rows.append((ieq, coeffs, term))
    # Pivot first: fewest algebraic reads, then not defining one.
    rows.sort(
        key=lambda row: (
            sum(_is_algebraic(state, a) for a in ir.free_atoms(row[2])),
            _is_algebraic(state, state.eqs[row[0]][0]),
        )
    )
    return rows


def _is_algebraic(state: StructuralState, node: ir.Expr) -> bool:
    """Return whether ``node`` is an unknown with no derivative."""
    index = state.var2idx.get(node)
    return (
        index is not None
        and state.derivative_of(index) is None
        and state.primal_of(index) is None
    )


def eliminate_singular_derivative_blocks(
    state: StructuralState,
    allow_symbolic: bool = False,
    allow_parameter: bool = True,
    **_ignored,
) -> List[int]:
    """Rewrite dependent derivative rows as algebraic constraints.

    Cubie eliminates dependent derivative terms using
    :func:`linear_dependencies`, gating symbolic pivots with
    ``allow_symbolic`` and ``allow_parameter``, and returns the
    indices of the rewritten equations.
    """

    rows = _derivative_rows(state)
    if len(rows) < 2:
        return []
    equations = [ieq for ieq, _, _ in rows]
    remainders = {ieq: remainder for ieq, _, remainder in rows}
    graph = state.graph
    rewritten = []

    def pivot_ok(entry: ir.Expr) -> bool:
        return state.division_permitted(
            entry, allow_symbolic, allow_parameter
        )

    dependent = linear_dependencies(
        [coeffs for _, coeffs, _ in rows], pivot_ok
    )
    for position, multipliers in dependent:
        ieq = equations[position]
        terms = [
            ir.mul(weight, remainders[equations[source]])
            for source, weight in sorted(multipliers.items())
        ]
        constraint = (ir.ZERO, ir.add(*terms))
        state.eqs[ieq] = constraint
        state.original_eqs[ieq] = constraint
        graph.set_neighbors(ieq, state.incidence(constraint))
        rewritten.append(ieq)
    return rewritten
