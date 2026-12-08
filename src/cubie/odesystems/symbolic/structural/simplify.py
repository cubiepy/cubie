"""Structural simplification pipeline driver.

In this module, cubie runs singular derivative-block removal,
perfect-alias elimination, trivial tearing, integer-linear alias
elimination (singularity removal), consistency checking, Pantelides
index reduction with dummy-derivative state selection, tearing, and
reassembly into an explicit ODE or semi-explicit mass-matrix DAE.

Cubie follows the continuous-system pipeline of ModelingToolkit.jl
(commit a2b6dc56, ``src/systems/systemstructure.jl``,
``_mtkcompile!`` and ``_mtkcompile_worker!``).
``_pantelides_reassemble_state`` is ported from the same commit
(``src/structural_transformation/pantelides.jl``,
``pantelides_reassemble``), and ``_integer_jacobian`` is ported from
the integer Jacobian of ``dummy_derivative`` in the same commit
(``src/structural_transformation/symbolics_tearing.jl``).

Published Functions
-------------------
:func:`structural_simplify`
    Run the full pipeline on a
    :class:`~cubie.odesystems.symbolic.structural.StructuralState`.
"""

import warnings
from typing import Dict, List, Optional

from cubie.odesystems.symbolic.engine import expr as ir
from cubie.odesystems.symbolic.structural.alias_elimination import (
    alias_elimination,
    eliminate_perfect_aliases,
    trivial_tearing,
)
from cubie.odesystems.symbolic.structural.bipartite import (
    BipartiteGraph,
    Matching,
    maximal_matching,
)
from cubie.odesystems.symbolic.structural.consistency import (
    check_consistency,
)
from cubie.odesystems.symbolic.structural.derivative_block import (
    eliminate_singular_derivative_blocks,
)
from cubie.odesystems.symbolic.structural.dummy_derivatives import (
    _tear_with_dummies,
    dummy_derivative_graph,
)
from cubie.odesystems.symbolic.structural.errors import raise_unmatched
from cubie.odesystems.symbolic.structural.pantelides import pantelides
from cubie.odesystems.symbolic.structural.reassemble import (
    SimplifiedSystem,
    default_reassemble,
)
from cubie.odesystems.symbolic.structural.singularity_removal import (
    get_new_mm,
)
from cubie.odesystems.symbolic.structural.system_structure import (
    MAX_INTEGER_COEFFICIENT,
    StructuralState,
)


def _integer_jacobian(state: StructuralState):
    """Build an integer Jacobian callback for rank checks."""

    def jac(
        eq_idxs: List[int], var_idxs: List[int]
    ) -> Optional[List[List[int]]]:
        rows = []
        for e in eq_idxs:
            rhs = state.eqs[e][1]
            row = []
            for v in var_idxs:
                entry = ir.diff(
                    rhs,
                    state.fullvars[v],
                    derivative_names=state.derivative_names,
                )
                value = ir.int_value(entry)
                if value is None or abs(value) > MAX_INTEGER_COEFFICIENT:
                    return None
                row.append(value)
            rows.append(row)
        return rows

    return jac


def _pantelides_reassemble_state(
    state: StructuralState, var_eq_matching: Matching
) -> StructuralState:
    """Rebuild a structural state after bare Pantelides index reduction.

    Cubie keeps the matched equation for each highest-differentiated
    variable and builds a fresh :class:`StructuralState` from those
    equations.
    """

    matched_eqs = sorted(
        {
            e
            for e in var_eq_matching
            if isinstance(e, int)
        }
    )
    new_eqs = [state.eqs[e] for e in matched_eqs]
    priorities = {
        state.fullvars[i]: state.state_priorities[i]
        for i in range(len(state.fullvars))
    }
    return StructuralState(
        new_eqs,
        state.registry,
        state.known_symbols - {state.time_symbol},
        state.time_symbol,
        derivative_names=state.derivative_names,
        drivers=state.drivers,
        state_priorities=priorities,
        irreducibles=state.irreducibles,
    )


def _check_algebraic_block(result: SimplifiedSystem) -> None:
    """Verify that cubie can pair each algebraic state with a residual.

    Because cubie's DAE solvers require one residual equation per
    algebraic state under a singular mass matrix, cubie matches
    residuals to algebraic states one to one through the states
    referenced directly or via observed assignments.

    Raises
    ------
    ExtraEquationsSystemError
        When extra residual equations remain unpaired.
    ExtraVariablesSystemError
        When algebraic states remain without a paired residual.
    InvalidSystemError
        When both unpaired residuals and unpaired algebraic states
        remain.
    """

    residuals = result.residuals
    algebraic_states = result.algebraic_states
    state_index = {s: i for i, s in enumerate(algebraic_states)}
    reached = {}
    for lhs, rhs in result.observed:
        reached[lhs] = _reached_states(rhs, state_index, reached)
    graph = BipartiteGraph(len(residuals), len(algebraic_states))
    for i, residual in enumerate(residuals):
        graph.set_neighbors(
            i, _reached_states(residual, state_index, reached)
        )
    matching = maximal_matching(graph)
    matched_rows = {r for r in matching if isinstance(r, int)}
    extra_rows = [
        f"0 ~ {residual}"
        for i, residual in enumerate(residuals)
        if i not in matched_rows
    ]
    extra_states = [
        str(s)
        for i, s in enumerate(algebraic_states)
        if not isinstance(matching[i], int)
    ]
    counts = []
    if extra_rows:
        counts.append(
            f"{len(extra_rows)} residual equations determine no "
            "algebraic state"
        )
    if extra_states:
        counts.append(
            f"{len(extra_states)} algebraic states have no residual "
            "equation"
        )
    raise_unmatched(
        "The algebraic equations do not pair one to one: "
        + " and ".join(counts)
        + ".",
        extra_rows,
        extra_states,
    )


def _reached_states(
    expr: ir.Expr,
    state_index: Dict[ir.Sym, int],
    reached: Dict[ir.Sym, List[int]],
) -> List[int]:
    """Return sorted algebraic-state indices referenced by ``expr``."""

    indices = set()
    for atom in ir.free_atoms(expr):
        if atom in state_index:
            indices.add(state_index[atom])
        else:
            indices.update(reached.get(atom, ()))
    return sorted(indices)


def structural_simplify(
    state: StructuralState,
    fully_determined: bool = True,
    dummy_derivative: bool = True,
    consistency_check: bool = True,
    conservative: bool = False,
    allow_symbolic: bool = False,
    allow_parameter: bool = True,
) -> SimplifiedSystem:
    """Simplify and tear a symbolic ODE or DAE system.

    Cubie eliminates singular derivative blocks, aliases, and trivial
    equations, checks structural consistency, reduces higher-index
    constraints, selects differential states, tears coupled algebraic
    loops, and reassembles an explicit ODE or a semi-explicit index-1
    DAE. You can pass keyword arguments for this function through the
    ``simplify_options`` parameter of
    :func:`~cubie.odesystems.create_ODE_system`.

    Parameters
    ----------
    state
        Structural state to simplify. Cubie mutates ``state`` in
        place.
    fully_determined
        When ``True`` (default), cubie requires matching equation and
        unknown counts and runs consistency checks and index
        reduction. When ``False``, cubie skips consistency checks and
        index reduction and runs tearing only, while still checking
        that any remaining algebraic states pair one to one with
        residual equations.
    dummy_derivative
        When ``True`` (default), cubie uses dummy-derivative state
        selection during index reduction. When ``False``, cubie runs
        bare Pantelides index reduction and rebuilds the structural
        state before tearing.
    consistency_check
        When ``True`` (default) and ``fully_determined`` is ``True``,
        cubie checks that the system is balanced and structurally
        nonsingular before state selection.
    conservative
        When ``True``, cubie restricts tearing and integer-linear
        elimination to terms whose numeric coefficient is ``1`` or
        ``-1``. Defaults to ``False``.
    allow_symbolic
        When ``True``, cubie allows symbolic division by expressions
        containing unknowns when solving equations explicitly.
        Defaults to ``False``.
    allow_parameter
        When ``True`` (default), cubie allows symbolic division by
        expressions containing only known parameters, drivers, and
        time when solving equations explicitly.

    Returns
    -------
    SimplifiedSystem
        Simplified differential equations, algebraic residuals, and
        topologically sorted observed assignments.

    Raises
    ------
    InvalidSystemError
        When the system is structurally singular or leaves both
        unpaired residuals and unpaired algebraic states.
    ExtraEquationsSystemError
        When the system has more equations than unknowns, or leaves
        unpaired residual equations.
    ExtraVariablesSystemError
        When the system has more unknowns than equations, or leaves
        unpaired algebraic states.
    """

    solve_kwargs = {
        "allow_symbolic": allow_symbolic,
        "allow_parameter": allow_parameter,
        "conservative": conservative,
    }

    eliminate_singular_derivative_blocks(state, **solve_kwargs)
    # Two-phase alias elimination (MTK pattern): the first call
    # clears obvious aliases before the integer-linear pass and its
    # return maps are not needed; the second call catches aliases
    # newly exposed by alias_elimination, and its maps rebase mm.
    eliminate_perfect_aliases(state, **solve_kwargs)
    trivial_tearing(state)
    mm = alias_elimination(state, **solve_kwargs)
    old_to_new_eq, old_to_new_var = eliminate_perfect_aliases(
        state, **solve_kwargs
    )
    mm = get_new_mm(old_to_new_eq, old_to_new_var, mm)
    state.mm = mm

    if consistency_check and fully_determined:
        check_consistency(state)

    if fully_determined and not dummy_derivative:
        # Alias elimination rewrites integer-linear differential
        # equations to 0 ~ f, so they cannot be told apart from
        # their derivatives; only highest-order matches are kept.
        var_eq_matching = pantelides(state, **solve_kwargs)
        state = _pantelides_reassemble_state(state, var_eq_matching)
        state.mm = alias_elimination(state, **solve_kwargs)

    if fully_determined:
        tearing_result = dummy_derivative_graph(
            state,
            _integer_jacobian(state),
            state_priority=lambda v: state.state_priorities[v],
            **solve_kwargs,
        )
    else:
        tearing_result = _tear_with_dummies(state, set(), **solve_kwargs)
    result = default_reassemble(state, tearing_result, fully_determined)

    if not fully_determined:
        # No balance check ran, so the result can be unbalanced.
        _check_algebraic_block(result)
    elif len(result.residuals) != len(result.algebraic_states):
        # A singular tearing solve leaves its variable unsolved.
        warnings.warn(
            f"{len(result.residuals)} residual equations for "
            f"{len(result.algebraic_states)} algebraic states; the "
            "system is not fully determined"
        )
    return result
