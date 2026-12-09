"""Modia tearing.

Ported from ModelingToolkit.jl (commit c4177c335):
``free_equations`` and ``TearingResult`` from
``src/structural_transformation/tearing.jl``, and ``try_assign_eq``,
``try_assign_eq_vars`` (``try_assign_eq!``), ``tear_equations``
(``tearEquations!``), ``tear_graph_block_modia``
(``tear_graph_block_modia!``), ``build_var_eq_matching`` and
``ModiaTearing`` from
``src/structural_transformation/bipartite_tearing/modia_tearing.jl``,
which ModelingToolkit.jl takes from Modia.jl.

Modia.jl: Copyright (c) 2017-2018 ModiaSim developers, MIT.

Published Classes
-----------------
:class:`TearingResult`
    Container storing the torn matching, pre-tearing matching,
    variable SCCs, and equations left unmatched before tearing.

:class:`ModiaTearing`
    Run Modia tearing over each variable SCC of an incidence graph.

Published Functions
-------------------
:func:`free_equations`
    Return equations not matched to any filtered variable.
"""

from typing import Callable, Iterable, List, Optional, Set, Tuple

from cubie.odesystems.symbolic.structural.bipartite import (
    UNASSIGNED,
    BipartiteGraph,
    Matching,
    _always_true,
    maximal_matching,
)
from cubie.odesystems.symbolic.structural.digraph import (
    DiCMOBiGraphT,
    IncrementalCycleTracker,
    find_var_sccs,
)


def free_equations(
    graph: BipartiteGraph,
    vars_scc: List[List[int]],
    var_eq_matching: Matching,
    varfilter: Callable[[int], bool],
) -> List[int]:
    """Return equations unmatched to any variable passing ``varfilter``.

    Parameters
    ----------
    graph
        Incidence graph of equations and variables.
    vars_scc
        Variable SCCs.
    var_eq_matching
        Variable-to-equation matching.
    varfilter
        Predicate selecting variables whose matches count.

    Returns
    -------
    list[int]
        Unmatched equation indices in ascending order.
    """

    seen_eqs = [False] * graph.nsrcs()
    for scc in vars_scc:
        for var in scc:
            if not varfilter(var):
                continue
            ieq = var_eq_matching[var]
            if isinstance(ieq, int):
                seen_eqs[ieq] = True
    return [eq for eq, seen in enumerate(seen_eqs) if not seen]


class TearingResult:
    """Result container produced by tearing an incidence graph.

    Parameters
    ----------
    var_eq_matching
        Torn matching: differential variables are marked with
        ``SELECTED_STATE``, solved variables are matched to their
        solving equation, and torn algebraic variables are marked
        with ``UNASSIGNED``.
    full_var_eq_matching
        Maximal matching before tearing, used to compute
        ``var_sccs``.
    var_sccs
        Variable SCCs in dependency order.
    free_eqs
        Equation indices left unmatched by ``full_var_eq_matching``,
        in ascending order.
    """

    def __init__(
        self,
        var_eq_matching: Matching,
        full_var_eq_matching: Matching,
        var_sccs: List[List[int]],
        free_eqs: List[int],
    ) -> None:
        self.var_eq_matching = var_eq_matching
        self.full_var_eq_matching = full_var_eq_matching
        self.var_sccs = var_sccs
        self.free_eqs = free_eqs


def try_assign_eq(ict: IncrementalCycleTracker, vj: int, eq: int) -> bool:
    """Match ``vj`` to ``eq`` unless that closes a cycle.

    Returns
    -------
    bool
        Whether the assignment was made.
    """

    graph = ict.graph

    def assign(g: DiCMOBiGraphT) -> None:
        g.matching[vj] = eq

    return ict.add_edge_checked(
        assign,
        (v for v in graph.graph.s_neighbors(eq) if v != vj),
        vj,
    )


def try_assign_eq_vars(
    ict: IncrementalCycleTracker,
    variables: Iterable[int],
    v_active: Set[int],
    eq: int,
    condition: Callable[[int], bool] = _always_true,
) -> bool:
    """Match ``eq`` to the first acyclic eligible variable.

    Cubie treats a variable as eligible when it is in ``v_active``,
    unmatched, and accepted by ``condition``.

    Returns
    -------
    bool
        Whether an assignment was made.
    """

    graph = ict.graph
    for vj in variables:
        if not (
            vj in v_active
            and graph.matching[vj] is UNASSIGNED
            and condition(vj)
        ):
            continue
        if try_assign_eq(ict, vj, eq):
            return True
    return False


def tear_equations(
    ict: IncrementalCycleTracker,
    solvable_adjacency: List[List[int]],
    eqs: List[int],
    v_active: Set[int],
    isder: Optional[Callable[[int], bool]],
) -> IncrementalCycleTracker:
    """Greedily match equations to solvable variables.

    Cubie assigns equations with a single solvable variable first.
    When ``isder`` is given and an equation has an eligible
    differentiated variable, cubie matches that equation only to a
    differentiated variable.

    Parameters
    ----------
    ict
        Cycle tracker over the variable digraph being matched.
    solvable_adjacency
        Solvable variables of each equation.
    eqs
        Equations to assign.
    v_active
        Variables that cubie may assign.
    isder
        Predicate marking differentiated variables, or ``None``.

    Returns
    -------
    IncrementalCycleTracker
        Updated ``ict`` with extended matching.
    """

    check_der = isder is not None
    has_der = [False]

    def isder_seen(v: int) -> bool:
        r = isder(v)
        has_der[0] |= r
        return r

    for only_single_solvable in (True, False):
        for eq in eqs:
            vs = solvable_adjacency[eq]
            if (len(vs) == 1) != only_single_solvable:
                continue
            if check_der:
                # Only consider differentiated variables when the
                # equation has any.
                try_assign_eq_vars(ict, vs, v_active, eq, isder_seen)
                if has_der[0]:
                    has_der[0] = False
                    continue
            try_assign_eq_vars(ict, vs, v_active, eq)
    return ict


def tear_graph_block_modia(
    var_eq_matching: Matching,
    ict: IncrementalCycleTracker,
    solvable_graph: BipartiteGraph,
    eqs: List[int],
    variables: Set[int],
    isder: Optional[Callable[[int], bool]],
) -> None:
    """Tear one block and copy its variable matches.

    Parameters
    ----------
    var_eq_matching
        Matching updated with the torn assignment of ``variables``.
    ict
        Cycle tracker over the variable digraph being matched.
    solvable_graph
        Solvability graph of the system.
    eqs
        Equations of the block.
    variables
        Variables of the block.
    isder
        Predicate marking differentiated variables, or ``None``.
    """

    tear_equations(ict, solvable_graph.fadjlist, eqs, variables, isder)
    for var in sorted(variables):
        var_eq_matching[var] = ict.graph.matching[var]


def build_var_eq_matching(
    graph: BipartiteGraph,
    varfilter: Callable[[int], bool],
) -> Tuple[Matching, int]:
    """Build a completed maximal matching of filtered variables.

    Returns
    -------
    tuple[Matching, int]
        Completed matching and its length.
    """

    var_eq_matching = maximal_matching(graph, varfilter)
    matching_len = max(
        len(var_eq_matching),
        max(
            (x + 1 for x in var_eq_matching if isinstance(x, int)),
            default=0,
        ),
    )
    return var_eq_matching.complete(matching_len), matching_len


class ModiaTearing:
    """Run Modia tearing over each variable SCC.

    Parameters
    ----------
    isder
        Predicate marking differentiated variables, or ``None``. When
        an equation has a solvable differentiated variable, cubie
        matches it only to differentiated variables.
    varfilter
        Predicate selecting variables that cubie may solve for.
    """

    def __init__(
        self,
        isder: Optional[Callable[[int], bool]] = None,
        varfilter: Callable[[int], bool] = _always_true,
    ) -> None:
        self.isder = isder
        self.varfilter = varfilter

    def __call__(
        self, graph: BipartiteGraph, solvable_graph: BipartiteGraph
    ) -> TearingResult:
        """Tear the incidence ``graph`` along its ``solvable_graph``."""

        isder = self.isder
        varfilter = self.varfilter
        var_eq_matching, matching_len = build_var_eq_matching(
            graph, varfilter
        )
        full_var_eq_matching = var_eq_matching.copy()
        var_sccs = find_var_sccs(graph, var_eq_matching)
        vargraph = DiCMOBiGraphT(graph, Matching(matching_len))
        ict = IncrementalCycleTracker(vargraph)

        ieqs = []
        filtered_vars = set()
        free_eqs = free_equations(graph, var_sccs, var_eq_matching, varfilter)
        is_overdetermined = len(free_eqs) > 0
        for scc in var_sccs:
            for var in scc:
                if varfilter(var):
                    filtered_vars.add(var)
                    if var_eq_matching[var] is not UNASSIGNED:
                        ieqs.append(var_eq_matching[var])
                var_eq_matching[var] = UNASSIGNED
            tear_graph_block_modia(
                var_eq_matching,
                ict,
                solvable_graph,
                ieqs,
                filtered_vars,
                isder,
            )
            # Keep the block's assignments when free equations may
            # close loops through it.
            if not is_overdetermined:
                for var in scc:
                    vargraph.matching[var] = UNASSIGNED
            ieqs = []
            filtered_vars = set()
        if is_overdetermined:
            free_vars = {
                v
                for v, x in enumerate(var_eq_matching)
                if not isinstance(x, int)
            }
            tear_graph_block_modia(
                var_eq_matching,
                ict,
                solvable_graph,
                free_eqs,
                free_vars,
                isder,
            )

        return TearingResult(
            var_eq_matching, full_var_eq_matching, var_sccs, free_eqs
        )
