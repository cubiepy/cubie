"""Directed views of bipartite graphs and supporting digraph algorithms.

In this module, cubie defines matching-oriented directed views of a
bipartite graph, strongly connected component ordering, and the
incremental cycle tracker that cubie uses during tearing to keep
solved-equation dependency graphs acyclic.

``DiCMOBiGraphT`` and ``DiCMOBiGraphF`` are ported from
BipartiteGraphs.jl (commit 647b6a42, v0.1.14, ``src/dicmobigraph.jl``,
``DiCMOBiGraph``). Ported from Graphs.jl (commit dffc7a64, v1.15.0):
``tarjan_scc`` from ``src/connectivity.jl``
(``strongly_connected_components_tarjan``), and
``IncrementalCycleTracker`` and ``_TransactionalList`` from
``src/cycles/incremental.jl`` (``DenseGraphICT_BFGT_N``,
``TransactionalVector``). ``find_var_sccs`` and
``toposort_equations`` are ported from ModelingToolkit.jl (commit
c4177c335, ``src/structural_transformation/utils.jl``,
``find_var_sccs``, and
``src/structural_transformation/symbolics_tearing.jl``,
``get_sorted_scc``), ordered with the engine's depth-first
:func:`~cubie.odesystems.symbolic.engine.assignments.dfs_order`.

BipartiteGraphs.jl: Copyright (c) 2022 Aayush Sabharwal, MIT.
Graphs.jl: Copyright (c) 2015 Seth Bromberger and other contributors,
BSD-2-Clause.

Published Classes
-----------------
:class:`DiCMOBiGraphT`
    Transposed matching-oriented view with variable vertices.

:class:`DiCMOBiGraphF`
    Untransposed matching-oriented view with equation vertices.

:class:`IncrementalCycleTracker`
    Incremental cycle detector with transactional level rollback.

Published Functions
-------------------
:func:`find_var_sccs`
    Compute topologically sorted variable SCCs induced by a matching.

:func:`toposort_equations`
    Order equations for evaluation in a :class:`DiCMOBiGraphF`.
"""

from typing import Callable, Dict, Hashable, Iterable, Iterator, List
from typing import Optional, Sequence

from cubie.odesystems.symbolic.engine.assignments import dfs_order
from cubie.odesystems.symbolic.structural.bipartite import (
    BipartiteGraph,
    Matching,
)


class DiCMOBiGraphT:
    """Directed, contracted, matching-oriented view over variables.

    Vertices are the destination (variable) vertices of ``graph``. An
    edge ``u -> v`` is present when ``matching[v]`` is an equation
    containing ``u`` (with ``u != v``), meaning you need ``u`` to
    solve the matched equation for ``v``.

    Parameters
    ----------
    graph
        Complete bipartite incidence graph.
    matching
        Destination-to-source matching orienting the graph. You must
        populate its inverse before calling :meth:`outneighbors`.
    """

    def __init__(
        self, graph: BipartiteGraph, matching: Optional[Matching] = None
    ) -> None:
        self.graph = graph
        if matching is None:
            matching = Matching(graph.ndsts())
        self.matching = matching

    def nv(self) -> int:
        """Return the count of variable vertices in this view."""

        return self.graph.ndsts()

    def inneighbors(self, v: int) -> Iterator[int]:
        """Yield other variables in the matched equation of ``v``."""

        eq = self.matching[v]
        if not isinstance(eq, int):
            return
        for w in self.graph.s_neighbors(eq):
            if w != v:
                yield w

    def outneighbors(self, v: int) -> Iterator[int]:
        """Yield variables whose matched equation contains ``v``."""

        inv = self.matching.inv_match
        for eq in self.graph.d_neighbors(v):
            if eq < len(inv):
                w = inv[eq]
                if isinstance(w, int) and w != v:
                    yield w


class DiCMOBiGraphF:
    """Directed, contracted, matching-oriented view over equations.

    Vertices are the source (equation) vertices of ``graph``. An edge
    ``e -> e2`` is present when ``e`` contains a variable matched to
    ``e2``, meaning you must evaluate ``e2`` before ``e``.
    """

    def __init__(self, graph: BipartiteGraph, matching: Matching) -> None:
        self.graph = graph
        self.matching = matching

    def outneighbors(self, e: int) -> Iterator[int]:
        """Yield equations matched to variables in ``e``."""

        for v in self.graph.s_neighbors(e):
            e2 = self.matching[v]
            if isinstance(e2, int) and e2 != e:
                yield e2


def tarjan_scc(
    n: int, outneighbors: Callable[[int], Iterable[int]]
) -> List[List[int]]:
    """Compute strongly connected components via iterative Tarjan.

    Parameters
    ----------
    n
        Number of vertices, labelled ``0..n-1``.
    outneighbors
        Callable returning an iterable of a vertex's out-neighbors.

    Returns
    -------
    list[list[int]]
        Components in reverse topological order (with every cross-
        component edge directed from a later component to an earlier
        component), matching Graphs.jl.
    """

    index = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack = []
    sccs = []
    counter = [0]

    for root in range(n):
        if index[root] != -1:
            continue
        work = [(root, iter(outneighbors(root)))]
        index[root] = lowlink[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        on_stack[root] = True
        while work:
            v, nbr_iter = work[-1]
            advanced = False
            for w in nbr_iter:
                if index[w] == -1:
                    index[w] = lowlink[w] = counter[0]
                    counter[0] += 1
                    stack.append(w)
                    on_stack[w] = True
                    work.append((w, iter(outneighbors(w))))
                    advanced = True
                    break
                if on_stack[w]:
                    lowlink[v] = min(lowlink[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[v])
            if lowlink[v] == index[v]:
                component = []
                while True:
                    w = stack.pop()
                    on_stack[w] = False
                    component.append(w)
                    if w == v:
                        break
                sccs.append(component)
    return sccs


def _dependencies_first(
    nodes: Sequence[Hashable],
    dependencies: Dict[Hashable, List[Hashable]],
) -> List[Hashable]:
    """Order ``nodes`` so each node follows its ``dependencies``.

    Cubie visits roots (nodes with no consumers) in ``nodes`` order
    using the engine's depth-first
    :func:`~cubie.odesystems.symbolic.engine.assignments.dfs_order`.
    """

    consumers = {}
    for node in nodes:
        for dependency in dependencies[node]:
            consumers.setdefault(dependency, []).append(node)
    return dfs_order(nodes, dependencies, consumers)


def find_var_sccs(
    graph: BipartiteGraph, assign: Optional[Matching] = None
) -> List[List[int]]:
    """Return variable SCCs of the matching digraph in BLT order.

    Parameters
    ----------
    graph
        Complete bipartite incidence graph.
    assign
        Matching orienting the graph. When ``None``, cubie assumes
        variable ``i`` is matched to equation ``i``.

    Returns
    -------
    list[list[int]]
        SCCs sorted in topological order so every dependency of a
        component is solved in an earlier component, with each
        component sorted ascending.
    """

    if assign is None:
        matching = Matching(list(range(graph.nsrcs())))
        matching = matching.complete(graph.nsrcs())
    else:
        matching = assign
    cmog = DiCMOBiGraphT(graph, matching)
    sccs = tarjan_scc(cmog.nv(), cmog.outneighbors)

    assignment = [0] * cmog.nv()
    for i, component in enumerate(sccs):
        for v in component:
            assignment[v] = i
    dependencies = {
        i: sorted(
            {
                assignment[u]
                for v in component
                for u in cmog.inneighbors(v)
            }
            - {i}
        )
        for i, component in enumerate(sccs)
    }
    order = _dependencies_first(range(len(sccs)), dependencies)
    return [sorted(sccs[i]) for i in order]


def toposort_equations(
    dig: DiCMOBiGraphF, eqs: List[int]
) -> List[int]:
    """Order ``eqs`` for evaluation in the subgraph of ``dig``.

    When ``dig`` has an edge ``e -> e2``, you must evaluate ``e2``
    before ``e``. Cubie returns ``eqs`` ordered so every equation
    follows the equations it relies on. The induced subgraph must be
    acyclic.
    """

    eq_set = set(eqs)
    dependencies = {
        e: sorted({e2 for e2 in dig.outneighbors(e) if e2 in eq_set})
        for e in eqs
    }
    return _dependencies_first(eqs, dependencies)


class _TransactionalList:
    """List with a single revert checkpoint (ported from Graphs.jl)."""

    def __init__(self, values: List[int]) -> None:
        self.values = values
        self.log = []

    def __getitem__(self, i: int) -> int:
        return self.values[i]

    def __setitem__(self, i: int, val: int) -> None:
        self.log.append((i, self.values[i]))
        self.values[i] = val

    def commit(self) -> None:
        self.log.clear()

    def revert(self) -> None:
        for i, val in reversed(self.log):
            self.values[i] = val
        self.log.clear()


class IncrementalCycleTracker:
    """Incremental cycle detector for a growing DAG (BFGT Alg. N).

    Cubie wraps a :class:`DiCMOBiGraphT` whose edges are induced by
    its matching. Through :meth:`add_edge_checked`, cubie tests
    whether a batch of edges sharing a destination keeps the graph
    acyclic, committing the updated levels and calling your update
    callback if so, or rolling back the levels otherwise.

    Parameters
    ----------
    graph
        Matching-oriented digraph to track.

    Notes
    -----
    Cubie implements only the ``dir = :in`` orientation used during
    tearing, where edge batches share a destination vertex and cycle
    checks walk in-neighbors.
    """

    def __init__(self, graph: DiCMOBiGraphT) -> None:
        self.graph = graph
        self.levels = _TransactionalList([0] * graph.nv())

    def add_edge_checked(
        self,
        apply_fn: Callable[[DiCMOBiGraphT], None],
        srcs: Iterable[int],
        dst: int,
    ) -> bool:
        """Try to add ``src -> dst`` edges for every ``src``.

        When adding the edges keeps the graph acyclic, cubie commits
        the updated levels, calls ``apply_fn(graph)``, and returns
        ``True``. Otherwise cubie rolls back the levels, leaves the
        graph unchanged, and returns ``False``.
        """

        g = self.graph
        levels = self.levels
        worklist = []
        # In the :in orientation the level inequality is checked with
        # the roles of source and destination swapped.
        for w in srcs:
            v = dst
            if levels[v] < levels[w]:
                continue
            levels[w] = levels[v] + 1
            worklist.append((v, w))
        idx = 0
        while idx < len(worklist):
            x, y = worklist[idx]
            idx += 1
            xlevel = levels[x]
            ylevel = levels[y]
            if xlevel >= ylevel:
                ylevel = xlevel + 1
                levels[y] = ylevel
            elif ylevel > xlevel + 1:
                continue
            for z in g.inneighbors(y):
                if z == dst:
                    levels.revert()
                    return False
                if ylevel >= levels[z]:
                    levels[z] = ylevel + 1
                    worklist.append((y, z))
        levels.commit()
        apply_fn(g)
        return True
