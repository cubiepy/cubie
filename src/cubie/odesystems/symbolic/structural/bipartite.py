"""Bipartite incidence graphs and matchings.

In this module, cubie defines the bipartite graph and matching types
used throughout structural simplification. Cubie indexes equations as
source vertices and variables as destination vertices using 0-based
indices.

Ported from BipartiteGraphs.jl (commit 647b6a42, v0.1.14):
``BipartiteGraph`` from ``src/bipartite_graph.jl``, ``Matching`` and
the ``Unassigned`` sentinel from ``src/matching.jl``, and
``construct_augmenting_path`` and ``maximal_matching`` from
``src/maximal_matching.jl``. The ``SelectedState`` sentinel is ported
from ModelingToolkit.jl (commit c4177c335,
``src/structural_transformation/tearing.jl``).

BipartiteGraphs.jl: Copyright (c) 2022 Aayush Sabharwal, MIT.

Published Classes
-----------------
:class:`BipartiteGraph`
    Undirected bipartite graph stored as sorted forward and backward
    adjacency lists.

:class:`Matching`
    Destination-to-source matching with an optional inverse view.

Published Functions
-------------------
:func:`maximal_matching`
    Augmenting-path maximal matching over a bipartite graph.

:func:`construct_augmenting_path`
    Single-source augmenting-path search that updates a matching.
"""

from bisect import bisect_left, insort
from typing import Callable, Iterable, Iterator, List, Optional, Union


class Unassigned:
    """Sentinel marking an unmatched vertex in a :class:`Matching`."""

    _instance = None

    def __new__(cls) -> "Unassigned":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance


class SelectedState:
    """Sentinel marking a variable chosen as a differential state."""

    _instance = None

    def __new__(cls) -> "SelectedState":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance


UNASSIGNED = Unassigned()
SELECTED_STATE = SelectedState()

MatchEntry = Union[int, Unassigned, SelectedState]

SRC = "src"
DST = "dst"


class BipartiteGraph:
    """Bipartite graph between equations (sources) and variables.

    Parameters
    ----------
    nsrcs
        Number of source vertices.
    ndsts
        Number of destination vertices.

    Notes
    -----
    Cubie keeps every adjacency list sorted so edge lookup uses
    binary search, matching BipartiteGraphs.jl.
    """

    def __init__(self, nsrcs: int, ndsts: int) -> None:
        self.fadjlist = [[] for _ in range(nsrcs)]
        self.badjlist = [[] for _ in range(ndsts)]

    @classmethod
    def _from_parts(
        cls,
        fadjlist: List[List[int]],
        badjlist: List[List[int]],
    ) -> "BipartiteGraph":
        graph = cls.__new__(cls)
        graph.fadjlist = fadjlist
        graph.badjlist = badjlist
        return graph

    def nsrcs(self) -> int:
        """Return the count of source (equation) vertices."""

        return len(self.fadjlist)

    def ndsts(self) -> int:
        """Return the count of destination (variable) vertices."""

        return len(self.badjlist)

    def invview(self) -> "BipartiteGraph":
        """Return a view with source and destination vertices swapped.

        Cubie shares the underlying adjacency lists between this
        graph and the returned view, so mutating either updates both.
        """

        return BipartiteGraph._from_parts(self.badjlist, self.fadjlist)

    def s_neighbors(self, i: int) -> List[int]:
        """Return the destinations adjacent to source ``i``."""

        return self.fadjlist[i]

    def d_neighbors(self, j: int) -> List[int]:
        """Return the sources adjacent to destination ``j``."""

        return self.badjlist[j]

    def has_edge(self, i: int, j: int) -> bool:
        """Return whether the edge ``i -> j`` exists."""

        lst = self.fadjlist[i]
        idx = bisect_left(lst, j)
        return idx < len(lst) and lst[idx] == j

    def add_edge(self, i: int, j: int) -> bool:
        """Add the edge from source ``i`` to destination ``j``.

        Cubie returns ``False`` when the edge already exists.
        """

        lst = self.fadjlist[i]
        idx = bisect_left(lst, j)
        if idx < len(lst) and lst[idx] == j:
            return False
        lst.insert(idx, j)
        insort(self.badjlist[j], i)
        return True

    def rem_edge(self, i: int, j: int) -> bool:
        """Remove the existing edge from source ``i`` to ``j``."""

        lst = self.fadjlist[i]
        del lst[bisect_left(lst, j)]
        blst = self.badjlist[j]
        del blst[bisect_left(blst, i)]
        return True

    def add_vertex(self, vert_type: str) -> int:
        """Append a vertex of ``vert_type`` and return its index."""

        if vert_type == DST:
            self.badjlist.append([])
            return len(self.badjlist) - 1
        self.fadjlist.append([])
        return len(self.fadjlist) - 1

    def set_neighbors(self, i: int, new_neighbors: Iterable[int]) -> None:
        """Replace the neighbor set of source ``i``."""

        new_sorted = sorted(set(new_neighbors))
        old_neighbors = self.fadjlist[i]
        for n in old_neighbors:
            blst = self.badjlist[n]
            idx = bisect_left(blst, i)
            if idx < len(blst) and blst[idx] == i:
                del blst[idx]
        for n in new_sorted:
            blst = self.badjlist[n]
            idx = bisect_left(blst, i)
            if not (idx < len(blst) and blst[idx] == i):
                blst.insert(idx, i)
        old_neighbors[:] = new_sorted


class Matching:
    """Matching of destination vertices to source vertices.

    Parameters
    ----------
    match
        Per-destination entries: a source index, :data:`UNASSIGNED`,
        or :data:`SELECTED_STATE`.
    inv_match
        Optional inverse (source-to-destination) entries.

    Notes
    -----
    When you assign ``matching[i] = v`` and an inverse list is
    stored, cubie updates ``inv_match[v] = i`` and unassigns any
    destination previously matched to ``v``.
    """

    def __init__(
        self,
        match: Union[int, List[MatchEntry]],
        inv_match: Optional[List[MatchEntry]] = None,
    ) -> None:
        if isinstance(match, int):
            match = [UNASSIGNED] * match
        self.match = match
        self.inv_match = inv_match

    def __len__(self) -> int:
        return len(self.match)

    def __iter__(self) -> Iterator[MatchEntry]:
        return iter(self.match)

    def __getitem__(self, i: int) -> MatchEntry:
        return self.match[i]

    def __setitem__(self, i: int, v: MatchEntry) -> None:
        if self.inv_match is not None:
            oldv = self.match[i]
            if isinstance(v, int) and 0 <= v < len(self.inv_match):
                iv = self.inv_match[v]
                if isinstance(iv, int):
                    self.match[iv] = UNASSIGNED
            if isinstance(oldv, int):
                self.inv_match[oldv] = UNASSIGNED
            if isinstance(v, int):
                while len(self.inv_match) < v + 1:
                    self.inv_match.append(UNASSIGNED)
                self.inv_match[v] = i
        self.match[i] = v

    def push(self, v: MatchEntry) -> None:
        """Append a destination entry holding sentinel ``v``."""

        self.match.append(v)

    def copy(self) -> "Matching":
        """Return an independent copy with unshared backing lists."""

        inv = None if self.inv_match is None else list(self.inv_match)
        return Matching(list(self.match), inv)

    def complete(self, n: Optional[int] = None) -> "Matching":
        """Return a matching with its inverse populated.

        Parameters
        ----------
        n
            Length of the inverse list. When ``None`` (default),
            cubie sizes the list to one more than the largest matched
            source index.
        """

        if self.inv_match is not None:
            return self
        if n is None:
            n = 0
            for entry in self.match:
                if isinstance(entry, int):
                    n = max(n, entry + 1)
        inv_match = [UNASSIGNED] * n
        for i, entry in enumerate(self.match):
            if isinstance(entry, int):
                inv_match[entry] = i
        return Matching(list(self.match), inv_match)

    def invview(self) -> "Matching":
        """Return a view with forward and inverse entries swapped.

        Cubie shares the underlying lists between this matching and
        the returned view.
        """

        return Matching(self.inv_match, self.match)


def construct_augmenting_path(
    matching: Matching,
    graph: BipartiteGraph,
    vsrc: int,
    dstfilter: Callable[[int], bool],
    dcolor: Optional[List[bool]] = None,
    scolor: Optional[List[bool]] = None,
) -> bool:
    """Search for an augmenting path from source ``vsrc``.

    When cubie finds a path, cubie updates ``matching`` along that
    path and returns ``True``. You can pass ``dcolor`` and ``scolor``
    to track visited destination and source vertices, or leave
    ``scolor`` as ``None`` when you do not need equation coloring.

    Notes
    -----
    Cubie uses an explicit stack rather than recursion while
    preserving the two-phase visit order of BipartiteGraphs.jl: for
    each source, cubie checks for an unassigned destination first and
    then explores colored alternatives depth-first.
    """

    if dcolor is None:
        dcolor = [False] * graph.ndsts()
    if scolor is not None:
        scolor[vsrc] = True

    for vdst in graph.s_neighbors(vsrc):
        if dstfilter(vdst) and matching[vdst] is UNASSIGNED:
            matching[vdst] = vsrc
            return True

    # Depth-first exploration of already-matched destinations. Each
    # stack frame is (vsrc, neighbor_iterator, vdst_pending) where
    # vdst_pending is the destination whose reassignment depends on
    # the child frame's success.
    stack = [(vsrc, iter(graph.s_neighbors(vsrc)), None)]
    while stack:
        cur_src, nbr_iter, _ = stack[-1]
        advanced = False
        for vdst in nbr_iter:
            if not (dstfilter(vdst) and not dcolor[vdst]):
                continue
            dcolor[vdst] = True
            matched_src = matching[vdst]
            if scolor is not None:
                scolor[matched_src] = True
            # Phase 1 for the child: unassigned destination?
            found = False
            for child_dst in graph.s_neighbors(matched_src):
                if (
                    dstfilter(child_dst)
                    and matching[child_dst] is UNASSIGNED
                ):
                    matching[child_dst] = matched_src
                    found = True
                    break
            if found:
                matching[vdst] = cur_src
                # Unwind: propagate success up the stack.
                stack.pop()
                while stack:
                    parent_src, _, parent_dst = stack.pop()
                    matching[parent_dst] = parent_src
                return True
            stack[-1] = (cur_src, nbr_iter, vdst)
            stack.append(
                (matched_src, iter(graph.s_neighbors(matched_src)), None)
            )
            advanced = True
            break
        if not advanced:
            stack.pop()
            if stack:
                cur = stack[-1]
                stack[-1] = (cur[0], cur[1], None)
    return False


def _always_true(_x: int) -> bool:
    return True


def maximal_matching(
    graph: BipartiteGraph,
    dstfilter: Callable[[int], bool] = _always_true,
) -> Matching:
    """Construct a maximal matching of destinations to sources.

    Cubie skips any destination rejected by ``dstfilter`` and sizes
    the returned matching to ``max(nsrcs, ndsts)`` entries, matching
    BipartiteGraphs.jl.
    """

    matching = Matching(max(graph.nsrcs(), graph.ndsts()))
    dcolor = [False] * graph.ndsts()
    for vsrc in range(graph.nsrcs()):
        for i in range(len(dcolor)):
            dcolor[i] = False
        construct_augmenting_path(matching, graph, vsrc, dstfilter, dcolor)
    return matching
