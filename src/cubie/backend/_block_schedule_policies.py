"""Ordering policies for the typed-IR block scheduler.

Implement pure graph scheduling policies over :class:`ScheduleNode`
records without importing the CUDA backend.
:class:`~cubie.backend._typed_block_scheduler.TypedBlockScheduler`
builds the dependency DAG and calls :func:`order_nodes` to reorder each
basic block.
"""

import heapq

__all__ = [
    "BLOCK_SCHEDULE_POLICIES",
    "ScheduleNode",
    "modeled_peak",
    "order_nodes",
]

BLOCK_SCHEDULE_POLICIES = (
    "source",
    "dfs",
    "anchor_dfs",
    "liveness",
    "longlived_dfs",
    "inject",
)


class ScheduleNode:
    """Schedulable statement record in a block dependency DAG.

    Attributes
    ----------
    index : int
        Original statement index within the movable slice of a block.
    statement_kind : str
        Name of the Numba IR statement class (such as ``"Assign"`` or
        ``"Del"``).
    defs : set[str]
        Variable names defined by the statement.
    uses : set[str]
        Variable names read by the statement.
    successors : set[int]
        Indices of nodes that must execute after this node.
    predecessors : set[int]
        Indices of nodes that must execute before this node.
    memory : tuple or None
        Optional ``(kind, root, index)`` memory classification used to
        order array accesses and barriers.
    """

    __slots__ = (
        "index",
        "statement_kind",
        "defs",
        "uses",
        "successors",
        "predecessors",
        "memory",
    )

    def __init__(self, index, statement_kind, defs, uses):
        self.index = index
        self.statement_kind = statement_kind
        self.defs = defs
        self.uses = uses
        self.successors = set()
        self.predecessors = set()
        self.memory = None

    def add_edge_to(self, after):
        """Add a dependency edge from this node to ``after``."""
        if self is after:
            return
        if after.index not in self.successors:
            self.successors.add(after.index)
            after.predecessors.add(self.index)

    @property
    def is_del(self):
        """Whether this node is a Del lifetime pin."""
        return self.statement_kind == "Del"


def modeled_peak(nodes, order, scalar_names, live_out):
    """Return the peak live scalar count across ``order``.

    Variables in ``live_out`` remain live until the end of the block.

    Parameters
    ----------
    nodes : Sequence[ScheduleNode]
        Dependency-graph nodes indexed by original statement position.
    order : Iterable[int]
        Candidate ordering of node indices.
    scalar_names : Container[str]
        Variable names counted toward scalar liveness.
    live_out : Container[str]
        Variable names that stay live past the end of the block.

    Returns
    -------
    int
        Maximum number of simultaneously live scalars along ``order``.
    """

    order = list(order)
    defined = set()
    for node in nodes:
        defined.update(
            name for name in node.defs if name in scalar_names
        )
    last_use = {}
    for position, index in enumerate(order):
        node = nodes[index]
        if node.is_del:
            continue
        for name in node.uses:
            if name in defined:
                last_use[name] = position
    live = 0
    peak = 0
    for position, index in enumerate(order):
        node = nodes[index]
        for name in node.defs:
            if name in defined:
                live += 1
        if not node.is_del:
            for name in node.uses:
                if (
                    name in defined
                    and name not in live_out
                    and last_use.get(name) == position
                ):
                    live -= 1
        peak = max(peak, live)
    return peak


def order_nodes(nodes, policy, live_out):
    """Order the dependency DAG under ``policy``.

    Parameters
    ----------
    nodes : Sequence[ScheduleNode]
        Dependency-graph nodes for one basic block.
    policy : str
        Scheduling policy name (such as ``"anchor_dfs"``, ``"dfs"``,
        ``"longlived_dfs"``, or ``"liveness"``).
    live_out : set[str] or frozenset[str]
        Variable names that stay live past the end of the block.

    Returns
    -------
    list[int] or None
        Ordered node indices, or ``None`` when the graph cannot be
        scheduled and the caller should keep source order.
    """
    if policy == "liveness":
        return _order_liveness(nodes, live_out)
    return _order_dfs(nodes, live_out, policy)


def _order_dfs(nodes, live_out, policy):
    """Order nodes in predecessor postorder.

    Under ``"anchor_dfs"``, root stores, barriers, and terminals in
    source order. Under ``"dfs"``, root terminals only. Under
    ``"longlived_dfs"``, visit roots defining ``live_out`` names first.
    """

    def is_del(index):
        return nodes[index].is_del

    def is_terminal(node):
        return not any(
            not is_del(successor) for successor in node.successors
        )

    if policy == "anchor_dfs":
        root_nodes = [
            node
            for node in nodes
            if not node.is_del
            and (
                (
                    node.memory is not None
                    and node.memory[0] in ("store", "barrier")
                )
                or is_terminal(node)
            )
        ]
    else:
        root_nodes = [
            node
            for node in nodes
            if not node.is_del and is_terminal(node)
        ]
    if policy == "longlived_dfs":

        def root_key(node):
            defines_live_out = bool(node.defs & live_out)
            return (0 if defines_live_out else 1, node.index)

        root_nodes.sort(key=root_key)
    scheduled = [False] * len(nodes)
    order = []

    for root in root_nodes:
        if scheduled[root.index]:
            continue
        stack = [(root, None)]
        while stack:
            node, iterator = stack.pop()
            if iterator is None:
                if scheduled[node.index]:
                    continue
                iterator = iter(sorted(node.predecessors))
            advanced = False
            for predecessor_index in iterator:
                if not scheduled[predecessor_index] and not is_del(
                    predecessor_index
                ):
                    stack.append((node, iterator))
                    stack.append((nodes[predecessor_index], None))
                    advanced = True
                    break
            if not advanced and not scheduled[node.index]:
                scheduled[node.index] = True
                order.append(node.index)

    return _splice_dels(nodes, order)


def _splice_dels(nodes, order):
    """Insert each ``Del`` after its last emitted predecessor."""

    position = {index: pos for pos, index in enumerate(order)}
    insertions = {}
    for node in nodes:
        if not node.is_del:
            continue
        anchor = max(
            (
                position[predecessor]
                for predecessor in node.predecessors
                if predecessor in position
            ),
            default=-1,
        )
        insertions.setdefault(anchor, []).append(node.index)
    final = list(insertions.pop(-1, ()))
    for pos, index in enumerate(order):
        final.append(index)
        final.extend(insertions.pop(pos, ()))
    if insertions or len(final) != len(nodes):
        return None
    return final


def _order_liveness(nodes, live_out):
    """Order nodes with a greedy liveness list schedule.

    Select the ready node with the lowest opened-minus-closed scalar
    delta, breaking ties by original position and re-scoring stale heap
    entries on pop.
    """

    # Count only non-Del uses; Dels chase their last use.
    remaining_uses = {}
    for node in nodes:
        if node.is_del:
            continue
        for name in node.uses:
            remaining_uses[name] = remaining_uses.get(name, 0) + 1

    def score(node):
        if node.is_del:
            return -len(nodes)
        closes = sum(
            1
            for name in node.uses
            if remaining_uses.get(name, 0) == 1
            and name not in live_out
        )
        opens = sum(
            1 for name in node.defs if name not in live_out
        )
        return opens - closes

    pending = {
        node.index: len(node.predecessors) for node in nodes
    }
    ready = [
        (score(node), node.index)
        for node in nodes
        if pending[node.index] == 0
    ]
    heapq.heapify(ready)
    order = []
    scheduled = [False] * len(nodes)
    while ready:
        stale_score, index = heapq.heappop(ready)
        if scheduled[index]:
            continue
        node = nodes[index]
        current_score = score(node)
        if current_score != stale_score:
            heapq.heappush(ready, (current_score, index))
            continue
        scheduled[index] = True
        order.append(index)
        if not node.is_del:
            for name in node.uses:
                remaining_uses[name] -= 1
        for successor_index in node.successors:
            pending[successor_index] -= 1
            if pending[successor_index] == 0:
                successor = nodes[successor_index]
                heapq.heappush(
                    ready, (score(successor), successor_index)
                )
    if len(order) != len(nodes):
        return None
    return order
