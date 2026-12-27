"""Simple graphs with integer IDs and insertion-ordered neighbor maps."""

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from heapq import heappop, heappush
from types import MappingProxyType


class Graph:
    """An edge has one positive weight. Reinserting it updates that weight."""

    def __init__(self, size: int, *, directed: bool = False):
        if type(size) is not int or size < 1:
            raise ValueError("Expected a positive integer number of nodes.")
        self._rows: list[dict[int, float]] = [{} for _ in range(size)]
        self._directed = directed

    @property
    def directed(self) -> bool:
        return self._directed

    @property
    def nodes(self) -> range:
        return range(len(self._rows))

    def _check(self, node: int) -> None:
        if type(node) is not int or node not in self.nodes:
            raise ValueError("Node ID is outside the graph.")

    def connect(self, source: int, target: int, weight: float = 1.0) -> None:
        self._check(source)
        self._check(target)
        if source == target:
            raise ValueError("Use the propagation option to include self messages.")
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Edge weights must be positive and finite.")
        self._rows[source][target] = float(weight)
        if not self.directed:
            self._rows[target][source] = float(weight)

    def neighbors(self, node: int) -> Mapping[int, float]:
        self._check(node)
        return MappingProxyType(self._rows[node])

    def degree(self, node: int) -> int:
        return len(self.neighbors(node))

    def in_degree(self, node: int) -> int:
        """Scan incoming links because only outgoing rows are stored."""
        self._check(node)
        return sum(node in row for row in self._rows)

    def strength(self, node: int) -> float:
        return math.fsum(self.neighbors(node).values())

    def adjacency(self) -> list[list[float]]:
        return [[row.get(j, 0.0) for j in self.nodes] for row in self._rows]

    def require_undirected(self) -> None:
        if self.directed:
            raise ValueError("This operation requires an undirected graph.")

    def degree_matrix(self) -> list[list[float]]:
        return [
            [self.strength(i) if i == j else 0.0 for j in self.nodes]
            for i in self.nodes
        ]

    def laplacian(self) -> list[list[float]]:
        self.require_undirected()
        matrix = self.degree_matrix()
        for i, row in enumerate(self._rows):
            for j, weight in row.items():
                matrix[i][j] = -weight
        return matrix


@dataclass
class Paths:
    order: list[int]
    distance: dict[int, float]
    parent: dict[int, int | None]

    def path_to(self, target: int) -> list[int]:
        """Return an empty path for a missing destination."""
        if target not in self.parent:
            return []
        path = []
        node: int | None = target
        while node is not None:
            path.append(node)
            node = self.parent[node]
        return path[::-1]


def bfs(graph: Graph, start: int) -> Paths:
    """Each node joins the queue once, at its minimum hop count."""
    queue = deque([start])
    distance: dict[int, float] = {start: 0}
    parent: dict[int, int | None] = {start: None}
    order = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in graph.neighbors(u):
            if v not in distance:
                distance[v] = distance[u] + 1
                parent[v] = u
                queue.append(v)
    return Paths(order, distance, parent)


def dfs(graph: Graph, start: int) -> list[int]:
    """Resume each node's iterator after exploring its first unseen child."""
    seen = {start}
    order = [start]
    stack = [iter(graph.neighbors(start))]
    while stack:
        for v in stack[-1]:
            if v not in seen:
                seen.add(v)
                order.append(v)
                stack.append(iter(graph.neighbors(v)))
                break
        else:
            stack.pop()
    return order


def components(graph: Graph) -> list[list[int]]:
    graph.require_undirected()
    seen: set[int] = set()
    groups = []
    for node in graph.nodes:
        if node not in seen:
            group = bfs(graph, node).order
            seen.update(group)
            groups.append(group)
    return groups


def dijkstra(graph: Graph, start: int) -> Paths:
    """Interpret every edge weight as a cost to minimize."""
    queue = [(0.0, start)]
    distance = {start: 0.0}
    parent: dict[int, int | None] = {start: None}
    order = []
    while queue:
        cost, u = heappop(queue)
        if cost != distance[u]:
            continue
        order.append(u)
        for v, weight in graph.neighbors(u).items():
            candidate = cost + weight
            if candidate < distance.get(v, math.inf):
                distance[v] = candidate
                parent[v] = u
                heappush(queue, (candidate, v))
    return Paths(order, distance, parent)


def pagerank(
    graph: Graph, damping: float = 0.85, *, tolerance: float = 1e-12, limit: int = 500
) -> list[float]:
    """Distribute score in proportion to link strength, including dangling mass."""
    if not 0 <= damping < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Require damping in [0, 1) and positive finite tolerance.")
    if type(limit) is not int or limit < 1:
        raise ValueError("The iteration limit must be a positive integer.")
    size = len(graph.nodes)
    strengths = [graph.strength(u) for u in graph.nodes]
    scores = [1 / size] * size
    for _ in range(limit):
        dangling = math.fsum(scores[u] for u in graph.nodes if not strengths[u])
        base = (1 - damping + damping * dangling) / size
        updated = [base] * size
        for u in graph.nodes:
            for v, weight in graph.neighbors(u).items():
                updated[v] += damping * scores[u] * (weight / strengths[u])
        change = math.fsum(abs(updated[v] - scores[v]) for v in graph.nodes)
        scores = updated
        if change < tolerance:
            return scores
    raise ArithmeticError("PageRank did not converge within the iteration limit.")
