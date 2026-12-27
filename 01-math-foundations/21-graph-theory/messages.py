"""Synchronous neighborhood updates using sparse rows and fixed weights."""

import math

from graph import Graph

Matrix = list[list[float]]


def _width(rows: Matrix, required: int) -> int:
    if len(rows) != required or not rows[0]:
        raise ValueError("Unexpected number of rows or an empty feature vector.")
    width = len(rows[0])
    if any(len(row) != width or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError("Expected a rectangular finite matrix.")
    return width


def propagate(
    graph: Graph,
    features: Matrix,
    weights: Matrix,
    *,
    include_self: bool = False,
    symmetric: bool = False,
) -> Matrix:
    """Read all neighbors from the old state and then apply a shared linear map."""
    graph.require_undirected()
    width = _width(features, len(graph.nodes))
    _width(weights, width)
    columns = list(zip(*weights, strict=True))
    strength = [graph.strength(i) + int(include_self) for i in graph.nodes]
    result = []
    for i in graph.nodes:
        row = dict(graph.neighbors(i))
        if include_self:
            row[i] = 1.0
        aggregate = [0.0] * width
        for j, weight in row.items():
            divisor = (
                math.sqrt(strength[i]) * math.sqrt(strength[j])
                if symmetric
                else strength[i]
            )
            for k in range(width):
                aggregate[k] += (weight / divisor) * features[j][k]
        result.append(
            [
                math.fsum(x * w for x, w in zip(aggregate, col, strict=True))
                for col in columns
            ]
        )
    return result
