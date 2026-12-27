"""Inspect the combinatorial Laplacian of a small undirected graph."""

import math
from dataclasses import dataclass

from graph import Graph, components


@dataclass(frozen=True)
class Mode:
    value: float
    vector: tuple[float, ...]


def modes(graph: Graph, *, max_sweeps: int = 80) -> list[Mode]:
    """Cyclic Jacobi rotations. Each rotation clears one symmetric pair."""
    a = graph.laplacian()
    nodes = graph.nodes
    vectors = [[float(i == j) for j in nodes] for i in nodes]
    scale = max(a[i][i] for i in nodes) or 1.0
    for row in a:
        for j in nodes:
            row[j] /= scale

    for _ in range(max_sweeps):
        changed = False
        for p in nodes:
            for q in range(p + 1, len(nodes)):
                cross = a[p][q]
                if abs(cross) <= 1e-14:
                    continue
                changed = True
                left, right = a[p][p], a[q][q]
                # Choose the smaller rotation that makes the cross term zero.
                delta = (right - left) / (2 * cross)
                t = math.copysign(1.0, delta) / (abs(delta) + math.hypot(1, delta))
                c = 1 / math.hypot(1, t)
                s = c * t
                a[p][p], a[q][q] = left - t * cross, right + t * cross
                a[p][q] = a[q][p] = 0.0
                for i in nodes:
                    if i != p and i != q:
                        x, y = a[i][p], a[i][q]
                        a[i][p] = a[p][i] = c * x - s * y
                        a[i][q] = a[q][i] = s * x + c * y
                    x, y = vectors[i][p], vectors[i][q]
                    vectors[i][p], vectors[i][q] = c * x - s * y, s * x + c * y
        if not changed:
            break
    else:
        raise ArithmeticError("Jacobi rotations did not converge.")

    result = []
    for j in nodes:
        column = [row[j] for row in vectors]
        first = next(value for value in column if abs(value) > 1e-12)
        sign = 1 if first > 0 else -1
        result.append(Mode(a[j][j] * scale, tuple(sign * x for x in column)))
    return sorted(result, key=lambda mode: mode.value)


def zero_count(spectrum: list[Mode]) -> int:
    """Numerical diagnostic. Traversal determines actual connectivity."""
    threshold = 1e-10 * max(abs(m.value) for m in spectrum)
    return sum(abs(m.value) <= threshold for m in spectrum)


def bisect(graph: Graph) -> tuple[list[int], list[int]]:
    """Two-way sign cut, with a separate case for two components."""
    groups = components(graph)
    if len(groups) == 2:
        return groups[0], groups[1]
    if len(groups) > 2 or len(graph.nodes) < 2:
        raise ValueError("No unique two-way grouping from these components.")
    spectrum = modes(graph)
    if zero_count(spectrum) != 1:
        raise ArithmeticError("Connectivity is below the spectral tolerance.")
    vector = spectrum[1].vector
    positive = [i for i, v in enumerate(vector) if v >= -1e-12]
    negative = [i for i, v in enumerate(vector) if v < -1e-12]
    return positive, negative
