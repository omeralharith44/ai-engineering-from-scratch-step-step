"""Set overlap, string edits and distributions on an ordered line."""

import math
from collections.abc import Set

from distances import Vector, vector


def jaccard(a: Set, b: Set) -> float:
    if not a and not b:
        return 1.0
    matches = len(a & b)
    return matches / (len(a) + len(b) - matches)


def jaccard_distance(a: Set, b: Set) -> float:
    return 1.0 - jaccard(a, b)


def edit_distance(a: str, b: str) -> int:
    """Unit-cost insert, delete and substitute over Unicode code points."""
    if len(b) > len(a):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            delete = previous[j] + 1
            insert = current[j - 1] + 1
            replace = previous[j - 1] + int(left != right)
            current.append(min(delete, insert, replace))
        previous = current
    return previous[-1]


def _probabilities(data: Vector) -> Vector:
    values = vector(data)
    if any(v < 0 for v in values) or not math.isclose(
        math.fsum(values), 1.0, rel_tol=1e-12
    ):
        raise ValueError("Expected nonnegative probability masses summing to one.")
    return values


def _pair(p: Vector, q: Vector) -> tuple[Vector, Vector]:
    p, q = _probabilities(p), _probabilities(q)
    if len(p) != len(q):
        raise ValueError("Align the bins of both distributions.")
    return p, q


def kl(p: Vector, q: Vector) -> float:
    """Natural logarithms. Missing model support has infinite forward cost."""
    p, q = _pair(p, q)
    terms = []
    for a, b in zip(p, q, strict=True):
        if a == 0:
            continue
        if b == 0:
            return math.inf
        terms.append(a * (math.log(a) - math.log(b)))
    return math.fsum(terms)


def wasserstein(p: Vector, q: Vector, positions: Vector | None = None) -> float:
    """W1 for probability masses on the same strictly increasing 1D support."""
    p, q = _pair(p, q)
    grid = tuple(range(len(p))) if positions is None else vector(positions)
    if len(grid) != len(p):
        raise ValueError("One location is required for each bin.")
    balance = 0.0
    costs = []
    for i in range(len(p) - 1):
        width = grid[i + 1] - grid[i]
        if width <= 0 or not math.isfinite(width):
            raise ValueError("Bin locations need positive finite gaps.")
        balance += p[i] - q[i]
        costs.append(abs(balance) * width)
    return math.fsum(costs)
