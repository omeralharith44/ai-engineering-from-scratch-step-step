"""Inspect local weights without a plotting library or embedding optimizer."""

import math

from pca import Matrix, Row, Rows, Vector, check


def conditional(distances: Vector, sigma: float) -> Row:
    """Gaussian t-SNE neighbor probabilities, excluding self."""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sigma must be finite and positive.")
    if not distances or any(not math.isfinite(d) or d < 0 for d in distances):
        raise ValueError("Expected finite nonnegative distances.")
    minimum = min(distances)
    weights = [
        (
            math.exp(-0.5 * ((d - minimum) / sigma) * ((d + minimum) / sigma))
            if d != minimum
            else 1.0
        )
        for d in distances
    ]
    total = math.fsum(weights)
    return tuple(w / total for w in weights)


def effective_neighbors(probabilities: Vector) -> float:
    if any(not 0 <= p <= 1 for p in probabilities) or not math.isclose(
        math.fsum(probabilities), 1
    ):
        raise ValueError("Expected a probability distribution.")
    return math.exp(-math.fsum(p * math.log(p) for p in probabilities if p))


def affinities(rows: Matrix, sigma: float) -> Rows:
    """Symmetrize a fixed-bandwidth example. Full t-SNE tunes sigma per point."""
    check(rows)
    n = len(rows)
    directed = []
    for i, a in enumerate(rows):
        distances = [math.dist(a, b) for j, b in enumerate(rows) if i != j]
        weights = list(conditional(distances, sigma))
        weights.insert(i, 0.0)
        directed.append(weights)
    return tuple(
        tuple((directed[i][j] + directed[j][i]) / (2 * n) for j in range(n))
        for i in range(n)
    )


def layout_cost(pairs: Matrix, layout: Matrix) -> float:
    """KL(P || Q) for a proposed map using t-SNE's heavy-tailed weights."""
    check(layout)
    n = len(layout)
    check(pairs, n)
    if len(pairs) != n or any(pairs[i][i] != 0 for i in range(n)):
        raise ValueError("Need one row per point and zero self-probabilities.")
    probabilities = [p for row in pairs for p in row]
    if min(probabilities) < 0 or not math.isclose(math.fsum(probabilities), 1):
        raise ValueError("Invalid pair probabilities.")
    weights = [
        1 / (1 + math.dist(a, b) ** 2) if i != j else 0
        for i, a in enumerate(layout)
        for j, b in enumerate(layout)
    ]
    total = math.fsum(weights)
    return math.fsum(
        p * math.log(p / (w / total))
        for p, w in zip(probabilities, weights, strict=True)
        if p
    )


def membership(distance: float, rho: float, sigma: float) -> float:
    """One directed UMAP edge, given a fitted local offset and scale."""
    if (
        not all(map(math.isfinite, (distance, rho, sigma)))
        or min(distance, rho) < 0
        or sigma <= 0
    ):
        raise ValueError("Check distance, offset and scale.")
    return math.exp(-max(0.0, distance - rho) / sigma)


def fuzzy_union(forward: float, reverse: float) -> float:
    if not (0 <= forward <= 1 and 0 <= reverse <= 1):
        raise ValueError("Expected edge weights in [0, 1].")
    return forward + reverse - forward * reverse
