"""Vector geometry and exact top-k search using the standard library."""

import heapq
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
Score = Callable[[Vector, Vector], float]


def vector(values: Iterable[float]) -> Vector:
    row = tuple(map(float, values))
    if not row or not all(map(math.isfinite, row)):
        raise ValueError("Expected a nonempty vector of finite real numbers.")
    return row


def difference(a: Vector, b: Vector) -> Vector:
    return vector(x - y for x, y in zip(vector(a), vector(b), strict=True))


def norm(x: Vector, p: float = 2) -> float:
    """Lp for 1 <= p <= infinity. Scale before taking large powers."""
    if isinstance(p, bool) or not p >= 1:
        raise ValueError("A norm requires p >= 1.")
    x = vector(x)
    peak = max(map(abs, x))
    if peak == 0 or p == math.inf:
        return peak
    if p == 1:
        return math.fsum(map(abs, x))
    if p == 2:
        return math.hypot(*x)
    total = math.fsum((abs(v) / peak) ** p for v in x)
    return peak * total ** (1 / p)


def distance(a: Vector, b: Vector, p: float = 2) -> float:
    return norm(difference(a, b), p)


def dot(a: Vector, b: Vector) -> float:
    return math.fsum(x * y for x, y in zip(vector(a), vector(b), strict=True))


def unit(x: Vector) -> Vector:
    """Normalize even if the unscaled Euclidean length would overflow."""
    x = vector(x)
    peak = max(map(abs, x))
    if peak == 0:
        raise ValueError("Cosine requires a direction. A zero vector has none.")
    scaled = tuple(v / peak for v in x)
    length = math.hypot(*scaled)
    return tuple(v / length for v in scaled)


def cosine(a: Vector, b: Vector) -> float:
    return max(-1.0, min(1.0, dot(unit(a), unit(b))))


def cosine_distance(a: Vector, b: Vector) -> float:
    """Half a squared chord avoids cancellation for nearly parallel directions."""
    chord = distance(unit(a), unit(b))
    return min(2.0, 0.5 * chord * chord)


def covariance(rows: Iterable[Vector]) -> Matrix:
    """Unbiased sample covariance, one observation per row."""
    data = tuple(map(vector, rows))
    if len(data) < 2:
        raise ValueError("Sample covariance requires at least two rows.")
    cols = tuple(zip(*data, strict=True))
    means = tuple(math.fsum(col) / len(data) for col in cols)
    centered = tuple(
        tuple(x - m for x in col) for col, m in zip(cols, means, strict=True)
    )
    return tuple(tuple(dot(a, b) / (len(data) - 1) for b in centered) for a in centered)


def _lower_triangle(matrix: Matrix) -> Matrix:
    """Cholesky factors a symmetric positive definite covariance as L times L.T."""
    s = tuple(map(vector, matrix))
    n = len(s)
    if not n or any(len(row) != n for row in s):
        raise ValueError("Expected a nonempty square covariance matrix.")
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            if not math.isclose(s[i][j], s[j][i], rel_tol=1e-12):
                raise ValueError("Covariance must be symmetric.")
            residual = s[i][j] - math.fsum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                # A zero pivot can become a small positive number after rounding.
                floor = n * math.ulp(1.0) * abs(s[i][i])
                if residual <= floor or not math.isfinite(residual):
                    raise ValueError("Covariance must be positive definite.")
                lower[i][j] = math.sqrt(residual)
            else:
                lower[i][j] = residual / lower[j][j]
    return tuple(map(tuple, lower))


@dataclass(frozen=True, slots=True, init=False)
class Mahalanobis:
    """Factor once, then solve a triangular system for each displacement."""

    lower: Matrix

    def __init__(self, matrix: Matrix):
        object.__setattr__(self, "lower", _lower_triangle(matrix))

    def whiten(self, delta: Vector) -> Vector:
        coordinates = []
        for i, (row, value) in enumerate(zip(self.lower, vector(delta), strict=True)):
            known = math.fsum(row[k] * x for k, x in enumerate(coordinates))
            coordinates.append((value - known) / row[i])
        return vector(coordinates)

    def __call__(self, a: Vector, b: Vector) -> float:
        return norm(self.whiten(difference(a, b)))


def top_k(
    query: Vector,
    archive: Mapping[str, Vector],
    score: Score,
    k: int,
    *,
    maximize: bool = False,
    exclude: str | None = None,
) -> list[tuple[str, float]]:
    """Exact search. Break equal scores by ID and exclude only a specified ID."""
    q = vector(query)
    available = len(archive) - int(exclude is not None and exclude in archive)
    if type(k) is not int or not 1 <= k <= available:
        raise ValueError("Choose k between one and the number of eligible rows.")

    def candidates():
        for key, row in archive.items():
            if key == exclude:
                continue
            value = score(q, row)
            if not math.isfinite(value):
                raise ValueError(f"Non-finite score for {key}.")
            yield key, value

    return heapq.nsmallest(
        k, candidates(), key=lambda pair: (-pair[1] if maximize else pair[1], pair[0])
    )
