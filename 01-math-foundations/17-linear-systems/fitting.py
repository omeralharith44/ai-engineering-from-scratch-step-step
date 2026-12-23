"""Compare least squares, regularization and iterative solves."""

import math
from collections.abc import Callable
from dataclasses import dataclass

from systems import (
    Matrix,
    Rows,
    Vector,
    apply,
    cutoff,
    dot,
    rows,
    solve_spd,
    substitute,
    transpose,
    vector,
)


def qr(a: Matrix) -> tuple[Rows, Rows]:
    """Thin QR via modified Gram-Schmidt with a second orthogonalization pass."""
    data = rows(a)
    n = len(data[0])
    if len(data) < n:
        raise ValueError("Thin QR here requires at least as many rows as columns.")
    limit = cutoff(data)
    q_columns: Rows = []
    r = [[0.0] * n for _ in range(n)]
    for j, v in enumerate(transpose(data)):
        for _ in range(2):
            for i, q in enumerate(q_columns):
                coefficient = dot(q, v)
                r[i][j] += coefficient
                v = [x - coefficient * y for x, y in zip(v, q, strict=True)]
        length = math.hypot(*v)
        if length <= limit:
            raise ValueError("Dependent columns at this precision. Use SVD.")
        r[j][j] = length
        q_columns.append([x / length for x in v])
    return transpose(q_columns), r


def least_squares(a: Matrix, b: Vector) -> list[float]:
    q, r = qr(a)
    projected = apply(transpose(q), vector(b, len(q)))
    return substitute(r, projected)


def normal(a: Matrix, b: Vector, penalty: float = 0.0) -> list[float]:
    """Ridge penalizes every supplied column, including any explicit constant."""
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("Use a finite nonnegative penalty.")
    columns = transpose(rows(a))
    gram = [apply(columns, col) for col in columns]
    for j, row in enumerate(gram):
        row[j] += penalty
    return solve_spd(gram, apply(columns, vector(b, len(a))))


def condition_2x2(a: Matrix) -> float:
    """Get sigma_max from two hypotenuses and use |det| = sigma_max * sigma_min."""
    data = rows(a, square=True)
    if len(data) != 2:
        raise ValueError("Use a two by two matrix.")
    scale = max(abs(v) for row in data for v in row)
    if not scale:
        return math.inf
    p, q, r, s = (v / scale for row in data for v in row)
    det = abs(p * s - q * r)
    largest = (math.hypot(p + s, q - r) + math.hypot(p - s, q + r)) / 2
    return largest**2 / det if det else math.inf


def minimum_norm_row(row: Vector, target: float) -> list[float]:
    """Apply the pseudoinverse of a single nonzero row to one scalar."""
    v = vector(row, len(row))
    length = math.hypot(*v)
    if not length or not math.isfinite(target):
        raise ValueError("Supply a nonzero row and a finite target.")
    return [(x / length) * (target / length) for x in v]


@dataclass(frozen=True)
class Iteration:
    x: tuple[float, ...]
    steps: int
    residual_norm: float
    converged: bool


def conjugate_gradient(
    matvec: Callable[[Vector], Vector],
    b: Vector,
    *,
    tolerance: float = 1e-8,
    budget: int | None = None,
) -> Iteration:
    """A symmetric positive definite operator is a caller precondition."""
    n = len(b)
    limit = 2 * n if budget is None else budget
    if (
        not n
        or type(limit) is not int
        or limit < 0
        or not math.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Check dimensions, iteration budget and absolute tolerance.")
    rhs = vector(b, n)
    x = [0.0] * n
    r = rhs.copy()
    p = r.copy()
    rr = dot(r, r)
    for step in range(limit + 1):
        if math.hypot(*r) <= tolerance or step == limit:
            actual = [u - v for u, v in zip(rhs, vector(matvec(x), n), strict=True)]
            error = math.hypot(*actual)
            if error <= tolerance or step == limit:
                return Iteration(tuple(x), step, error, error <= tolerance)
            # Restart if recurrence drift hides a large true residual.
            r = actual
            p = r.copy()
            rr = dot(r, r)
        ap = vector(matvec(p), n)
        curvature = dot(p, ap)
        if curvature <= 0 or not math.isfinite(curvature) or not 0 < rr < math.inf:
            raise ValueError("Check the SPD assumption and arithmetic scale.")
        alpha = rr / curvature
        x = [x[i] + alpha * p[i] for i in range(n)]
        r = [r[i] - alpha * ap[i] for i in range(n)]
        new_rr = dot(r, r)
        beta = new_rr / rr
        p = [r[i] + beta * p[i] for i in range(n)]
        rr = new_rr
    raise AssertionError("The final step must check the residual.")
