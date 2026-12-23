"""Small real systems. Work on copies and make each row operation visible."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from sys import float_info

Vector = Sequence[float]
Matrix = Sequence[Vector]
Rows = list[list[float]]


def vector(values: Vector, size: int) -> list[float]:
    row = list(map(float, values))
    if len(row) != size or not all(map(math.isfinite, row)):
        raise ValueError("Expected a finite vector of the requested length.")
    return row


def rows(a: Matrix, *, square: bool = False) -> Rows:
    if not len(a) or not len(a[0]) or (square and len(a) != len(a[0])):
        raise ValueError("Check the matrix shape.")
    return [vector(row, len(a[0])) for row in a]


def dot(a: Vector, b: Vector) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def transpose(a: Matrix) -> Rows:
    return [list(col) for col in zip(*a, strict=True)]


def apply(a: Matrix, x: Vector) -> list[float]:
    return [dot(row, x) for row in a]


def residual(a: Matrix, x: Vector, b: Vector) -> list[float]:
    return [target - pred for target, pred in zip(b, apply(a, x), strict=True)]


def classify(a: Sequence[Sequence[int]], b: Sequence[int]) -> tuple[int, int, str]:
    """Exact ranks for small integer examples. Avoid a floating-point rank cutoff."""
    if not len(a) or not len(a[0]) or len(a) != len(b):
        raise ValueError("Check the number of rows.")
    n = len(a[0])
    work = []
    for row, target in zip(a, b, strict=True):
        if len(row) != n or not all(type(v) is int for v in (*row, target)):
            raise ValueError("Use a rectangular integer system.")
        work.append(list(map(Fraction, (*row, target))))
    rank = 0
    for col in range(n):
        pivot = next((i for i in range(rank, len(work)) if work[i][col]), None)
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        for i in range(rank + 1, len(work)):
            mult = work[i][col] / work[rank][col]
            for j in range(col, n + 1):
                work[i][j] -= mult * work[rank][j]
        rank += 1
    if any(row[n] for row in work[rank:]):
        return rank, rank + 1, "none"
    return rank, rank, "unique" if rank == n else "infinite"


def cutoff(a: Matrix) -> float:
    return (
        float_info.epsilon
        * max(len(a), len(a[0]))
        * max(abs(v) for row in a for v in row)
    )


def eliminate(u: Rows, lower: Rows | None = None) -> list[int]:
    """Upper triangle in place. An optional final column travels with its row."""
    n = len(u)
    order = list(range(n))
    tolerance = cutoff([row[:n] for row in u])
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(u[i][k]))
        if abs(u[pivot][k]) <= tolerance:
            raise ValueError("No reliable pivot at this scale.")
        u[k], u[pivot] = u[pivot], u[k]
        order[k], order[pivot] = order[pivot], order[k]
        if lower is not None:
            lower[k][:k], lower[pivot][:k] = lower[pivot][:k], lower[k][:k]
        for i in range(k + 1, n):
            multiplier = u[i][k] / u[k][k]
            if lower is not None:
                lower[i][k] = multiplier
            u[i][k] = 0.0
            for j in range(k + 1, len(u[i])):
                u[i][j] -= multiplier * u[k][j]
    return order


def substitute(t: Matrix, b: Vector, *, lower: bool = False) -> list[float]:
    """The caller has already constructed a nonsingular triangular factor."""
    n = len(t)
    x = vector(b, n)
    for i in (range(n) if lower else reversed(range(n))):
        known = range(i) if lower else range(i + 1, n)
        subtotal = math.fsum(t[i][j] * x[j] for j in known)
        x[i] = (x[i] - subtotal) / t[i][i]
    return vector(x, n)


def gaussian(a: Matrix, b: Vector) -> list[float]:
    table = rows(a, square=True)
    for row, target in zip(table, vector(b, len(table)), strict=True):
        row.append(target)
    eliminate(table)
    rhs = [row.pop() for row in table]
    return substitute(table, rhs)


@dataclass
class LU:
    order: list[int]
    lower: Rows
    upper: Rows

    def solve(self, b: Vector) -> list[float]:
        rhs = vector(b, len(self.order))
        y = substitute(self.lower, [rhs[i] for i in self.order], lower=True)
        return substitute(self.upper, y)


def factor_lu(a: Matrix) -> LU:
    upper = rows(a, square=True)
    n = len(upper)
    lower = [[float(i == j) for j in range(n)] for i in range(n)]
    order = eliminate(upper, lower)
    return LU(order, lower, upper)


def cholesky(a: Matrix) -> Rows:
    data = rows(a, square=True)
    n = len(data)
    tolerance = cutoff(data)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            if abs(data[i][j] - data[j][i]) > tolerance:
                raise ValueError("Cholesky requires symmetry.")
            remaining = data[i][j] - dot(lower[i][:j], lower[j][:j])
            if i == j:
                if remaining <= tolerance:
                    raise ValueError("Expected a numerically positive definite matrix.")
                lower[i][j] = math.sqrt(remaining)
            else:
                lower[i][j] = remaining / lower[j][j]
    return lower


def solve_spd(a: Matrix, b: Vector) -> list[float]:
    lower = cholesky(a)
    y = substitute(lower, b, lower=True)
    return substitute(transpose(lower), y)
