"""Small dense PCA and RBF kernel PCA, using only the standard library."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

Vector = Sequence[float]
Matrix = Sequence[Vector]
Row = tuple[float, ...]
Rows = tuple[Row, ...]


def check(rows: Matrix, width: int | None = None) -> None:
    if not rows or not rows[0]:
        raise ValueError("Expected a nonempty table.")
    expected = len(rows[0]) if width is None else width
    for row in rows:
        if len(row) != expected or not all(map(math.isfinite, row)):
            raise ValueError("Check row width and finite values.")


def dot(left: Vector, right: Vector) -> float:
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def centered(rows: Matrix, mean: Vector) -> Rows:
    return tuple(tuple(x - m for x, m in zip(row, mean, strict=True)) for row in rows)


def covariance(rows: Matrix) -> tuple[Row, Rows]:
    """Return column means and covariance with sample divisor n - 1."""
    check(rows)
    if len(rows) < 2:
        raise ValueError("Sample covariance requires at least two rows.")
    mean = tuple(map(fmean, zip(*rows, strict=True)))
    columns = tuple(zip(*centered(rows, mean), strict=True))
    cov = tuple(tuple(dot(a, b) / (len(rows) - 1) for b in columns) for a in columns)
    return mean, cov


def eigenpairs(matrix: Matrix) -> tuple[Row, Rows]:
    """Diagonalize a small real symmetric matrix by cyclic Jacobi rotations."""
    check(matrix, len(matrix))
    n = len(matrix)
    a = [list(row) for row in matrix]
    axes = [[float(i == j) for i in range(n)] for j in range(n)]
    tolerance = max(abs(v) for row in matrix for v in row) * 1e-13
    if any(abs(a[i][j] - a[j][i]) > tolerance for i in range(n) for j in range(i)):
        raise ValueError("The matrix must be symmetric.")

    for _ in range(100):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                cross = a[i][j]
                if abs(cross) <= tolerance:
                    continue
                changed = True
                # Rotate this pair of axes until its off-diagonal entry vanishes.
                angle = math.atan2(2 * cross, a[i][i] - a[j][j]) / 2
                c, s = math.cos(angle), math.sin(angle)
                left, right = a[i][i], a[j][j]
                a[i][i] = c * c * left + 2 * c * s * cross + s * s * right
                a[j][j] = s * s * left - 2 * c * s * cross + c * c * right
                a[i][j] = a[j][i] = 0.0
                for r in range(n):
                    x, y = axes[i][r], axes[j][r]
                    axes[i][r], axes[j][r] = c * x + s * y, -s * x + c * y
                    if r != i and r != j:
                        x, y = a[i][r], a[j][r]
                        a[r][i] = a[i][r] = c * x + s * y
                        a[r][j] = a[j][r] = -s * x + c * y
        if not changed:
            break
    else:
        raise ArithmeticError("Jacobi iteration did not converge.")

    order = sorted(range(n), key=lambda i: a[i][i], reverse=True)
    return tuple(a[i][i] for i in order), tuple(tuple(axes[i]) for i in order)


def check_k(k: int, width: int) -> None:
    if type(k) is not int or not 1 <= k <= width:
        raise ValueError("Invalid component count.")


@dataclass(frozen=True)
class PCA:
    """Store axes as rows and retain the full spectrum for diagnostics."""

    mean: Row
    axes: Rows
    variances: Row

    @classmethod
    def fit(cls, rows: Matrix) -> "PCA":
        mean, cov = covariance(rows)
        values, axes = eigenpairs(cov)
        if values[0] <= 0:
            raise ValueError("Explained variance is undefined for constant data.")
        return cls(mean, axes, tuple(max(0.0, v) for v in values))

    def explained(self, k: int) -> float:
        check_k(k, len(self.axes))
        return math.fsum(self.variances[:k]) / math.fsum(self.variances)

    def components_for(self, fraction: float) -> int:
        if not 0 < fraction <= 1:
            raise ValueError("Expected a fraction in (0, 1].")
        return next(
            k for k in range(1, len(self.axes) + 1) if self.explained(k) >= fraction
        )

    def transform(self, rows: Matrix, k: int) -> Rows:
        check_k(k, len(self.axes))
        check(rows, len(self.mean))
        return tuple(
            tuple(dot(row, axis) for axis in self.axes[:k])
            for row in centered(rows, self.mean)
        )

    def inverse_transform(self, scores: Matrix) -> Rows:
        check(scores)
        k = len(scores[0])
        check_k(k, len(self.axes))
        columns = tuple(zip(*self.axes[:k], strict=True))
        return tuple(
            tuple(
                m + dot(score, col) for m, col in zip(self.mean, columns, strict=True)
            )
            for score in scores
        )


def mse(rows: Matrix, restored: Matrix) -> float:
    check(rows)
    check(restored, len(rows[0]))
    return fmean(
        (x - y) ** 2
        for a, b in zip(rows, restored, strict=True)
        for x, y in zip(a, b, strict=True)
    )


def rbf_scores(rows: Matrix, gamma: float, k: int = 1) -> Rows:
    """Kernel PCA scores for the training rows, with a centered RBF Gram matrix."""
    check(rows)
    check_k(k, len(rows))
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("Gamma must be finite and positive.")
    kernel = [[math.exp(-gamma * math.dist(a, b) ** 2) for b in rows] for a in rows]
    means = list(map(fmean, kernel))
    grand = fmean(means)
    gram = [
        [value - means[i] - means[j] + grand for j, value in enumerate(row)]
        for i, row in enumerate(kernel)
    ]
    values, axes = eigenpairs(gram)
    if values[k - 1] <= max(1.0, values[0]) * 1e-12:
        raise ValueError("Too few numerically positive kernel eigenvalues.")
    return tuple(
        tuple(math.sqrt(values[j]) * axes[j][i] for j in range(k))
        for i in range(len(rows))
    )
