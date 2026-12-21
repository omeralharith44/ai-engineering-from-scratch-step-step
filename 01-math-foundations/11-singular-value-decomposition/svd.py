"""Compact real SVD by power iteration for small teaching examples."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

Vector = Sequence[float]
Matrix = Sequence[Vector]
Row = tuple[float, ...]
Rows = tuple[Row, ...]


def shape(a: Matrix) -> tuple[int, int]:
    if not a or not a[0]:
        raise ValueError("Expected a nonempty matrix.")
    n = len(a[0])
    if any(len(row) != n or not all(map(math.isfinite, row)) for row in a):
        raise ValueError("Rows must be rectangular and finite.")
    return len(a), n


def dot(a: Vector, b: Vector) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def transpose(a: Matrix) -> Rows:
    return tuple(zip(*a, strict=True))


def apply(a: Matrix, x: Vector) -> Row:
    return tuple(dot(row, x) for row in a)


def multiply(a: Matrix, b: Matrix) -> Rows:
    columns = transpose(b)
    return tuple(apply(columns, row) for row in a)


def basis(n: int) -> Rows:
    return tuple(tuple(float(i == j) for j in range(n)) for i in range(n))


def unit(x: Vector) -> Row:
    length = math.hypot(*x)
    if length == 0:
        raise ValueError("A zero vector has no direction.")
    return tuple(v / length for v in x)


def orthogonal_part(x: Vector, directions: Matrix) -> Row:
    """Remove previously found directions. Repeat to limit round-off drift."""
    out = tuple(x)
    for _ in range(2):
        for axis in directions:
            weight = dot(out, axis)
            out = tuple(a - weight * b for a, b in zip(out, axis, strict=True))
    return out


def complete(directions: Rows, size: int) -> Rows:
    """Extend an orthonormal list with directions from its orthogonal complement."""
    axes = list(directions)
    for e in basis(size):
        if len(axes) == size:
            break
        candidate = orthogonal_part(e, axes)
        if math.hypot(*candidate) > 1e-10:
            axes.append(unit(candidate))
    if len(axes) != size:
        raise ArithmeticError("Could not complete the orthonormal basis.")
    return tuple(axes)


def check_cutoff(rtol: float) -> None:
    if not 0 <= rtol < 1:
        raise ValueError("Relative tolerance must be in [0, 1).")


@dataclass(frozen=True)
class Factors:
    """Each left[i] and right[i] stores one column of U and V respectively."""

    m: int
    n: int
    left: Rows
    values: Row
    right: Rows

    @property
    def rank(self) -> int:
        return len(self.values)

    def full(self) -> tuple[Rows, Rows, Rows]:
        """Return full U, rectangular Sigma and V transpose, including null spaces."""
        u = transpose(complete(self.left, self.m))
        sigma = tuple(
            tuple(
                self.values[i] if i == j and i < self.rank else 0.0
                for j in range(self.n)
            )
            for i in range(self.m)
        )
        return u, sigma, complete(self.right, self.n)

    def retained(self, k: int) -> float:
        self._validate(k)
        if not self.values:
            raise ValueError("The zero matrix has no energy fraction.")
        weights = [(v / self.values[0]) ** 2 for v in self.values]
        return math.fsum(weights[:k]) / math.fsum(weights)

    def _validate(self, k: int) -> None:
        if type(k) is not int or not 0 <= k <= self.rank:
            raise ValueError(
                "Rank must be an integer from zero through the fitted rank."
            )

    def reconstruct(self, k: int | None = None) -> Rows:
        k = self.rank if k is None else k
        self._validate(k)
        return tuple(
            tuple(
                math.fsum(
                    self.values[t] * self.left[t][i] * self.right[t][j]
                    for t in range(k)
                )
                for j in range(self.n)
            )
            for i in range(self.m)
        )

    def pseudoinverse(self, rtol: float = 1e-12) -> Rows:
        check_cutoff(rtol)
        threshold = rtol * max(self.values, default=0.0)
        terms = [
            (u, s, v)
            for u, s, v in zip(self.left, self.values, self.right, strict=True)
            if s > threshold
        ]
        return tuple(
            tuple(
                math.fsum(v[j] * u[i] / s for u, s, v in terms) for i in range(self.m)
            )
            for j in range(self.n)
        )

    def solve(self, b: Vector, rtol: float = 1e-12) -> Row:
        if len(b) != self.m or not all(map(math.isfinite, b)):
            raise ValueError("Need one finite target for each row.")
        return apply(self.pseudoinverse(rtol), b)


def scale_input(a: Matrix) -> tuple[Rows, float]:
    """A common scale protects the products on small and large input units."""
    scale = max(abs(x) for row in a for x in row)
    return tuple(tuple(x / (scale or 1) for x in row) for row in a), scale


def leading(residual: Rows, max_steps: int) -> tuple[float, Row, Row]:
    """Try all coordinate seeds so a start perpendicular to PC1 cannot hide it."""
    rt = transpose(residual)
    best = (0.0, (), ())
    for v in basis(len(rt)):
        for _ in range(max_steps):
            y = apply(residual, v)
            if math.hypot(*y) == 0:
                break
            # Normalize between passes instead of materializing the Gram matrix.
            w = unit(apply(rt, unit(y)))
            if math.dist(v, w) <= 1e-13:
                y = apply(residual, w)
                sigma = math.hypot(*y)
                if sigma > best[0]:
                    best = (sigma, unit(y), w)
                break
            v = w
        else:
            raise ArithmeticError(
                "Power iteration did not converge. Check the spectral gap."
            )
    return best


def power_svd(a: Matrix, *, rtol: float = 1e-12, max_steps: int = 4000) -> Factors:
    """Resolve one singular direction at a time and deflate the residual."""
    m, n = shape(a)
    check_cutoff(rtol)
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("Expected a positive iteration budget.")
    residual, scale = scale_input(a)
    left, values, right = [], [], []
    tolerance = max(rtol, max(m, n) * math.ulp(1.0))
    for _ in range(min(m, n)):
        if (
            values
            and math.hypot(*(x for row in residual for x in row))
            <= tolerance * values[0]
        ):
            break
        s, u, v = leading(residual, max_steps)
        if s <= tolerance * (values[0] if values else 0):
            break
        u = unit(orthogonal_part(u, left))
        v = unit(orthogonal_part(v, right))
        left.append(u)
        values.append(s)
        right.append(v)
        # Deflation removes the rank-one layer s * u * v.T.
        residual = tuple(
            tuple(x - s * u[i] * v[j] for j, x in enumerate(row))
            for i, row in enumerate(residual)
        )
    return Factors(m, n, tuple(left), tuple(s * scale for s in values), tuple(right))
