"""Small immutable vectors and matrices for tracing arithmetic by hand."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterable
from dataclasses import dataclass

Row = tuple[float, ...]


def _row(values: Iterable[float]) -> Row:
    row = tuple(float(x) for x in values)
    if not row or not all(math.isfinite(x) for x in row):
        raise ValueError("Expected a nonempty row of finite numbers")
    return row


def _dot(left: Row, right: Row) -> float:
    pairs = zip(left, right, strict=True)
    return math.fsum(a * b for a, b in pairs)


@dataclass(frozen=True)
class Vector:
    data: Row

    def __init__(self, values: Iterable[float]):
        object.__setattr__(self, "data", _row(values))

    def __add__(self, other: Vector) -> Vector:
        return Vector(a + b for a, b in zip(self.data, other.data, strict=True))

    def __sub__(self, other: Vector) -> Vector:
        return Vector(a - b for a, b in zip(self.data, other.data, strict=True))

    def __mul__(self, factor: float) -> Vector:
        return Vector(x * factor for x in self.data)

    __rmul__ = __mul__

    def dot(self, other: Vector) -> float:
        return _dot(self.data, other.data)

    def magnitude(self) -> float:
        return math.hypot(*self.data)

    def normalize(self) -> Vector:
        length = self.magnitude()
        if length == 0 or not math.isfinite(length):
            raise ValueError("Normalization requires a finite nonzero length")
        return Vector(x / length for x in self.data)

    def column(self) -> Matrix:
        return Matrix((x,) for x in self.data)


@dataclass(frozen=True)
class Matrix:
    data: tuple[Row, ...]

    def __init__(self, rows: Iterable[Iterable[float]]):
        data = tuple(_row(row) for row in rows)
        if not data or any(len(row) != len(data[0]) for row in data):
            raise ValueError("Expected a nonempty rectangular matrix")
        object.__setattr__(self, "data", data)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.data), len(self.data[0])

    @property
    def T(self) -> Matrix:
        return Matrix(zip(*self.data, strict=True))

    @staticmethod
    def identity(size: int) -> Matrix:
        if size < 1:
            raise ValueError("Identity size must be positive")
        return Matrix([int(i == j) for j in range(size)] for i in range(size))

    @staticmethod
    def zeros(rows: int, cols: int) -> Matrix:
        return Matrix((0.0,) * cols for _ in range(rows))

    def _elementwise(
        self, other: Matrix, operation: Callable[[float, float], float]
    ) -> Matrix:
        """Reuse index zero on each singleton axis without expanding the inputs."""
        m, n = self.shape
        p, q = other.shape
        if (m != p and 1 not in (m, p)) or (n != q and 1 not in (n, q)):
            raise ValueError(f"Cannot broadcast {self.shape} and {other.shape}")
        result = []
        for i in range(max(m, p)):
            left = self.data[0 if m == 1 else i]
            right = other.data[0 if p == 1 else i]
            row = []
            for j in range(max(n, q)):
                a = left[0 if n == 1 else j]
                b = right[0 if q == 1 else j]
                row.append(operation(a, b))
            result.append(row)
        return Matrix(result)

    def __add__(self, other: Matrix) -> Matrix:
        return self._elementwise(other, operator.add)

    def __sub__(self, other: Matrix) -> Matrix:
        return self._elementwise(other, operator.sub)

    def __mul__(self, other: Matrix | float) -> Matrix:
        if isinstance(other, Matrix):
            return self._elementwise(other, operator.mul)
        return Matrix([x * other for x in row] for row in self.data)

    __rmul__ = __mul__

    def __matmul__(self, other: Matrix) -> Matrix:
        if self.shape[1] != other.shape[0]:
            raise ValueError(
                f"Inner dimensions disagree for {self.shape} @ {other.shape}"
            )
        columns = other.T.data
        return Matrix([_dot(row, col) for col in columns] for row in self.data)

    def relu(self) -> Matrix:
        return Matrix([max(0.0, x) for x in row] for row in self.data)

    def _cofactor(self, i: int, j: int) -> float:
        minor = Matrix(
            row[:j] + row[j + 1 :] for index, row in enumerate(self.data) if index != i
        )
        sign = 1 if (i + j) % 2 == 0 else -1
        return sign * minor.determinant()

    def determinant(self) -> float:
        """Expand along the first row. Intended for small teaching examples."""
        rows, cols = self.shape
        if rows != cols:
            raise ValueError("A determinant requires a square matrix")
        if rows == 1:
            return self.data[0][0]
        if rows == 2:
            (a, b), (c, d) = self.data
            return a * d - b * c
        return math.fsum(x * self._cofactor(0, j) for j, x in enumerate(self.data[0]))

    def inverse(self) -> Matrix:
        """Compute the adjugate divided by the determinant for small matrices."""
        det = self.determinant()
        if det == 0:
            raise ValueError("Singular matrix or determinant rounded to zero")
        if not math.isfinite(det):
            raise ValueError("Determinant outside the finite range")
        size = self.shape[0]
        if size == 1:
            return Matrix([[1.0 / det]])
        cofactors = Matrix(
            [self._cofactor(i, j) for j in range(size)] for i in range(size)
        )
        return cofactors.T * (1.0 / det)
