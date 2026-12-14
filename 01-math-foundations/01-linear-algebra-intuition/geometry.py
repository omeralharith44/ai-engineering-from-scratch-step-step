"""Small, checked linear algebra operations on real coordinates."""

import math
from collections.abc import Iterable

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
REL_TOL = 1e-10


def _checked(values: Vector) -> Vector:
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("Expected a nonempty vector of finite numbers")
    return values


def _shape(rows: Matrix) -> tuple[int, int]:
    if not rows:
        raise ValueError("Expected a nonempty matrix")
    width = len(rows[0])
    for row in rows:
        if len(_checked(row)) != width:
            raise ValueError("All rows must have the same width")
    return len(rows), width


def add(a: Vector, b: Vector) -> Vector:
    return _checked(tuple(x + y for x, y in zip(a, b, strict=True)))


def subtract(a: Vector, b: Vector) -> Vector:
    return _checked(tuple(x - y for x, y in zip(a, b, strict=True)))


def scale(a: Vector, factor: float) -> Vector:
    return _checked(tuple(x * factor for x in a))


def dot(a: Vector, b: Vector) -> float:
    """Pair corresponding coordinates and reduce the products to one number."""
    pairs = zip(_checked(a), _checked(b), strict=True)
    result = math.fsum(x * y for x, y in pairs)
    if not math.isfinite(result):
        raise ValueError("Dot product outside the finite range")
    return result


def _length_parts(a: Vector) -> tuple[float, float]:
    """Factor out the largest absolute coordinate before squaring."""
    largest = max(map(abs, _checked(a)))
    if largest == 0:
        return 0.0, 0.0
    squared = math.fsum((x / largest) ** 2 for x in a)
    return largest, math.sqrt(squared)


def magnitude(a: Vector) -> float:
    largest, scaled_length = _length_parts(a)
    length = largest * scaled_length
    if not math.isfinite(length):
        raise ValueError("Length outside the finite range")
    return length


def unit(a: Vector) -> Vector:
    largest, scaled_length = _length_parts(a)
    if largest == 0:
        raise ValueError("The zero vector has no direction")
    return tuple((x / largest) / scaled_length for x in a)


def cosine(a: Vector, b: Vector) -> float:
    score = dot(unit(a), unit(b))
    # A rounding error just beyond an endpoint would make acos undefined.
    return min(1.0, max(-1.0, score))


def angle_degrees(a: Vector, b: Vector) -> float:
    return math.degrees(math.acos(cosine(a, b)))


def project(a: Vector, onto: Vector) -> Vector:
    """Use a unit direction so the answer is independent of its original length."""
    direction = unit(onto)
    return scale(direction, dot(a, direction))


def transpose(rows: Matrix) -> Matrix:
    _shape(rows)
    return tuple(zip(*rows, strict=True))


def matvec(rows: Matrix, vector: Vector) -> Vector:
    _shape(rows)
    return tuple(dot(row, vector) for row in rows)


def matmul(left: Matrix, right: Matrix) -> Matrix:
    _, width = _shape(left)
    height, _ = _shape(right)
    if width != height:
        raise ValueError("Left width must equal right height")
    columns = transpose(right)
    return tuple(tuple(dot(row, col) for col in columns) for row in left)


def rank(rows: Matrix) -> int:
    """Count pivots after forward elimination on a scaled working copy."""
    height, width = _shape(rows)
    largest = max(abs(x) for row in rows for x in row)
    if largest == 0:
        return 0
    work = [[x / largest for x in row] for row in rows]
    count = 0
    for col in range(width):
        pivot = max(range(count, height), key=lambda i: abs(work[i][col]))
        if abs(work[pivot][col]) <= REL_TOL:
            continue
        work[count], work[pivot] = work[pivot], work[count]
        for i in range(count + 1, height):
            factor = work[i][col] / work[count][col]
            for j in range(col, width):
                work[i][j] -= factor * work[count][j]
        count += 1
        if count == height:
            break
    return count


def independent(vectors: Matrix) -> bool:
    """Treat each vector as a row. The empty family is independent."""
    return not vectors or rank(vectors) == len(vectors)


def gram_schmidt(vectors: Iterable[Vector]) -> Matrix:
    """Remove previously covered directions from each successive remainder."""
    basis: list[Vector] = []
    width = None
    for vector in vectors:
        if width is None:
            width = len(vector)
        if len(vector) != width:
            raise ValueError("Every vector must have the same dimension")
        original_length = magnitude(vector)
        remainder = vector
        for direction in basis:
            remainder = subtract(remainder, project(remainder, direction))
        if magnitude(remainder) > REL_TOL * original_length:
            basis.append(unit(remainder))
    return tuple(basis)
