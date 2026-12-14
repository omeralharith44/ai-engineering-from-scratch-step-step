"""Solve the characteristic equation for a real 2 x 2 matrix."""

import math

from transforms import Matrix, Vector, determinant

Root = float | complex


def eigenvalues(matrix: Matrix) -> tuple[Root, Root]:
    """Return both roots, including multiplicity and complex conjugates."""
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise ValueError("The characteristic solver requires a 2 x 2 matrix")
    largest = max(abs(x) for row in matrix for x in row)
    if math.isfinite(largest) and largest != 0 and not 1e-100 <= largest <= 1e100:
        scaled = tuple(tuple(x / largest for x in row) for row in matrix)
        one, two = eigenvalues(scaled)
        return one * largest, two * largest
    det = determinant(matrix)
    (a, b), (c, d) = matrix
    trace = a + d
    # Expanded form of trace**2 - 4*det avoids subtracting two large squares.
    delta = (a - d) * (a - d) + 4 * b * c
    if not all(map(math.isfinite, (trace, det, delta))):
        raise ValueError("Characteristic coefficients outside the finite range")
    if delta < 0:
        first = complex(trace / 2, math.sqrt(-delta) / 2)
        return first, first.conjugate()
    if delta == 0:
        return trace / 2, trace / 2

    # Choose the root with no cancellation first. The product of roots is det.
    large = (trace + math.copysign(math.sqrt(delta), trace)) / 2
    small = det / large
    return max(large, small), min(large, small)


def _unit_direction(matrix: Matrix, value: float) -> Vector:
    """A vector perpendicular to a nonzero row of A - value*I is in its kernel."""
    (a, b), (c, d) = matrix
    rows = ((a - value, b), (c, d - value))
    x, y = max(rows, key=lambda row: math.hypot(*row))
    length = math.hypot(x, y)
    # Either sign works. Keep the first nonzero coordinate positive for display.
    sign = -1 if y < 0 or (y == 0 and x > 0) else 1
    return sign * y / length, -sign * x / length


def real_pairs(matrix: Matrix) -> tuple[tuple[float, Vector], ...]:
    """Return one unit vector per independent real eigendirection selected."""
    first, second = eigenvalues(matrix)
    if isinstance(first, complex) or isinstance(second, complex):
        return ()
    if first == second:
        if matrix == ((first, 0), (0, first)):
            return ((first, (1.0, 0.0)), (first, (0.0, 1.0)))
        return ((first, _unit_direction(matrix, first)),)
    return tuple((value, _unit_direction(matrix, value)) for value in (first, second))


def diagonalize(matrix: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    """Return V, D and V inverse for a usable real eigenbasis."""
    pairs = real_pairs(matrix)
    if len(pairs) != 2:
        raise ValueError("Two independent real eigenvectors are required")
    (first, u), (second, v) = pairs
    basis = ((u[0], v[0]), (u[1], v[1]))
    diagonal = ((first, 0.0), (0.0, second))
    area = determinant(basis)
    if abs(area) < 1e-12:
        raise ValueError("Eigenvectors are too close to parallel for this lab")
    (a, b), (c, d) = basis
    inverse = ((d / area, -b / area), (-c / area, a / area))
    return basis, diagonal, inverse
