"""Linear maps on 2D and 3D column vectors with explicit axis conventions."""

import math

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]


def _dimension(matrix: Matrix) -> int:
    n = len(matrix)
    if n not in (2, 3) or any(len(row) != n for row in matrix):
        raise ValueError("Expected a square 2D or 3D transformation")
    if not all(math.isfinite(x) for row in matrix for x in row):
        raise ValueError("Matrix entries must be finite")
    return n


def apply(matrix: Matrix, point: Vector) -> Vector:
    """Multiply a real matrix by a column, represented as a tuple."""
    if _dimension(matrix) != len(point):
        raise ValueError("Point dimension must match the matrix")
    if not all(map(math.isfinite, point)):
        raise ValueError("Point coordinates must be finite")
    return tuple(
        math.fsum(a * x for a, x in zip(row, point, strict=True)) for row in matrix
    )


def multiply(left: Matrix, right: Matrix) -> Matrix:
    """Each column of the result is the image of a column of the right matrix."""
    if _dimension(left) != _dimension(right):
        raise ValueError("Cannot compose transformations of different dimensions")
    columns = [apply(left, col) for col in zip(*right, strict=True)]
    return tuple(zip(*columns, strict=True))


def compose(first: Matrix, *steps: Matrix) -> Matrix:
    """Accept steps in execution order. Each later step multiplies on the left."""
    _dimension(first)
    result = first
    for step in steps:
        result = multiply(step, result)
    return result


def determinant(matrix: Matrix) -> float:
    if _dimension(matrix) == 2:
        (a, b), (c, d) = matrix
        return a * d - b * c
    (a, b, c), (d, e, f), (g, h, i) = matrix
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def rotation(degrees: float, *, axis: str | None = None) -> Matrix:
    """Rotate counterclockwise in the plane or by the right-hand rule in 3D."""
    if not math.isfinite(degrees):
        raise ValueError("Angle must be finite")
    if degrees % 90 == 0:
        # Exact quarter turns avoid a spurious imaginary part at 180 degrees.
        c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(degrees % 360 / 90)]
    else:
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
    if axis is None:
        return ((c, -s), (s, c))
    if axis == "x":
        return ((1, 0, 0), (0, c, -s), (0, s, c))
    if axis == "y":
        return ((c, 0, s), (0, 1, 0), (-s, 0, c))
    if axis == "z":
        return ((c, -s, 0), (s, c, 0), (0, 0, 1))
    raise ValueError("Choose x, y or z for a 3D rotation")


def scale(*factors: float) -> Matrix:
    if len(factors) not in (2, 3) or not all(map(math.isfinite, factors)):
        raise ValueError("Provide two or three finite scale factors")
    return tuple(
        tuple(factor if i == j else 0.0 for j in range(len(factors)))
        for i, factor in enumerate(factors)
    )


def shear(
    factor: float, *, target: str = "x", source: str = "y", dim: int = 2
) -> Matrix:
    """Add factor times the source coordinate to the target coordinate."""
    if dim not in (2, 3) or not math.isfinite(factor):
        raise ValueError("Expected dimension two or three and a finite shear")
    axes = tuple("xyz"[:dim])
    if target == source or target not in axes or source not in axes:
        raise ValueError("Choose two different axes in the selected space")
    rows = [list(row) for row in scale(*([1.0] * dim))]
    rows[axes.index(target)][axes.index(source)] = factor
    return tuple(tuple(row) for row in rows)


def reflect(across: str) -> Matrix:
    """Keep the named axis (2D) or plane (3D) fixed."""
    factors = {
        "x": (1, -1),
        "y": (-1, 1),
        "xy": (1, 1, -1),
        "xz": (1, -1, 1),
        "yz": (-1, 1, 1),
    }
    if across not in factors:
        raise ValueError("Choose x, y, xy, xz or yz for reflection")
    return scale(*factors[across])
