"""Small finite-difference checks for smooth, real-valued functions."""

import math
from collections.abc import Callable

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
Scalar = Callable[[float], float]
Objective = Callable[[Vector], float]


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def _neighbors(x: float, h: float) -> tuple[float, float]:
    """Reject a perturbation that disappears at the current floating-point scale."""
    if _finite(h) <= 0:
        raise ValueError("The difference step must be positive")
    lo, hi = _finite(x - h), _finite(x + h)
    if not lo < x < hi:
        raise ValueError("The step is too small to change the input")
    return lo, hi


def derivative(f: Scalar, x: float, h: float = 1e-5) -> float:
    """Estimate a local slope. A central estimate alone cannot detect a corner."""
    lo, hi = _neighbors(x, h)
    return _finite((f(hi) - f(lo)) / (hi - lo))


def second_derivative(f: Scalar, x: float, h: float = 1e-3) -> float:
    return derivative(lambda t: derivative(f, t, h), x, h)


def gradient(f: Objective, point: Vector, h: float = 1e-5) -> Vector:
    """Probe each coordinate twice, keeping all other coordinates fixed."""
    if not point:
        raise ValueError("A gradient needs at least one coordinate")
    result = []
    for i, x in enumerate(point):
        lo, hi = _neighbors(x, h)
        left = point[:i] + (lo,) + point[i + 1 :]
        right = point[:i] + (hi,) + point[i + 1 :]
        result.append(_finite((f(right) - f(left)) / (hi - lo)))
    return tuple(result)


def jacobian(
    function: Callable[[Vector], Vector], point: Vector, h: float = 1e-5
) -> Matrix:
    """Each output contributes a row. Each input contributes a column."""
    if not point:
        raise ValueError("A Jacobian needs at least one input")
    baseline = function(point)
    if not baseline or not all(map(math.isfinite, baseline)):
        raise ValueError("Expected a finite, nonempty output")
    columns = []
    for i, x in enumerate(point):
        lo, hi = _neighbors(x, h)
        left = function(point[:i] + (lo,) + point[i + 1 :])
        right = function(point[:i] + (hi,) + point[i + 1 :])
        if len(left) != len(baseline) or len(right) != len(baseline):
            raise ValueError("Output size must stay fixed")
        columns.append(
            tuple(
                _finite((b - a) / (hi - lo)) for a, b in zip(left, right, strict=True)
            )
        )
    return tuple(zip(*columns, strict=True))


def hessian_2d(f: Objective, point: Vector, h: float = 1e-3) -> Matrix:
    """A symmetric nine-point stencil for a smooth two-variable function."""
    x, y = point
    xm, xp = _neighbors(x, h)
    ym, yp = _neighbors(y, h)
    step = _finite(h * h)
    if step == 0:
        raise ValueError("The squared step is too small")
    center = f(point)
    xx = (f((xp, y)) - 2 * center + f((xm, y))) / step
    yy = (f((x, yp)) - 2 * center + f((x, ym))) / step
    xy = (f((xp, yp)) - f((xp, ym)) - f((xm, yp)) + f((xm, ym))) / (4 * step)
    return ((_finite(xx), _finite(xy)), (xy, _finite(yy)))


def curvature(matrix: Matrix, tolerance: float = 1e-7) -> tuple[Vector, str]:
    """Classify a stationary point given its symmetric 2D Hessian."""
    (a, b), (c, d) = matrix
    if b != c or not all(map(math.isfinite, (a, b, c, d))) or _finite(tolerance) < 0:
        raise ValueError("Expected a finite symmetric matrix and nonnegative tolerance")
    center = (a + d) / 2
    radius = math.hypot((a - d) / 2, b)
    low, high = center - radius, center + radius
    if low > tolerance:
        kind = "minimum"
    elif high < -tolerance:
        kind = "maximum"
    elif low < -tolerance and high > tolerance:
        kind = "saddle"
    else:
        kind = "inconclusive"
    return (low, high), kind


def taylor(
    value: float, slope: float, second: float, shift: float
) -> tuple[float, float]:
    """Return the first- and second-order approximations at a displacement."""
    linear = value + slope * shift
    return linear, linear + second * shift**2 / 2


def midpoint_integral(f: Scalar, start: float, stop: float, intervals: int) -> float:
    if intervals <= 0:
        raise ValueError("Use at least one interval")
    width = _finite(stop - start) / intervals
    areas = (width * f(start + (i + 0.5) * width) for i in range(intervals))
    return _finite(math.fsum(areas))
