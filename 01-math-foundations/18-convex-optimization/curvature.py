"""Small convexity probes and smooth objectives on the plane."""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

Point = tuple[float, float]
# Store a symmetric Hessian by its three independent entries (xx, xy, yy).
Hessian = tuple[float, float, float]
Scalar = Callable[[Point], float]


def valid(*xs: float) -> None:
    if not all(map(math.isfinite, xs)):
        raise ValueError("Use finite real values.")


def dot(x: Point, y: Point) -> float:
    return x[0] * y[0] + x[1] * y[1]


def move(x: Point, step: float, d: Point) -> Point:
    return x[0] + step * d[0], x[1] + step * d[1]


def chord_gap(f: Scalar, a: Point, b: Point, t: float) -> float:
    """Positive means the function is above the chord."""
    if not 0 <= t <= 1:
        raise ValueError("Use a fraction between zero and one.")
    valid(*a, *b)
    z = ((1 - t) * a[0] + t * b[0], (1 - t) * a[1] + t * b[1])
    left, right = f(z), (1 - t) * f(a) + t * f(b)
    valid(left, right)
    return left - right


@dataclass(frozen=True)
class Probe:
    violations: int
    worst_gap: float
    witness: tuple[Point, Point, float] | None


def probe(
    f: Scalar,
    samples: int = 2000,
    *,
    seed: int = 18,
    bounds: Point = (-3.0, 3.0),
    tolerance: float = 1e-10
) -> Probe:
    """Search a bounded square for counterexamples. A clean run proves nothing."""
    lo, hi = bounds
    valid(lo, hi, tolerance)
    if not lo < hi or type(samples) is not int or samples < 1 or tolerance < 0:
        raise ValueError("Check bounds, sample count and tolerance.")
    rng = random.Random(seed)

    def point() -> Point:
        return rng.uniform(lo, hi), rng.uniform(lo, hi)

    count, worst, witness = 0, 0.0, None
    for _ in range(samples):
        a, b, t = point(), point(), rng.random()
        gap = chord_gap(f, a, b, t)
        if gap > tolerance:
            count += 1
            if gap > worst:
                worst, witness = gap, (a, b, t)
    return Probe(count, worst, witness)


def spectrum(h: Hessian) -> Point:
    """Sorted eigenvalues of a real symmetric two by two Hessian."""
    a, b, c = h
    valid(a, b, c)
    mid = a / 2 + c / 2
    radius = math.hypot(a / 2 - c / 2, b)
    # Recover the smaller magnitude through the determinant to limit cancellation.
    large = mid + math.copysign(radius, mid)
    if large == 0:
        return 0.0, 0.0
    other = (a / large) * c - (b / large) * b
    valid(large, other)
    return min(large, other), max(large, other)


@dataclass(frozen=True)
class Surface:
    value: Scalar
    gradient: Callable[[Point], Point]
    hessian: Callable[[Point], Hessian]


def bowl(scale: float) -> Surface:
    valid(scale)
    if scale <= 0:
        raise ValueError("Use a positive scale.")
    return Surface(
        lambda p: scale * p[0] ** 2 + p[1] ** 2,
        lambda p: (2 * scale * p[0], 2 * p[1]),
        lambda p: (2 * scale, 0.0, 2.0),
    )


SIZES = (1, 2, 3, 4)
TIMES = (8, 12, 14, 17)


def timing_loss(p: Point) -> float:
    s, c = p
    return sum((s + k * c - t) ** 2 for k, t in zip(SIZES, TIMES, strict=True))


def timing_gradient(p: Point) -> Point:
    s, c = p
    return 2 * (4 * s + 10 * c - 51), 2 * (10 * s + 30 * c - 142)


TIMING = Surface(timing_loss, timing_gradient, lambda p: (8.0, 20.0, 60.0))


def valley_value(p: Point) -> float:
    x, y = p
    return (1 - x) ** 2 + 100 * (y - x * x) ** 2


def valley_gradient(p: Point) -> Point:
    x, y = p
    return 2 * (x - 1) - 400 * x * (y - x * x), 200 * (y - x * x)


def valley_hessian(p: Point) -> Hessian:
    x, y = p
    return 2 + 1200 * x * x - 400 * y, -400 * x, 200.0


VALLEY = Surface(valley_value, valley_gradient, valley_hessian)


def double_well(p: Point) -> float:
    """Two minima with unequal depths. The second coordinate is independent."""
    x, y = p
    return (x * x - 1) ** 2 + 0.2 * x + y * y


WELLS = Surface(
    double_well,
    lambda p: (4 * p[0] * (p[0] ** 2 - 1) + 0.2, 2 * p[1]),
    lambda p: (12 * p[0] ** 2 - 4, 0.0, 2.0),
)
