"""Centered differences and a small affine map with a hand-derived gradient."""

import math
from collections.abc import Callable

from stable import Vector, checked

# Six weights in row order, three biases, then two input values.
POINT = (1.0, -1.0, 0.5, 2.0, -1.0, 0.25, 0.0, 1.0, -0.5, 2.0, -1.0)
TARGET = (1.0, 0.0, -1.0)


def centered(f: Callable[[Vector], float], point: Vector, h: float) -> Vector:
    if not math.isfinite(h) or h <= 0:
        raise ValueError("Use a positive finite step.")
    point = checked("parameters", point)
    answer = []
    for i, x in enumerate(point):
        hi, lo = x + h, x - h
        if hi == x or lo == x:
            raise ValueError(f"Step lost to rounding at parameter {i}.")
        checked("perturbations", (hi, lo))
        plus = point[:i] + (hi,) + point[i + 1 :]
        minus = point[:i] + (lo,) + point[i + 1 :]
        a, b = checked("objective", (f(plus), f(minus)))
        answer.append((a - b) / (2 * h))
    return checked("numerical gradient", answer)


def mismatches(
    actual: Vector, expected: Vector, *, atol: float = 1e-8, rtol: float = 1e-6
) -> tuple[int, ...]:
    checked("analytic", actual)
    checked("numeric", expected)
    if len(actual) != len(expected):
        raise ValueError("Gradient lengths differ.")
    if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError("Invalid gradient tolerance.")
    return tuple(
        i
        for i, (a, b) in enumerate(zip(actual, expected, strict=True))
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
    )


def residuals(params: Vector) -> Vector:
    if len(params) != 11:
        raise ValueError("Expected six weights, three biases and two input values.")
    checked("parameters", params)
    a, b = params[-2:]
    return checked(
        "residuals",
        (
            params[2 * i] * a + params[2 * i + 1] * b + params[6 + i] - y
            for i, y in enumerate(TARGET)
        ),
    )


def objective(params: Vector) -> float:
    return 0.5 * math.fsum(r * r for r in residuals(params))


def backward(params: Vector) -> Vector:
    r = residuals(params)
    dw = tuple(error * x for error in r for x in params[-2:])
    dx = tuple(math.fsum(params[2 * i + j] * r[i] for i in range(3)) for j in range(2))
    return checked("analytic gradient", dw + r + dx)


def step_study() -> list[tuple[float, float, float]]:
    """Absolute derivative errors for exp at x=1 before the step disappears."""
    rows = []
    for power in range(1, 16):
        h = 10.0 ** (-power)
        forward = (math.exp(1 + h) - math.exp(1)) / h
        symmetric = centered(lambda x: math.exp(x[0]), (1.0,), h)[0]
        rows.append((h, abs(forward - math.e), abs(symmetric - math.e)))
    return rows
