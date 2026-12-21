"""Small probability models for discrete outcomes and continuous measurements."""

import math
from collections.abc import Sequence

Vector = Sequence[float]


def check_pmf(weights: Vector) -> None:
    if not weights or any(not 0 <= p <= 1 for p in weights):
        raise ValueError("Expected probabilities between zero and one.")
    if not math.isclose(math.fsum(weights), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Probabilities must sum to one.")


def conditional(joint: float, given: float) -> float:
    """Both inputs refer to the same population."""
    if not 0 <= joint <= given <= 1 or given == 0:
        raise ValueError("Require 0 <= joint <= given <= 1 and given > 0.")
    return joint / given


def marginals(table: Sequence[Vector]) -> tuple[list[float], list[float]]:
    if not table or not table[0] or any(len(row) != len(table[0]) for row in table):
        raise ValueError("Expected a nonempty rectangular table.")
    check_pmf([cell for row in table for cell in row])
    return [math.fsum(row) for row in table], [math.fsum(col) for col in zip(*table)]


def independent(table: Sequence[Vector]) -> bool:
    """Test factorization of a supplied PMF, up to rounding error."""
    rows, cols = marginals(table)
    return all(
        math.isclose(cell, rows[i] * cols[j], rel_tol=1e-12, abs_tol=1e-15)
        for i, row in enumerate(table)
        for j, cell in enumerate(row)
    )


def bernoulli_pmf(k: int, p: float) -> float:
    if not 0 <= p <= 1:
        raise ValueError("Expected a probability between zero and one.")
    if k == 1:
        return p
    return 1 - p if k == 0 else 0.0


def categorical_pmf(index: int, weights: Vector) -> float:
    check_pmf(weights)
    return weights[index] if 0 <= index < len(weights) else 0.0


def poisson_pmf(k: int, rate: float) -> float:
    """The rate is the expected count per observation window."""
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("The count rate must be finite and nonnegative.")
    if not isinstance(k, int) or k < 0:
        return 0.0
    if rate == 0:
        return float(k == 0)
    # lgamma(k + 1) is log(k!) without constructing the factorial.
    return math.exp(k * math.log(rate) - rate - math.lgamma(k + 1))


def moments(values: Vector, weights: Vector) -> tuple[float, float]:
    """Return the mean and population variance of a finite distribution."""
    check_pmf(weights)
    if len(values) != len(weights) or not all(map(math.isfinite, values)):
        raise ValueError("Supply one finite value per probability.")
    mean = math.fsum(x * p for x, p in zip(values, weights))
    variance = math.fsum(p * (x - mean) ** 2 for x, p in zip(values, weights))
    return mean, variance


def uniform_width(a: float, b: float) -> float:
    if not math.isfinite(b - a) or a >= b:
        raise ValueError("Expected a positive finite interval width.")
    return b - a


def uniform_pdf(x: float, a: float, b: float) -> float:
    width = uniform_width(a, b)
    return 1 / width if a <= x <= b else 0.0


def check_normal(mean: float, sigma: float) -> None:
    if not math.isfinite(mean) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected a finite mean and positive finite deviation.")


def normal_pdf(x: float, mean: float, sigma: float) -> float:
    check_normal(mean, sigma)
    z = (x - mean) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2 * math.pi))


def normal_interval(a: float, b: float, mean: float, sigma: float) -> float:
    """Subtract normal tail areas on the side with better precision."""
    if not a <= b:
        raise ValueError("Expected ordered interval endpoints.")
    check_normal(mean, sigma)
    left = (a - mean) / sigma / math.sqrt(2)
    right = (b - mean) / sigma / math.sqrt(2)
    if left > 0.5:
        return (math.erfc(left) - math.erfc(right)) / 2
    if right < -0.5:
        return (math.erfc(-right) - math.erfc(-left)) / 2
    return (math.erf(right) - math.erf(left)) / 2
