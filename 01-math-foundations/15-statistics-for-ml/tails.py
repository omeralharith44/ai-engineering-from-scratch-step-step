"""Two-sided Student tails and integer-df chi-square tails without SciPy."""

import math
from functools import lru_cache


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Evaluate the beta continued fraction denominator with modified Lentz."""

    def nonzero(value: float) -> float:
        return value if abs(value) > 1e-280 else math.copysign(1e-280, value)

    result = left = 1.0
    right = 0.0
    for index in range(1, 1001):
        m = index // 2
        if index % 2:
            coefficient = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        else:
            coefficient = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        left = nonzero(1 + coefficient / left)
        right = 1 / nonzero(1 + coefficient * right)
        ratio = left * right
        result *= ratio
        if index % 2 and index >= 3 and abs(ratio - 1) < 2e-15:
            return result
    raise ArithmeticError("The beta fraction did not converge.")


def t_probability(t: float, df: float) -> float:
    """Return P(|T| >= |t|). Evaluate a small tail directly."""
    if not math.isfinite(t) or not math.isfinite(df) or df < 1:
        raise ValueError("Use a finite statistic and at least one degree of freedom.")
    ratio = abs(t) / math.sqrt(df)
    square = ratio * ratio
    if square == 0:
        return 1.0
    a, b = df / 2, 0.5
    # For x near one, evaluate the reflected expression at 1-x instead.
    reflect = square < (b + 1) / (a + 1)
    if reflect:
        a, b = b, a
        x = square / (1 + square)
        log_x = math.log(x)
        log_complement = -math.log1p(square)
    else:
        x = 1 / (1 + square)
        log_x = -math.log1p(square) if math.isfinite(square) else -2 * math.log(ratio)
        log_complement = math.log1p(-x)
    log_density = (
        a * log_x
        + b * log_complement
        + math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
    )
    area = math.exp(log_density) / (a * _beta_fraction(a, b, x))
    return max(0.0, min(1.0, 1 - area if reflect else area))


@lru_cache(maxsize=128)
def t_critical(df: float, confidence: float = 0.95) -> float:
    """Invert the two-sided probability by bracketing, then bisection."""
    if not 0 < confidence < 1:
        raise ValueError("Confidence must lie strictly between zero and one.")
    low, high = 0.0, 1.0
    while t_probability(high, df) > 1 - confidence:
        high *= 2
    for _ in range(60):
        middle = (low + high) / 2
        if t_probability(middle, df) > 1 - confidence:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def chi_tail(statistic: float, df: int) -> float:
    """Build the upper tail using the recurrence for half-integer gamma shapes."""
    if type(df) is not int or df < 1 or not math.isfinite(statistic) or statistic < 0:
        raise ValueError(
            "Use a nonnegative statistic and positive integer degrees of freedom."
        )
    z = statistic / 2
    if z == 0:
        return 1.0
    # Start at one or two degrees of freedom, then advance in steps of two.
    base = 1 if df % 2 else 2
    initial = math.erfc(math.sqrt(z)) if base == 1 else math.exp(-z)
    extra = math.fsum(
        math.exp(i / 2 * math.log(z) - z - math.lgamma(i / 2 + 1))
        for i in range(base, df, 2)
    )
    return min(1.0, initial + extra)
