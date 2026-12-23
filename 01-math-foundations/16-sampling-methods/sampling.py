"""Direct transforms, rejection, importance weights and Monte Carlo estimators."""

import math
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass

Function = Callable[[float], float]


def positive_count(n: int) -> None:
    if type(n) is not int or n < 1:
        raise ValueError("Choose a positive integer count.")


def positive(x: float) -> None:
    if not math.isfinite(x) or x <= 0:
        raise ValueError("Expected a finite positive number.")


def open_unit(rng: random.Random) -> float:
    """Avoid logarithms and quantiles at an open endpoint."""
    u = rng.random()
    while u == 0.0:
        u = rng.random()
    return u


def uniform(rng: random.Random, low: float, high: float) -> float:
    if not math.isfinite(high - low) or not low < high:
        raise ValueError("Use a finite interval of positive width.")
    return low + (high - low) * rng.random()


def exponential_quantile(u: float, rate: float) -> float:
    positive(rate)
    if not 0 <= u < 1:
        raise ValueError("Exponential quantiles here require 0 <= u < 1.")
    return -math.log1p(-u) / rate


def cauchy_quantile(u: float) -> float:
    if not 0 < u < 1:
        raise ValueError("Use an interior probability.")
    return math.tan(math.pi * (u - 0.5))


def normal_pair(rng: random.Random) -> tuple[float, float]:
    """Box-Muller produces two independent standard normals in exact arithmetic."""
    radius = math.sqrt(-2 * math.log(open_unit(rng)))
    angle = math.tau * rng.random()
    return radius * math.cos(angle), radius * math.sin(angle)


def beta_density(x: float) -> float:
    return 30 * x * (1 - x) ** 4 if 0 <= x <= 1 else 0.0


BETA_PEAK = beta_density(0.2)


@dataclass(frozen=True)
class Rejection:
    samples: tuple[float, ...]
    attempts: int

    @property
    def rate(self) -> float:
        return len(self.samples) / self.attempts


def reject_uniform(
    rng: random.Random,
    density: Function,
    low: float,
    high: float,
    ceiling: float,
    n: int,
    *,
    max_attempts: int | None = None
) -> Rejection:
    """Propose points uniformly in a rectangle and retain those below the curve."""
    positive_count(n)
    positive(ceiling)
    limit = 100 * n if max_attempts is None else max_attempts
    positive_count(limit)
    kept = []
    for attempt in range(1, limit + 1):
        x = uniform(rng, low, high)
        height = density(x)
        if not 0 <= height <= ceiling:
            raise ValueError("The density must fit inside the proposed envelope.")
        if rng.random() * ceiling < height:
            kept.append(x)
            if len(kept) == n:
                return Rejection(tuple(kept), attempt)
    raise RuntimeError("Proposal budget exhausted. Check the envelope and target.")


@dataclass(frozen=True)
class Estimate:
    raw: float
    weighted: float
    normalized: float
    ess: float


def importance(observations: Iterable[tuple[float, float]]) -> Estimate:
    """Each observation is (measured value, target probability / proposal probability)."""
    n = 0
    raw = weighted = mass = squares = 0.0
    for value, weight in observations:
        if not math.isfinite(value) or not math.isfinite(weight) or weight < 0:
            raise ValueError("Use finite measurements and finite nonnegative weights.")
        raw += value
        weighted += weight * value
        mass += weight
        squares += weight * weight
        n += 1
    if (
        mass <= 0
        or squares == 0
        or not all(map(math.isfinite, (raw, weighted, mass, squares)))
    ):
        raise ValueError("Weights need positive mass and representable sums.")
    return Estimate(
        raw / n, weighted / n, weighted / mass, (mass / math.sqrt(squares)) ** 2
    )


def integral(
    rng: random.Random,
    f: Function,
    a: float,
    b: float,
    n: int,
    *,
    stratified: bool = False
) -> float:
    """Use n independent uniform points or one point per equal-width stratum."""
    positive_count(n)
    width = b - a
    positive(width)

    def point(i: int) -> float:
        u = rng.random()
        return a + width * ((i + u) / n if stratified else u)

    return width * math.fsum(f(point(i)) for i in range(n)) / n


def estimate_pi(rng: random.Random, n: int) -> float:
    positive_count(n)
    hits = sum(rng.random() ** 2 + rng.random() ** 2 <= 1 for _ in range(n))
    return 4 * hits / n
