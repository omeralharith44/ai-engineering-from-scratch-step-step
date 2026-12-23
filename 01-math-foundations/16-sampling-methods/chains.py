"""Random-walk Metropolis and two Gibbs updates built from uniform draws."""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from sampling import normal_pair, open_unit, positive, positive_count

Point = tuple[float, float]
Path = tuple[Point, ...]
LogTarget = Callable[[float, float], float]
Conditional = Callable[[float], tuple[float, float]]


def log_target(x: float, y: float) -> float:
    """Unnormalized, symmetric target with two regions of high density."""
    return -0.5 * (x * x * y * y + x * x + y * y - 8 * x - 8 * y)


def conditional(other: float) -> tuple[float, float]:
    """Conditional mean and SD for either coordinate of log_target."""
    precision = 1 + other * other
    return 4 / precision, 1 / math.sqrt(precision)


def correlated(rho: float) -> Conditional:
    """Both Gaussian marginals have zero mean and unit variance."""
    if not -1 < rho < 1:
        raise ValueError("The correlation must lie strictly between -1 and 1.")
    sd = math.sqrt(1 - rho * rho)
    return lambda other: (rho * other, sd)


def check_steps(n: int, warmup: int) -> None:
    positive_count(n)
    if type(warmup) is not int or warmup < 0:
        raise ValueError("Warmup must be a nonnegative integer.")


@dataclass(frozen=True)
class Chain:
    states: Path
    accepted: int

    @property
    def rate(self) -> float:
        return self.accepted / len(self.states)


def metropolis(
    rng: random.Random,
    target: LogTarget,
    n: int,
    *,
    scale: float,
    warmup: int = 1000,
    start: Point = (0.0, 0.0)
) -> Chain:
    """Gaussian random walk. The symmetric proposal terms cancel."""
    check_steps(n, warmup)
    positive(scale)
    x, y = start
    current = target(x, y)
    if not all(map(math.isfinite, (x, y, current))):
        raise ValueError("Start at a finite state with positive density.")
    accepted = 0
    path = []
    for step in range(n + warmup):
        a, b = normal_pair(rng)
        candidate = (x + scale * a, y + scale * b)
        proposed = target(*candidate)
        if math.isnan(proposed) or proposed == math.inf:
            raise ValueError("Invalid target log density.")
        if math.log(open_unit(rng)) < min(0.0, proposed - current):
            x, y = candidate
            current = proposed
            if step >= warmup:
                accepted += 1
        if step >= warmup:
            # A rejection is a repeated state. Removing it distorts the sample.
            path.append((x, y))
    return Chain(tuple(path), accepted)


def gibbs(
    rng: random.Random, parameters: Conditional, n: int, *, warmup: int = 1000
) -> Path:
    """Alternate normal conditionals with the same parameter rule for both axes."""
    check_steps(n, warmup)
    y = 0.0
    path = []
    for step in range(n + warmup):
        a, b = normal_pair(rng)
        mu, sd = parameters(y)
        x = mu + sd * a
        mu, sd = parameters(x)
        y = mu + sd * b
        if step >= warmup:
            path.append((x, y))
    return tuple(path)


def correlation(pairs: Path) -> float:
    n = len(pairs)
    if n < 2:
        raise ValueError("At least two pairs are required.")
    mx = math.fsum(x for x, _ in pairs) / n
    my = math.fsum(y for _, y in pairs) / n
    centered = [(x - mx, y - my) for x, y in pairs]
    xx = math.fsum(x * x for x, _ in centered)
    yy = math.fsum(y * y for _, y in centered)
    if xx * yy == 0:
        raise ValueError("Correlation requires variation on both axes.")
    return math.fsum(x * y for x, y in centered) / math.sqrt(xx * yy)


def lag_one(path: Path) -> float:
    """Lag-one correlation of x minus y, sensitive to movement between regions."""
    contrast = [x - y for x, y in path]
    return correlation(tuple(zip(contrast[:-1], contrast[1:], strict=True)))
