"""Transform independent uniform draws and check their distributions."""

import math
import random
from bisect import bisect_right
from collections.abc import Sequence
from itertools import accumulate

from probability import check_normal, check_pmf, uniform_width


def bernoulli(p: float, rng: random.Random) -> int:
    if not 0 <= p <= 1:
        raise ValueError("Expected a probability between zero and one.")
    return int(rng.random() < p)


def categorical(weights: Sequence[float], n: int, rng: random.Random) -> list[int]:
    check_pmf(weights)
    if n < 0:
        raise ValueError("The sample size cannot be negative.")
    edges = list(accumulate(weights))
    # Each interval includes its left edge and excludes its right edge.
    return [bisect_right(edges, rng.random() * edges[-1]) for _ in range(n)]


def uniform(a: float, b: float, rng: random.Random) -> float:
    return a + uniform_width(a, b) * rng.random()


def normal(mean: float, sigma: float, rng: random.Random) -> float:
    """Box-Muller transform. The first logarithm always has a positive argument."""
    check_normal(mean, sigma)
    radius = math.sqrt(-2 * math.log1p(-rng.random()))
    angle = math.tau * rng.random()
    return mean + sigma * radius * math.cos(angle)


def exponential(rate: float, rng: random.Random) -> float:
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("The waiting time rate must be positive and finite.")
    return -math.log1p(-rng.random()) / rate


def waiting_histogram(
    rate: float, n: int, seed: int
) -> list[tuple[float, float, float]]:
    """Return upper endpoints, empirical mass and exact mass including the tail."""
    if n < 1:
        raise ValueError("Use at least one observation.")
    rng = random.Random(seed)
    bounds = [0.25, 0.5, 0.75, 1.0, 1.5, math.inf]
    counts = [0] * len(bounds)
    for _ in range(n):
        x = exponential(rate, rng)
        counts[bisect_right(bounds, x)] += 1
    rows = []
    start = 0.0
    for end, count in zip(bounds, counts):
        mass = math.exp(-rate * start) - math.exp(-rate * end)
        rows.append((end, count / n, mass))
        start = end
    return rows


def sample_means(size: int, repeats: int, seed: int) -> list[float]:
    """Draw fresh U[0, 1) observations for every average."""
    if size < 1 or repeats < 1:
        raise ValueError("Batch size and repeat count must be positive.")
    rng = random.Random(seed)
    return [math.fsum(rng.random() for _ in range(size)) / size for _ in range(repeats)]
