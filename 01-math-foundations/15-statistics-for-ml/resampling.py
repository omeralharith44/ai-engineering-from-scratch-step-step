"""Percentile bootstrap. A row is the independent unit, possibly a whole pair."""

import math
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TypeVar

from descriptive import Values, mean, percentile, stdev

T = TypeVar("T")


@dataclass(frozen=True)
class Bootstrap:
    estimate: float
    replicates: Values

    @property
    def se(self) -> float:
        return stdev(self.replicates)

    def interval(self, confidence: float = 0.95) -> tuple[float, float]:
        if not 0 < confidence < 1:
            raise ValueError("Confidence must lie strictly between zero and one.")
        tail = 50 * (1 - confidence)
        return percentile(self.replicates, tail), percentile(
            self.replicates, 100 - tail
        )


def bootstrap(
    rows: Iterable[T],
    statistic: Callable[[tuple[T, ...]], float],
    *,
    draws: int = 10000,
    seed: int = 15
) -> Bootstrap:
    """Draw as many rows as observed, with replacement, for each replicate."""
    original = tuple(rows)
    n = len(original)
    if n < 2 or type(draws) is not int or draws < 2:
        raise ValueError("Use at least two observations and two replicates.")
    rng = random.Random(seed)

    def evaluate(sample: tuple[T, ...]) -> float:
        estimate = statistic(sample)
        if not math.isfinite(estimate):
            raise ValueError("The statistic must be finite on every resample.")
        return estimate

    point = evaluate(original)
    results = []
    for _ in range(draws):
        sample = tuple(original[rng.randrange(n)] for _ in range(n))
        results.append(evaluate(sample))
    return Bootstrap(point, tuple(results))


def mean_change(pairs: tuple[tuple[float, float], ...]) -> float:
    return mean(b - a for a, b in pairs)
