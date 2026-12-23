"""Summaries and associations for finite observations, one observation per row."""

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

Values = tuple[float, ...]
Rows = tuple[Values, ...]


def values(data: Iterable[float], minimum: int = 1) -> Values:
    result = tuple(map(float, data))
    if len(result) < minimum or not all(map(math.isfinite, result)):
        raise ValueError(f"Expected at least {minimum} finite observations.")
    return result


def mean(data: Iterable[float]) -> float:
    x = values(data)
    return math.fsum(x) / len(x)


def centered(data: Values) -> Values:
    # Remove a shared offset first, including for repeated decimal values.
    offsets = tuple(x - data[0] for x in data)
    middle = mean(offsets)
    return tuple(x - middle for x in offsets)


def variance(data: Iterable[float], *, sample: bool = True) -> float:
    x = values(data, 2 if sample else 1)
    residuals = centered(x)
    return math.fsum(r * r for r in residuals) / (len(x) - int(sample))


def stdev(data: Iterable[float], *, sample: bool = True) -> float:
    return math.sqrt(variance(data, sample=sample))


def _percentile(ordered: Values, percent: float) -> float:
    """Linear interpolation between zero-based positions in an ordered sample."""
    if not 0 <= percent <= 100:
        raise ValueError("Percentile must lie between 0 and 100.")
    position = (len(ordered) - 1) * (percent / 100)
    i = math.floor(position)
    fraction = position - i
    if fraction == 0:
        return ordered[i]
    return (1 - fraction) * ordered[i] + fraction * ordered[i + 1]


def percentile(data: Iterable[float], percent: float) -> float:
    return _percentile(tuple(sorted(values(data))), percent)


def median(data: Iterable[float]) -> float:
    return percentile(data, 50)


def modes(data: Iterable[float]) -> Values:
    """Return every mode, with an empty tuple when nothing repeats."""
    counts = Counter(values(data))
    peak = max(counts.values())
    if peak == 1:
        return ()
    return tuple(sorted(k for k, count in counts.items() if count == peak))


@dataclass(frozen=True)
class Summary:
    count: int
    mean: float
    modes: Values
    sample_sd: float
    span: float
    q1: float
    median: float
    q3: float
    p95: float
    p99: float

    @property
    def iqr(self) -> float:
        return self.q3 - self.q1


def describe(data: Iterable[float]) -> Summary:
    x = tuple(sorted(values(data, 2)))
    return Summary(
        len(x),
        mean(x),
        modes(x),
        stdev(x),
        x[-1] - x[0],
        *(_percentile(x, p) for p in (25, 50, 75, 95, 99)),
    )


def _inner(a: Values, b: Values) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def covariance_matrix(rows: Iterable[Iterable[float]]) -> Rows:
    """Sample covariance. Each column is a feature."""
    observations = tuple(values(row) for row in rows)
    if len(observations) < 2:
        raise ValueError("Covariance requires at least two observations.")
    columns = [centered(col) for col in zip(*observations, strict=True)]
    denominator = len(observations) - 1
    return tuple(tuple(_inner(x, y) / denominator for y in columns) for x in columns)


def pearson(a: Iterable[float], b: Iterable[float]) -> float:
    """Pearson is cosine similarity after centering both vectors."""
    x, y = centered(values(a, 2)), centered(values(b, 2))
    left, right = math.hypot(*x), math.hypot(*y)
    if left == 0 or right == 0:
        raise ValueError("Correlation is undefined for a constant input.")
    result = _inner(tuple(v / left for v in x), tuple(v / right for v in y))
    return max(-1.0, min(1.0, result))


def ranks(data: Iterable[float]) -> Values:
    """Average the occupied one-based ranks for tied values."""
    x = values(data)
    positions = sorted(range(len(x)), key=x.__getitem__)
    result = [0.0] * len(x)
    start = 0
    while start < len(x):
        stop = start + 1
        while stop < len(x) and x[positions[stop]] == x[positions[start]]:
            stop += 1
        middle = (start + 1 + stop) / 2
        for i in positions[start:stop]:
            result[i] = middle
        start = stop
    return tuple(result)


def spearman(a: Iterable[float], b: Iterable[float]) -> float:
    return pearson(ranks(a), ranks(b))
