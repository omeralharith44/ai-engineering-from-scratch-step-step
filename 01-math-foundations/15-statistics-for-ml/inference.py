"""Inference for independent units. For comparisons the sign is always B minus A."""

import math
from collections.abc import Iterable
from dataclasses import dataclass

from descriptive import Values, mean, stdev, values, variance
from tails import chi_tail, t_critical, t_probability


@dataclass(frozen=True)
class Test:
    statistic: float
    df: float
    p: float


@dataclass(frozen=True)
class MeanTest(Test):
    estimate: float
    se: float

    def interval(self, confidence: float = 0.95) -> tuple[float, float]:
        margin = t_critical(self.df, confidence) * self.se
        return self.estimate - margin, self.estimate + margin


def from_summary(estimate: float, se: float, df: float, null: float = 0.0) -> MeanTest:
    if not math.isfinite(se) or se <= 0:
        raise ValueError("The standard error must be positive and finite.")
    t = (estimate - null) / se
    return MeanTest(t, df, t_probability(t, df), estimate, se)


def one_sample(sample: Iterable[float], null: float = 0.0) -> MeanTest:
    x = values(sample, 2)
    return from_summary(mean(x), stdev(x) / math.sqrt(len(x)), len(x) - 1, null)


def differences(a: Iterable[float], b: Iterable[float]) -> Values:
    return values((right - left for left, right in zip(a, b, strict=True)), 2)


def paired(a: Iterable[float], b: Iterable[float]) -> MeanTest:
    return one_sample(differences(a, b))


def welch(a: Iterable[float], b: Iterable[float]) -> MeanTest:
    """Independent samples with potentially unequal population variances."""
    x, y = values(a, 2), values(b, 2)
    u, v = variance(x) / len(x), variance(y) / len(y)
    total = u + v
    if total == 0:
        raise ValueError("Both groups have zero variance.")
    # Normalized contributions keep very large variances out of the squares.
    df = 1 / ((u / total) ** 2 / (len(x) - 1) + (v / total) ** 2 / (len(y) - 1))
    return from_summary(mean(y) - mean(x), math.sqrt(total), df)


def cohens_d(a: Iterable[float], b: Iterable[float]) -> float:
    """Standardize the independent mean contrast by the pooled sample SD."""
    x, y = values(a, 2), values(b, 2)
    pooled = math.sqrt(
        ((len(x) - 1) * variance(x) + (len(y) - 1) * variance(y))
        / (len(x) + len(y) - 2)
    )
    if pooled == 0:
        raise ValueError("Pooled spread is zero.")
    return (mean(y) - mean(x)) / pooled


def paired_dz(a: Iterable[float], b: Iterable[float]) -> float:
    delta = differences(a, b)
    spread = stdev(delta)
    if spread == 0:
        raise ValueError("Paired differences have zero spread.")
    return mean(delta) / spread


def chi_squared(observed: Iterable[float], expected: Iterable[float]) -> Test:
    """Goodness of fit to a fixed distribution with no fitted parameters."""
    obs, exp = values(observed, 2), values(expected, 2)
    if any(x < 0 or not x.is_integer() for x in obs):
        raise ValueError("Observed counts must be nonnegative integers.")
    if any(e <= 0 for e in exp):
        raise ValueError("Every expected frequency must be positive.")
    if not math.isclose(math.fsum(obs), math.fsum(exp), rel_tol=1e-12):
        raise ValueError("The total frequency must match.")
    statistic = math.fsum((o - e) ** 2 / e for o, e in zip(obs, exp, strict=True))
    df = len(obs) - 1
    return Test(statistic, df, chi_tail(statistic, df))


def bonferroni(probabilities: Iterable[float]) -> Values:
    """Adjusted p-values for one prespecified family of tests."""
    ps = values(probabilities)
    if any(p < 0 or p > 1 for p in ps):
        raise ValueError("A probability must be between 0 and 1.")
    return tuple(min(1.0, p * len(ps)) for p in ps)
