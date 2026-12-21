"""Discrete information measures. All logarithmic results are in nats."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

Vector = Sequence[float]


def bits(nats: float) -> float:
    return nats / math.log(2)


def surprise(probability: float) -> float:
    """Cost of observing one event with the given probability."""
    if not 0 <= probability <= 1:
        raise ValueError("A probability must be between zero and one.")
    if probability == 0:
        return math.inf
    if probability == 1:
        return 0.0
    return -math.log(probability)


def validate(p: Vector) -> None:
    if not p or any(not 0 <= v <= 1 for v in p):
        raise ValueError("Expected a nonempty distribution with entries in [0, 1].")
    if not math.isclose(math.fsum(p), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Probabilities must sum to one.")


def entropy(p: Vector) -> float:
    validate(p)
    return math.fsum(pi * surprise(pi) for pi in p if pi > 0)


def cross_entropy(p: Vector, q: Vector) -> float:
    """Average cost under observations from p and predictions from q."""
    validate(p)
    validate(q)
    return math.fsum(pi * surprise(qi) for pi, qi in zip(p, q, strict=True) if pi > 0)


def kl_divergence(p: Vector, q: Vector) -> float:
    """Evaluate the log ratio directly so the CE identity is a separate check."""
    validate(p)
    validate(q)
    return math.fsum(
        pi * (surprise(qi) - surprise(pi))
        for pi, qi in zip(p, q, strict=True)
        if pi > 0
    )


@dataclass(frozen=True)
class Dependence:
    h_x: float
    h_y: float
    joint: float
    y_given_x: float
    mutual_information: float


def analyze_counts(counts: Sequence[Sequence[int]]) -> Dependence:
    """Rows represent X, columns represent Y. Unobserved groups have zero weight."""
    if not counts or not counts[0] or any(len(row) != len(counts[0]) for row in counts):
        raise ValueError("Counts must form a nonempty rectangular table.")
    if any(type(n) is not int or n < 0 for row in counts for n in row):
        raise ValueError("Expected nonnegative integer counts.")
    row_totals = [sum(row) for row in counts]
    total = sum(row_totals)
    if total == 0:
        raise ValueError("At least one observation is required.")

    px = [n / total for n in row_totals]
    py = [sum(column) / total for column in zip(*counts, strict=True)]
    joint = [n / total for row in counts for n in row]
    independent = [x * y for x in px for y in py]
    conditional = math.fsum(
        (size / total) * entropy([n / size for n in row])
        for row, size in zip(counts, row_totals, strict=True)
        if size > 0
    )
    return Dependence(
        entropy(px),
        entropy(py),
        entropy(joint),
        conditional,
        kl_divergence(joint, independent),
    )
