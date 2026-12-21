"""Stable class scores and ordered sequence probabilities."""

import math
from collections.abc import Sequence
from dataclasses import dataclass


def log_softmax(logits: Sequence[float]) -> list[float]:
    if not logits or not all(map(math.isfinite, logits)):
        raise ValueError("Supply at least one finite score and no infinities or NaNs.")
    peak = max(logits)
    shifted = [score - peak for score in logits]
    # One maximum contributes exp(0) = 1. Keep it separate for log1p.
    winner = shifted.index(0.0)
    rest = math.fsum(math.exp(s) for i, s in enumerate(shifted) if i != winner)
    log_total = math.log1p(rest)
    return [s - log_total for s in shifted]


def softmax(logits: Sequence[float]) -> list[float]:
    return [math.exp(lp) for lp in log_softmax(logits)]


def cross_entropy(logits: Sequence[float], target: int) -> float:
    """One example, one known class, no weighting or label smoothing."""
    if not 0 <= target < len(logits):
        raise ValueError("Target must be a valid zero-based class index.")
    return -log_softmax(logits)[target]


@dataclass(frozen=True)
class SequenceScore:
    index: int
    log_probability: float
    probability: float


def most_likely(candidates: Sequence[Sequence[float]]) -> SequenceScore:
    """Each row contains log P(token | prefix) for one full candidate."""
    if not candidates:
        raise ValueError("Supply at least one candidate.")
    totals = []
    for row in candidates:
        if not row or any(not lp <= 0 for lp in row):
            raise ValueError("Each row needs nonpositive log probabilities.")
        totals.append(math.fsum(row))
    winner = max(range(len(totals)), key=totals.__getitem__)
    best = totals[winner]
    return SequenceScore(winner, best, math.exp(best))
