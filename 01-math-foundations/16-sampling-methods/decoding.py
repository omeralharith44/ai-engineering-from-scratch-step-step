"""Small, inspectable token distributions and differentiable sampling examples."""

import math
import random
from collections.abc import Iterable

from sampling import open_unit, positive

Vector = tuple[float, ...]
WORDS = (
    "the",
    "service",
    "returns",
    "a",
    "fast",
    "result",
    "after",
    "one",
    "cache",
    "hit",
)
COUNTS = (40, 25, 12, 8, 5, 4, 2, 2, 1, 1)
LOGITS = tuple(math.log(x) for x in COUNTS)


def vector(data: Iterable[float]) -> Vector:
    x = tuple(map(float, data))
    if not x or not all(map(math.isfinite, x)):
        raise ValueError("Provide a nonempty finite vector.")
    return x


def normalize(weights: Iterable[float]) -> Vector:
    w = vector(weights)
    total = math.fsum(w)
    if min(w) < 0 or total <= 0:
        raise ValueError("Use nonnegative weights with positive total mass.")
    return tuple(x / total for x in w)


def categorical(weights: Iterable[float], u: float) -> int:
    """Map a uniform draw to a half-open interval, skipping all zero masses."""
    if not 0 <= u < 1:
        raise ValueError("Use a draw in [0, 1).")
    probabilities = normalize(weights)
    cumulative = 0.0
    last = 0
    for i, p in enumerate(probabilities):
        if p > 0:
            last = i
            cumulative += p
            if u < cumulative:
                return i
    return last


def distribution(
    logits: Iterable[float],
    *,
    temperature: float = 1.0,
    k: int | None = None,
    p: float = 1.0
) -> Vector:
    """Scale, keep the top k, then take a nucleus within that distribution."""
    scores = vector(logits)
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Use a finite nonnegative temperature.")
    if k is not None and (type(k) is not int or not 1 <= k <= len(scores)):
        raise ValueError("k must index a nonempty subset of the vocabulary.")
    if not 0 < p <= 1:
        raise ValueError("p must lie in (0, 1].")
    best = max(range(len(scores)), key=scores.__getitem__)
    if temperature == 0 or k == 1:
        return tuple(float(i == best) for i in range(len(scores)))
    weights = [math.exp((score - scores[best]) / temperature) for score in scores]
    if k is None and p == 1:
        return normalize(weights)
    # Python's stable sort preserves the original token order at equal scores.
    ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]
    threshold = p * math.fsum(weights[i] for i in ranked)
    selected = [0.0] * len(scores)
    cumulative = 0.0
    for i in ranked:
        selected[i] = weights[i]
        cumulative += weights[i]
        if p < 1 and cumulative >= threshold:
            break
    return normalize(selected)


def reparameterize(
    mu: float, log_variance: float, epsilon: float
) -> tuple[float, float, float]:
    """Return the draw and its derivatives with respect to mean and log variance."""
    vector((mu, log_variance, epsilon))
    sigma = math.exp(0.5 * log_variance)
    positive(sigma)
    shift = sigma * epsilon
    return mu + shift, 1.0, shift / 2


def gumbel_noise(rng: random.Random) -> float:
    return -math.log(-math.log(open_unit(rng)))


def relaxed(
    logits: Iterable[float], noise: Iterable[float], tau: float
) -> tuple[Vector, Vector]:
    """Share one noise vector across the hard Gumbel-max and relaxed outcomes."""
    positive(tau)
    perturbed = tuple(x + g for x, g in zip(vector(logits), vector(noise), strict=True))
    return distribution(perturbed, temperature=0), distribution(
        perturbed, temperature=tau
    )


def soft_gradient(soft: Vector, rewards: Vector, tau: float) -> Vector:
    """Derivative of a weighted sum of relaxed coordinates with fixed noise."""
    positive(tau)
    probs = vector(soft)
    if min(probs) < 0 or not math.isclose(
        math.fsum(probs), 1.0, abs_tol=1e-12, rel_tol=0.0
    ):
        raise ValueError("Expected probabilities summing to one.")
    scores = vector(rewards)
    expected = math.fsum(x * r for x, r in zip(probs, scores, strict=True))
    return tuple(x * (r - expected) / tau for x, r in zip(probs, scores, strict=True))
