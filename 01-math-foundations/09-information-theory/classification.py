"""Stable categorical loss, its logit gradient and token perplexity."""

import math
from collections.abc import Sequence

from information import Vector, validate


def log_softmax(logits: Vector) -> tuple[float, ...]:
    """Compute log probabilities without taking the log of a rounded probability."""
    if not logits or not all(math.isfinite(z) for z in logits):
        raise ValueError("Logits must be finite and nonempty.")
    winner = max(range(len(logits)), key=logits.__getitem__)
    shifted = [z - logits[winner] for z in logits]
    # The winning term is exp(0) = 1. Keep the small remaining mass separate.
    tail = math.fsum(math.exp(z) for i, z in enumerate(shifted) if i != winner)
    normalizer = math.log1p(tail)
    return tuple(z - normalizer for z in shifted)


def target(label: int, classes: int, epsilon: float = 0.0) -> tuple[float, ...]:
    """Mix a one-hot label with a uniform distribution over all classes."""
    if type(classes) is not int or type(label) is not int or not 0 <= label < classes:
        raise ValueError("Label must be an integer in the class range.")
    if not 0 <= epsilon <= 1:
        raise ValueError("Smoothing must be between zero and one.")
    weights = [epsilon / classes] * classes
    weights[label] += 1 - epsilon
    return tuple(weights)


def loss_and_gradient(p: Vector, logits: Vector) -> tuple[float, tuple[float, ...]]:
    """Cross-entropy and derivative with respect to each raw score."""
    validate(p)
    log_q = log_softmax(logits)
    loss = -math.fsum(
        pi * log_qi for pi, log_qi in zip(p, log_q, strict=True) if pi > 0
    )
    gradient = tuple(math.exp(log_qi) - pi for pi, log_qi in zip(p, log_q, strict=True))
    return loss, gradient


def mean_nll(predictions: Sequence[tuple[int, Vector]]) -> float:
    """Mean negative log-likelihood per scored token, in nats."""
    if not predictions:
        raise ValueError("At least one scored token is required.")
    classes = len(predictions[0][1])

    def token_cost(label: int, scores: Vector) -> float:
        if len(scores) != classes:
            raise ValueError("Vocabulary size must be consistent.")
        if type(label) is not int or not 0 <= label < classes:
            raise ValueError("Token index outside the vocabulary.")
        return -log_softmax(scores)[label]

    return math.fsum(token_cost(y, z) for y, z in predictions) / len(predictions)


def perplexity(predictions: Sequence[tuple[int, Vector]]) -> float:
    """Exponentiate once, after averaging over tokens."""
    try:
        return math.exp(mean_nll(predictions))
    except OverflowError:
        # A finite log loss can exceed the range of an exponentiated float.
        return math.inf
