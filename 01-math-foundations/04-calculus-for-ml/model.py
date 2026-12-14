"""A frozen feature contribution, a trainable line and a binary loss."""

import math
from collections.abc import Callable

from calculus import Vector

Batch = tuple[tuple[float, float], ...]
SAMPLES: Batch = ((1.0, 6.0), (3.0, 10.0))
START = (1.0, 4.0)
RATE = 0.05


def single_loss(weight: float) -> float:
    """First row of the previous layer on (3, 4), with the second weight fixed."""
    prediction = 3 * weight + 4
    return (prediction - 10) ** 2


def mse_and_gradient(
    parameters: Vector, samples: Batch = SAMPLES
) -> tuple[float, Vector]:
    """Compute mean loss and both partial derivatives at the SAME parameters."""
    if not samples:
        raise ValueError("An empty batch has no mean")
    weight, bias = parameters
    squared_error = dw = db = 0.0
    for x, target in samples:
        error = weight * x + bias - target
        squared_error += error * error
        dw += 2 * error * x
        db += 2 * error
    if not all(map(math.isfinite, (squared_error, dw, db))):
        raise ValueError("The batch produced a nonfinite result")
    size = len(samples)
    return squared_error / size, (dw / size, db / size)


def update(point: Vector, slopes: Vector, rate: float) -> Vector:
    """Take a simultaneous step from one snapshot of the parameters."""
    if not point or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Use a nonempty point and a finite positive learning rate")
    result = tuple(x - rate * g for x, g in zip(point, slopes, strict=True))
    if not all(map(math.isfinite, result)):
        raise ValueError("The update produced nonfinite parameters")
    return result


def descend(
    slope: Callable[[Vector], Vector], start: Vector, rate: float, steps: int
) -> Vector:
    if steps < 0:
        raise ValueError("Step count cannot be negative")
    point = start
    for _ in range(steps):
        point = update(point, slope(point), rate)
    return point


def sigmoid(score: float) -> float:
    if not math.isfinite(score):
        raise ValueError("Expected a finite score")
    small = math.exp(-abs(score))
    return 1 / (1 + small) if score >= 0 else small / (1 + small)


def binary_loss(score: float, label: int) -> tuple[float, float]:
    """Binary cross-entropy and its derivative with respect to the raw score."""
    if label not in (0, 1) or not math.isfinite(score):
        raise ValueError("Use a binary label and a finite score")
    signed = score if label == 0 else -score
    value = max(signed, 0.0) + math.log1p(math.exp(-abs(score)))
    slope = sigmoid(score) if label == 0 else -sigmoid(-score)
    return value, slope
