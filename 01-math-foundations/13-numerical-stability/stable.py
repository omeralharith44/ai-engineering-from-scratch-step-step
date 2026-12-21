"""Stable logit transformations and checks for small finite vectors."""

import math
from collections.abc import Iterable

Vector = tuple[float, ...]


def checked(stage: str, data: Iterable[float]) -> Vector:
    result = tuple(data)
    if not result:
        raise ValueError(f"{stage} is empty.")
    for i, value in enumerate(result):
        if not math.isfinite(value):
            raise FloatingPointError(f"{stage}[{i}] is {value}.")
    return result


def _shift(logits: Iterable[float]) -> tuple[float, Vector, float]:
    """Keep the small log normalizer separate from the common offset."""
    row = checked("logits", logits)
    peak = max(row)
    winner = row.index(peak)
    shifted = tuple(x - peak for x in row)
    tail = math.fsum(math.exp(x) for i, x in enumerate(shifted) if i != winner)
    return peak, shifted, math.log1p(tail)


def logsumexp(logits: Iterable[float]) -> float:
    peak, _, correction = _shift(logits)
    return peak + correction


def log_softmax(logits: Iterable[float]) -> Vector:
    _, shifted, correction = _shift(logits)
    return checked("log probabilities", (s - correction for s in shifted))


def softmax(logits: Iterable[float]) -> Vector:
    _, shifted, correction = _shift(logits)
    return tuple(math.exp(s - correction) for s in shifted)


def cross_entropy(logits: Iterable[float], target: int) -> float:
    _, shifted, correction = _shift(logits)
    if type(target) is not int or not 0 <= target < len(shifted):
        raise ValueError("Target must be a valid class index.")
    loss = correction - shifted[target]
    if not math.isfinite(loss):
        raise FloatingPointError("Loss is outside the finite output range.")
    return loss


def sigmoid(x: float) -> float:
    checked("score", (x,))
    t = math.exp(-abs(x))
    return 1 / (1 + t) if x >= 0 else t / (1 + t)


def binary_loss(x: float, target: int) -> float:
    checked("score", (x,))
    if type(target) is not int or target not in (0, 1):
        raise ValueError("Expected a binary label.")
    margin = x if target == 0 else -x
    return max(margin, 0.0) + math.log1p(math.exp(-abs(margin)))


def clip(data: Iterable[float], limit: float, *, by_norm: bool) -> Vector:
    row = checked("gradients", data)
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("Clipping needs a positive finite limit.")
    if not by_norm:
        return tuple(min(limit, max(-limit, x)) for x in row)
    # Normalize by the largest entry first, even if the full norm would overflow.
    peak = max(map(abs, row))
    if peak == 0:
        return row
    unit_scale = tuple(x / peak for x in row)
    length = math.hypot(*unit_scale)
    if peak <= limit / length:
        return row
    return tuple((x / length) * limit for x in unit_scale)


def layer_norm(
    row: Iterable[float], eps: float = 1e-5, gain: float = 1.0, bias: float = 0.0
) -> Vector:
    """One feature row with scalar gain and bias. Compute in scaled units."""
    values = checked("features", row)
    checked("normalization settings", (eps, gain, bias))
    if eps <= 0:
        raise ValueError("Use positive epsilon inside the square root.")
    root_eps = math.sqrt(eps)
    scale = max(root_eps, max(map(abs, values)))
    n = len(values)
    shifted = tuple(x / scale for x in values)
    mean = math.fsum(shifted) / n
    centered = tuple(x - mean for x in shifted)
    spread = math.hypot(*centered) / math.sqrt(n)
    denominator = math.hypot(spread, root_eps / scale)
    if not denominator:
        raise FloatingPointError("Normalization scale fell below the working range.")
    return checked("normalized", (gain * (x / denominator) + bias for x in centered))
