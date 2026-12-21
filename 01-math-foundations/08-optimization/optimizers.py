"""One update at a time, with immutable parameters and explicit optimizer memory."""

import math
from dataclasses import dataclass

Vector = tuple[float, ...]


def check_decay(value: float) -> None:
    if not 0 <= value < 1:
        raise ValueError("A memory coefficient must be in [0, 1).")


def check_epsilon(value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Epsilon must be positive and finite.")


@dataclass(frozen=True)
class State:
    weights: Vector
    step: int = 0
    first: Vector = ()
    second: Vector = ()


def advance(
    state: State,
    direction: Vector,
    rate: float,
    first: Vector = (),
    second: Vector = (),
) -> State:
    """Apply a direction only after all coordinates have been computed."""
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("Expected a finite nonnegative learning rate.")
    if not state.weights or len(direction) != len(state.weights):
        raise ValueError("Provide one gradient per weight.")
    updated = tuple(w - rate * d for w, d in zip(state.weights, direction, strict=True))
    if not all(math.isfinite(x) for group in (updated, first, second) for x in group):
        raise FloatingPointError("Nonfinite weights or optimizer memory.")
    return State(updated, state.step + 1, first, second)


def gd(state: State, gradient: Vector, rate: float) -> State:
    return advance(state, gradient, rate)


def momentum(
    state: State, gradient: Vector, rate: float, *, beta: float = 0.9
) -> State:
    check_decay(beta)
    old = state.first or (0.0,) * len(gradient)
    velocity = tuple(beta * v + g for v, g in zip(old, gradient, strict=True))
    return advance(state, velocity, rate, first=velocity)


def squared_average(previous: Vector, gradient: Vector, decay: float) -> Vector:
    check_decay(decay)
    old = previous or (0.0,) * len(gradient)
    return tuple(
        decay * s + (1 - decay) * g**2 for s, g in zip(old, gradient, strict=True)
    )


def rmsprop(
    state: State,
    gradient: Vector,
    rate: float,
    *,
    decay: float = 0.99,
    epsilon: float = 1e-8
) -> State:
    check_epsilon(epsilon)
    second = squared_average(state.second, gradient, decay)
    direction = tuple(
        g / (math.sqrt(s) + epsilon) for g, s in zip(gradient, second, strict=True)
    )
    return advance(state, direction, rate, second=second)


def adam(
    state: State,
    gradient: Vector,
    rate: float,
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8
) -> State:
    check_decay(beta1)
    check_epsilon(epsilon)
    t = state.step + 1
    old = state.first or (0.0,) * len(gradient)
    first = tuple(
        beta1 * m + (1 - beta1) * g for m, g in zip(old, gradient, strict=True)
    )
    second = squared_average(state.second, gradient, beta2)
    direction = []
    for m, v in zip(first, second, strict=True):
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        direction.append(m_hat / (math.sqrt(v_hat) + epsilon))
    return advance(state, tuple(direction), rate, first, second)
