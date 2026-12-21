"""Deterministic objectives, rate schedules and a shuffled likelihood fit."""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from optimizers import State, Vector, adam, gd, momentum, rmsprop

Update = Callable[[State, Vector, float], State]
Objective = Callable[[Vector], tuple[float, Vector]]
Schedule = Callable[[int], float]

START = (-1.0, 1.0)
STEPS = 5000
LIMIT = 1e10
METHODS: tuple[tuple[str, Update, float], ...] = (
    ("GD", gd, 0.0005),
    ("Momentum", momentum, 0.0001),
    ("RMSprop", rmsprop, 0.001),
    ("Adam", adam, 0.01),
)


def rosenbrock(weights: Vector) -> tuple[float, Vector]:
    x, y = weights
    residual = y - x**2
    loss = (1 - x) ** 2 + 100 * residual**2
    dy = 200 * residual
    return loss, (2 * (x - 1) - 2 * x * dy, dy)


def saddle(weights: Vector) -> tuple[float, Vector]:
    x, y = weights
    return x * x - y * y, (2 * x, -2 * y)


def quadratic(weights: Vector) -> tuple[float, Vector]:
    (w,) = weights
    return 9 * (w - 2) ** 2, (18 * (w - 2),)


def bowl(weights: Vector) -> tuple[float, Vector]:
    x, y = weights
    return x * x + 10 * y * y, (2 * x, 20 * y)


def cosine(step: int, last: int, peak: float, floor: float = 0.0) -> float:
    if not 0 <= step <= last or last <= 0 or not 0 <= floor <= peak:
        raise ValueError("Invalid cosine range.")
    return floor + (peak - floor) * (1 + math.cos(math.pi * step / last)) / 2


def warmup_cosine(step: int, last: int, peak: float, warmup: int) -> float:
    if not 0 < warmup <= last or not 0 <= step <= last or peak < 0:
        raise ValueError("Invalid warmup range.")
    if step < warmup:
        return peak * (step + 1) / warmup
    return cosine(step - warmup + 1, last - warmup + 1, peak)


def schedules(peak: float = 0.001) -> dict[str, Schedule]:
    return {
        "constant": lambda t: peak,
        "step": lambda t: peak * 0.5 ** (t // 1000),
        "exponential": lambda t: peak * 0.999**t,
        "cosine": lambda t: cosine(t, STEPS - 1, peak),
        "warmup+cosine": lambda t: warmup_cosine(t, STEPS - 1, peak, 250),
    }


@dataclass(frozen=True)
class Point:
    weights: Vector
    loss: float


@dataclass
class Trace:
    points: list[Point]
    stopped_at: int | None = None

    @property
    def final(self) -> Point:
        return self.points[-1]

    def first_below(self, threshold: float) -> int | None:
        return next((i for i, p in enumerate(self.points) if p.loss < threshold), None)

    def stayed_below(self, threshold: float) -> int | None:
        """First index of the final uninterrupted run below the threshold."""
        if self.stopped_at is not None or self.final.loss >= threshold:
            return None
        for i in range(len(self.points) - 2, -1, -1):
            if self.points[i].loss >= threshold:
                return i + 1
        return 0

    @property
    def increases(self) -> int:
        return sum(b.loss > a.loss for a, b in zip(self.points, self.points[1:]))


def run(
    update: Update,
    rate: float | Schedule,
    *,
    objective: Objective = rosenbrock,
    start: Vector = START,
    steps: int = STEPS,
    limit: float | None = LIMIT
) -> Trace:
    """Keep the start and each accepted point. Record a failed attempt separately."""
    if steps < 0 or (limit is not None and (not math.isfinite(limit) or limit <= 0)):
        raise ValueError("Invalid run length or loss limit.")
    state = State(start)
    loss, gradient = objective(start)
    if not math.isfinite(loss) or not all(map(math.isfinite, gradient)):
        raise ValueError("Expected a finite starting point.")
    trace = Trace([Point(start, loss)])
    for i in range(steps):
        lr = rate(i) if callable(rate) else rate
        try:
            state = update(state, gradient, lr)
            loss, gradient = objective(state.weights)
            if (
                not math.isfinite(loss)
                or not all(map(math.isfinite, gradient))
                or (limit is not None and loss > limit)
            ):
                trace.stopped_at = i + 1
                break
        except (OverflowError, FloatingPointError):
            trace.stopped_at = i + 1
            break
        trace.points.append(Point(state.weights, loss))
    return trace


# A single logit for the seven successes in Lesson 07.
OUTCOMES = (1, 1, 0, 1, 1, 0, 1, 1, 0, 1)


def probability(z: float) -> float:
    small = math.exp(-abs(z))
    return 1 / (1 + small) if z >= 0 else small / (1 + small)


def logit_loss(z: float, batch: tuple[int, ...]) -> tuple[float, float]:
    if not batch or any(y not in (0, 1) for y in batch):
        raise ValueError("A batch needs binary observations.")
    fraction = sum(batch) / len(batch)
    loss = max(z, 0.0) - fraction * z + math.log1p(math.exp(-abs(z)))
    return loss, probability(z) - fraction


def fit_rate(
    batch_size: int, *, epochs: int = 80, rate: float = 0.5, seed: int = 42
) -> Trace:
    if not 1 <= batch_size <= len(OUTCOMES) or epochs < 0:
        raise ValueError("Invalid batch size or number of epochs.")
    rng = random.Random(seed)
    data = list(OUTCOMES)
    state = State((0.0,))
    trace = Trace([Point(state.weights, logit_loss(0.0, OUTCOMES)[0])])
    for _ in range(epochs):
        rng.shuffle(data)
        for index in range(0, len(data), batch_size):
            batch = tuple(data[index : index + batch_size])
            _, gradient = logit_loss(state.weights[0], batch)
            state = gd(state, (gradient,), rate)
            # Compare all updates on the same ten observations.
            loss, _ = logit_loss(state.weights[0], OUTCOMES)
            trace.points.append(Point(state.weights, loss))
    return trace
