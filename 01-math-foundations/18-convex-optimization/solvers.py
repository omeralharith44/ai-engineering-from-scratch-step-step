"""First-order and safeguarded second-order steps on two variables."""

import math
from dataclasses import dataclass

from curvature import Hessian, Point, Surface, dot, move, valid


def solve_positive(h: Hessian, b: Point) -> Point:
    """Eliminate one variable in H d = b. Require a reliable SPD pivot pair."""
    a, m, c = h
    valid(a, m, c, *b)
    tolerance = 2 * math.ulp(max(abs(a), abs(m), abs(c)))
    if a <= tolerance:
        raise ValueError("First pivot is too small or nonpositive.")
    ratio = m / a
    second = c - ratio * m
    if second <= tolerance:
        raise ValueError("Second pivot is too small or nonpositive.")
    y = (b[1] - ratio * b[0]) / second
    x = (b[0] - m * y) / a
    valid(x, y)
    return x, y


@dataclass(frozen=True)
class Trace:
    points: tuple[Point, ...]
    losses: tuple[float, ...]
    reason: str
    halvings: int = 0
    fallbacks: int = 0

    @property
    def steps(self) -> int:
        return len(self.points) - 1


def minimize(
    f: Surface,
    start: Point,
    *,
    rate: float | None = None,
    budget: int = 10000,
    target: float | None = None,
    grad_tol: float = 1e-10
) -> Trace:
    """Pass a fixed rate for GD. Without a rate use damped Newton."""
    x, y = start
    valid(x, y, grad_tol)
    if type(budget) is not int or budget < 0 or grad_tol < 0:
        raise ValueError("Check iteration budget and gradient tolerance.")
    if rate is not None:
        valid(rate)
        if rate <= 0:
            raise ValueError("Use a positive learning rate.")
    if target is not None:
        valid(target)
    points, losses = [start], [f.value(start)]
    valid(losses[0])
    halves = fallbacks = 0

    def finish(reason: str) -> Trace:
        return Trace(tuple(points), tuple(losses), reason, halves, fallbacks)

    for step in range(budget + 1):
        p, loss = points[-1], losses[-1]
        if target is not None and loss < target:
            return finish("target")
        grad = f.gradient(p)
        valid(*grad)
        if math.hypot(*grad) <= grad_tol:
            return finish("stationary")
        if step == budget:
            return finish("budget")
        descent = (-grad[0], -grad[1])
        direction = descent
        if rate is None:
            h = f.hessian(p)
            valid(*h)
            try:
                direction = solve_positive(h, descent)
            except ValueError:
                fallbacks += 1
        scale = 1.0 if rate is None else rate
        slope = dot(grad, direction)
        for _ in range(60):
            trial = move(p, scale, direction)
            try:
                candidate = (
                    f.value(trial) if all(map(math.isfinite, trial)) else math.inf
                )
            except OverflowError:
                candidate = math.inf
            if rate is not None:
                if not math.isfinite(candidate):
                    return finish("nonfinite")
                break
            if math.isfinite(candidate) and candidate <= loss + 1e-4 * scale * slope:
                break
            scale *= 0.5
            halves += 1
        else:
            return finish("line search")
        if trial == p:
            return finish("stalled")
        points.append(trial)
        losses.append(candidate)
    raise AssertionError("The budget must terminate the trace.")
