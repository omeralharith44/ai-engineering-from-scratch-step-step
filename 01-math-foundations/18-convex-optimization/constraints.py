"""Project onto one affine constraint or a two-dimensional norm ball."""

import math
from dataclasses import dataclass

from curvature import Point, dot, move, valid


@dataclass(frozen=True)
class Certificate:
    point: Point
    multiplier: float
    cost: float
    dual: float
    stationarity: float
    violation: float
    wrong_sign: float
    complementarity: float

    @property
    def gap(self) -> float:
        return self.cost - self.dual

    def verified(self, tol: float = 1e-9) -> bool:
        valid(tol)
        if tol < 0:
            raise ValueError("Use a nonnegative tolerance.")
        return (
            max(
                self.stationarity,
                self.violation,
                self.wrong_sign,
                self.complementarity,
                abs(self.gap),
            )
            <= tol
        )


@dataclass(frozen=True)
class Allocation:
    """Minimize squared distance to target under a single equality or cap."""

    budget: float
    equality: bool = False
    target: Point = (3.0, 3.0)
    weights: Point = (1.0, 2.0)

    def __post_init__(self) -> None:
        valid(self.budget, *self.target, *self.weights)
        if not 0 < dot(self.weights, self.weights) < math.inf:
            raise ValueError("Use a nonzero normal of moderate scale.")

    def slack_error(self, p: Point) -> float:
        return dot(self.weights, p) - self.budget

    def check(self, p: Point, multiplier: float) -> Certificate:
        valid(*p, multiplier)
        z = move(p, -1, self.target)
        g = self.slack_error(p)
        stationarity = math.hypot(*move((2 * z[0], 2 * z[1]), multiplier, self.weights))
        cost = dot(z, z)
        dual = multiplier * self.slack_error(
            self.target
        ) - 0.25 * multiplier**2 * dot(self.weights, self.weights)
        valid(g, stationarity, cost, dual)
        return Certificate(
            p,
            multiplier,
            cost,
            dual,
            stationarity,
            abs(g) if self.equality else max(0.0, g),
            0.0 if self.equality else max(0.0, -multiplier),
            0.0 if self.equality else abs(multiplier * g),
        )

    def solve(self) -> Certificate:
        lam = 2 * self.slack_error(self.target) / dot(self.weights, self.weights)
        if not self.equality:
            lam = max(0.0, lam)
        p = move(self.target, -0.5 * lam, self.weights)
        return self.check(p, lam)

    def iterate(
        self, *, rate: float = 0.1, budget: int = 1000
    ) -> tuple[int, Certificate]:
        """Simultaneous primal descent and dual ascent with explicit KKT verification."""
        valid(rate)
        if rate <= 0 or type(budget) is not int or budget < 0:
            raise ValueError("Check step size and iteration budget.")
        p, lam = (0.0, 0.0), 0.0
        for k in range(budget + 1):
            result = self.check(p, lam)
            if result.verified() or k == budget:
                return k, result
            g = self.slack_error(p)
            z = move(p, -1, self.target)
            derivative = move((2 * z[0], 2 * z[1]), lam, self.weights)
            p = move(p, -rate, derivative)
            lam += rate * g
            if not self.equality:
                lam = max(0.0, lam)
        raise AssertionError("The loop must return a certificate.")


def project(p: Point, radius: float, norm: int) -> Point:
    """Euclidean projection onto a closed L1 or L2 ball in two dimensions."""
    x, y = p
    valid(x, y, radius)
    if radius < 0 or norm not in (1, 2):
        raise ValueError("Use a nonnegative radius and norm 1 or 2.")
    if radius == 0:
        return 0.0, 0.0
    if norm == 2:
        length = math.hypot(x, y)
        if length <= radius:
            return p
        return radius * (x / length), radius * (y / length)
    a, b = abs(x), abs(y)
    if a + b <= radius:
        return p
    # On the active edge u + v = radius, orthogonal projection gives u - v = a - b.
    u = min(radius, max(0.0, 0.5 * (radius + (a - b))))
    v = radius - u
    return math.copysign(u, x), math.copysign(v, y)


def projected_fit(
    target: Point, norm: int, *, radius: float = 1.0, rate: float = 0.25
) -> tuple[int, Point]:
    valid(*target, rate)
    if not 0 < rate < 1:
        raise ValueError("This quadratic needs a step between zero and one.")
    p = (0.0, 0.0)
    for i in range(1, 1001):
        diff = move(target, -1, p)
        new = project(move(p, 2 * rate, diff), radius, norm)
        if math.dist(new, p) <= 1e-12:
            return i, new
        p = new
    raise ArithmeticError("Projected iteration exhausted its budget.")
