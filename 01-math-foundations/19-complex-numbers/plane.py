"""Finite complex arithmetic using two real coordinates and elementary math."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Pair:
    real: float
    imag: float = 0.0

    def __post_init__(self) -> None:
        for key in ("real", "imag"):
            entry = getattr(self, key)
            if type(entry) not in (int, float):
                raise TypeError("Coordinates must be real numbers.")
            value = float(entry)
            if not math.isfinite(value):
                raise ValueError("Use finite coordinates.")
            object.__setattr__(self, key, value)

    @staticmethod
    def of(value: Pair | float) -> Pair:
        return value if isinstance(value, Pair) else Pair(value)

    @classmethod
    def polar(cls, radius: float, angle: float) -> Pair:
        if not math.isfinite(radius) or radius < 0 or not math.isfinite(angle):
            raise ValueError("Use a finite nonnegative radius and finite angle.")
        return cls(radius * math.cos(angle), radius * math.sin(angle))

    def __abs__(self) -> float:
        return math.hypot(self.real, self.imag)

    def phase(self) -> float:
        """Angle in radians. Zero has no geometrically defined direction."""
        if self.real == 0 and self.imag == 0:
            raise ValueError("Zero has no phase.")
        return math.atan2(self.imag, self.real)

    def conjugate(self) -> Pair:
        return Pair(self.real, -self.imag)

    def __neg__(self) -> Pair:
        return Pair(-self.real, -self.imag)

    def __add__(self, other: Pair | float) -> Pair:
        w = Pair.of(other)
        return Pair(self.real + w.real, self.imag + w.imag)

    __radd__ = __add__

    def __sub__(self, other: Pair | float) -> Pair:
        return self + (-Pair.of(other))

    def __rsub__(self, other: float) -> Pair:
        return Pair.of(other) - self

    def __mul__(self, other: Pair | float) -> Pair:
        w = Pair.of(other)
        a, b = self.real, self.imag
        c, d = w.real, w.imag
        return Pair(a * c - b * d, a * d + b * c)

    __rmul__ = __mul__

    def __truediv__(self, other: Pair | float) -> Pair:
        w = Pair.of(other)
        scale = max(abs(w.real), abs(w.imag))
        if scale == 0:
            raise ZeroDivisionError("Cannot divide by the origin.")
        # Dividing both numbers by the same real scale preserves their quotient.
        a, b = self.real / scale, self.imag / scale
        c, d = w.real / scale, w.imag / scale
        denom = c * c + d * d
        return Pair((a * c + b * d) / denom, (b * c - a * d) / denom)

    def __rtruediv__(self, other: float) -> Pair:
        return Pair.of(other) / self

    def __pow__(self, n: int) -> Pair:
        if type(n) is not int:
            raise TypeError("This lab supports integer powers.")
        base = self if n >= 0 else 1 / self
        power = abs(n)
        result = Pair(1)
        while power:
            if power % 2:
                result = result * base
            power //= 2
            if power:
                base = base * base
        return result


def unit(angle: float) -> Pair:
    """A positive angle rotates counterclockwise. Angle units are radians."""
    return Pair.polar(1.0, angle)


def roots(n: int) -> tuple[Pair, ...]:
    if type(n) is not int or n < 1:
        raise ValueError("Choose a positive integer root count.")
    return tuple(unit(math.tau * k / n) for k in range(n))


def matrix_turn(p: Pair, angle: float) -> Pair:
    """Independent matrix-vector calculation using rows of the rotation matrix."""
    co, si = math.cos(angle), math.sin(angle)
    rows = ((co, -si), (si, co))
    return Pair(*(math.fsum((x * p.real, y * p.imag)) for x, y in rows))
