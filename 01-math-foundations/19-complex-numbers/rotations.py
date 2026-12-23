"""Apply complex rotations to a tiny signal and pairs of features."""

import math
from collections.abc import Sequence

from plane import Pair, roots, unit


def phasor(amplitude: float, hz: float, time: float, phase: float = 0.0) -> Pair:
    return Pair.polar(amplitude, math.tau * hz * time + phase)


def samples() -> tuple[float, ...]:
    """Thirty-two points on [0, 1) seconds. Do not duplicate the endpoint."""
    return tuple(
        (phasor(1, 3, n / 32) + phasor(0.5, 7, n / 32)).imag for n in range(32)
    )


def transform(
    values: Sequence[Pair | float], *, inverse: bool = False
) -> tuple[Pair, ...]:
    """Direct DFT or inverse with one shared table of positive rotations."""
    data = tuple(Pair.of(v) for v in values)
    size = len(data)
    table = roots(size)
    direction = 1 if inverse else -1
    result = []
    for k in range(size):
        total = Pair(0.0)
        for n, value in enumerate(data):
            index = (direction * k * n) % size
            total = total + value * table[index]
        result.append(total / size if inverse else total)
    return tuple(result)


def rates(width: int) -> tuple[float, ...]:
    if type(width) is not int or width < 2 or width % 2:
        raise ValueError("The width must be a positive even integer.")
    return tuple(10000.0 ** (-2 * j / width) for j in range(width // 2))


def encoding(position: int, width: int) -> tuple[float, ...]:
    """The original sinusoidal layout puts sine before cosine."""
    angles = (unit(position * rate) for rate in rates(width))
    return tuple(value for p in angles for value in (p.imag, p.real))


def rotate_features(vector: Sequence[float], position: int) -> tuple[float, ...]:
    """Use adjacent real/imaginary pairs. This example has no learned weights."""
    result = []
    for j, rate in enumerate(rates(len(vector))):
        pair = Pair(vector[2 * j], vector[2 * j + 1])
        rotated = pair * unit(position * rate)
        result.extend((rotated.real, rotated.imag))
    return tuple(result)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def score(q: Pair, k: Pair, m: int, n: int, rate: float) -> float:
    query = q * unit(m * rate)
    key = k * unit(n * rate)
    return (query.conjugate() * key).real
