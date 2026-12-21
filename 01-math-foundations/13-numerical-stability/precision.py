"""Inspect floating-point rounding and simulate scaled gradient storage."""

import math
import random
import struct
from collections.abc import Callable, Iterable
from dataclasses import dataclass

Cast = Callable[[float], float]


def _round_binary(value: float, code: str) -> float:
    """Round a binary64 value to a smaller format, returned as a Python float."""
    value = float(value)
    try:
        return struct.unpack(code, struct.pack(code, value))[0]
    except (OverflowError, struct.error):
        return math.copysign(math.inf, value)


def fp16(value: float) -> float:
    return _round_binary(value, ">e")


def fp32(value: float) -> float:
    return _round_binary(value, ">f")


def bf16(value: float) -> float:
    """Convert through float32. Round discarded bits to nearest, ties to even."""
    x = fp32(value)
    if not math.isfinite(x):
        return x
    bits = int.from_bytes(struct.pack(">f", x), "big")
    high, low = divmod(bits, 65536)
    if low > 32768 or (low == 32768 and high % 2):
        high += 1
    return struct.unpack(">f", (high << 16).to_bytes(4, "big"))[0]


def unit_gap(cast: Cast) -> tuple[float, float]:
    """Last halving step that changes 1, then the first step lost to rounding."""
    step = 1.0
    while cast(1.0 + step) != 1.0:
        step *= 0.5
    return 2 * step, step


def accumulate(values: Iterable[float], cast: Cast, *, compensate: bool) -> float:
    """Round after each operation. Compensation stores the previous rounding error."""
    total = correction = 0.0
    for x in values:
        amount = cast(cast(x) - correction)
        updated = cast(total + amount)
        if compensate:
            correction = cast(cast(updated - total) - amount)
        total = updated
    return total


def variance(values: Iterable[float], cast: Cast) -> tuple[float, float]:
    """Compare raw moments and Welford population variance under the same rounding."""
    total = squares = mean = m2 = 0.0
    n = 0
    for n, raw in enumerate(values, 1):
        x = cast(raw)
        total = cast(total + x)
        squares = cast(squares + cast(x * x))
        delta = cast(x - mean)
        mean = cast(mean + cast(delta / n))
        m2 = cast(m2 + cast(delta * cast(x - mean)))
    if n == 0:
        raise ValueError("Population variance needs at least one observation.")
    average = cast(total / n)
    naive = cast(cast(squares / n) - cast(average * average))
    return naive, cast(m2 / n)


def magnitudes(count: int = 10000) -> tuple[float, ...]:
    """One reproducible sample spread uniformly across six log10 decades."""
    rng = random.Random(42)
    return tuple(10 ** rng.uniform(-9, -3) for _ in range(count))


def round_trip(gradient: float, scale: float) -> float:
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("A scale must be finite and positive.")
    return fp16(gradient * scale) / scale


@dataclass(frozen=True)
class ScaleState:
    """Simplified dynamic scaling. Return None for a rejected update."""

    scale: float = 1024.0
    good_steps: int = 0
    interval: int = 2

    def __post_init__(self) -> None:
        if not (math.isfinite(self.scale) and self.scale > 0):
            raise ValueError("Invalid loss scale.")
        if (
            type(self.interval) is not int
            or self.interval <= 0
            or type(self.good_steps) is not int
            or not 0 <= self.good_steps < self.interval
        ):
            raise ValueError("Invalid growth interval or step count.")

    def step(
        self, gradients: tuple[float, ...]
    ) -> tuple["ScaleState", tuple[float, ...] | None]:
        if not gradients or not all(math.isfinite(g) for g in gradients):
            raise ValueError("Expected finite gradients before scaling.")
        stored = tuple(fp16(g * self.scale) for g in gradients)
        if not all(math.isfinite(x) for x in stored):
            return ScaleState(self.scale / 2, 0, self.interval), None
        restored = tuple(x / self.scale for x in stored)
        if not all(math.isfinite(x) for x in restored):
            raise ArithmeticError("Unscaling exceeded the working range.")
        if self.good_steps + 1 == self.interval:
            return ScaleState(self.scale * 2, 0, self.interval), restored
        return ScaleState(self.scale, self.good_steps + 1, self.interval), restored
