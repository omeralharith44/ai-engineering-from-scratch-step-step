"""Seeded A/B experiments, a precision calculation and a sample-mean study."""

import math
import random
from dataclasses import dataclass

from descriptive import Values, mean, stdev
from inference import MeanTest, from_summary, welch


@dataclass(frozen=True)
class Trial:
    size: int
    effect: float
    repetitions: int
    rejections: int

    @property
    def rate(self) -> float:
        return self.rejections / self.repetitions


def ab_study(
    size: int,
    effect: float,
    *,
    repetitions: int = 1000,
    seed: int = 15,
    alpha: float = 0.05,
) -> Trial:
    """Each independent group has SD 10 ms and B has the specified mean shift."""
    if (
        type(size) is not int
        or size < 2
        or type(repetitions) is not int
        or repetitions < 1
    ):
        raise ValueError("Use at least two units per group and one repetition.")
    if not 0 < alpha < 1 or not math.isfinite(effect):
        raise ValueError("Specify a finite effect and alpha between zero and one.")
    rng = random.Random(seed)
    rejections = 0
    for _ in range(repetitions):
        control = tuple(rng.gauss(100.0, 10.0) for _ in range(size))
        candidate = tuple(rng.gauss(100.0 + effect, 10.0) for _ in range(size))
        rejections += welch(control, candidate).p < alpha
    return Trial(size, effect, repetitions, rejections)


def precision(size: int) -> MeanTest:
    """Hold the observed mean change at -0.2 ms and sample SD at 2 ms."""
    if type(size) is not int or size < 2:
        raise ValueError("Use two or more independent differences.")
    return from_summary(-0.2, 2 / math.sqrt(size), size - 1)


def sample_means(size: int, *, repetitions: int = 3000, seed: int = 44) -> Values:
    """Each observation follows an exponential distribution with mean 40 ms."""
    if (
        type(size) is not int
        or size < 1
        or type(repetitions) is not int
        or repetitions < 2
    ):
        raise ValueError("Choose a positive sample size and at least two repetitions.")
    rng = random.Random(seed)
    return tuple(
        mean(rng.expovariate(1 / 40) for _ in range(size)) for _ in range(repetitions)
    )


def main() -> None:
    print("Independent A/B simulation | 1000 runs per case, SD=10 ms, alpha=0.05")
    for size in (25, 100, 200):
        # Reuse the noise across both effects to isolate the shift.
        null = ab_study(size, 0.0, seed=size)
        shifted = ab_study(size, -3.0, seed=size)
        print(
            f"n/arm={size:3}  Type I={null.rate:.3f}  Type II={1-shifted.rate:.3f}  power={shifted.rate:.3f}"
        )
    print("Fixed summary | change=-0.2 ms, SD=2 ms, dz=-0.1")
    for size in (16, 1600):
        result = precision(size)
        lo, hi = result.interval()
        print(
            f"n={size:4}  t={result.statistic:.1f}  p={result.p:.6g}  95% interval [{lo:.3f}, {hi:.3f}] ms"
        )
    print("Exponential requests | 3000 sample means per size")
    for size in (1, 4, 36):
        averages = sample_means(size)
        print(
            f"n={size:2}  mean={mean(averages):.2f}  SD of means={stdev(averages):.2f}  theory={40/math.sqrt(size):.2f} ms"
        )


if __name__ == "__main__":
    main()
