"""Compare the same arithmetic on Python objects and prepared NumPy arrays."""

import math
import operator
import random
import statistics
import time
import tracemalloc
from collections.abc import Callable

from main import dot, fit_scaler
from windows import DATA, load, split


def measure(operation: Callable[[], float], expected: float) -> tuple[float, int]:
    """Keep input preparation and tracing outside the seven timed runs."""

    def check(value: float) -> None:
        if not math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-10):
            raise ArithmeticError("Dot products disagree")

    check(operation())
    durations = []
    for _ in range(7):
        start = time.perf_counter_ns()
        result = operation()
        durations.append((time.perf_counter_ns() - start) / 1_000_000)
        check(result)

    if tracemalloc.is_tracing():
        raise RuntimeError("An external tracer is running")
    tracemalloc.start()
    try:
        check(operation())
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return statistics.median(durations), peak


def compare_scaling() -> tuple[int, int]:
    import numpy as np

    train, test = split(load(DATA), seed=7)
    features = [row.features for row in train]
    transform = fit_scaler(features)
    x = np.array(features)
    center = x.mean(axis=0)
    spread = x.std(axis=0)
    scales = np.where(spread == 0, 1.0, spread)
    for rows in (train, test):
        matrix = np.array([row.features for row in rows])
        expected = [transform(row.features) for row in rows]
        actual = (matrix - center) / scales
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    return x.shape


def main() -> None:
    rng = random.Random(7)
    left, right = ([rng.random() for _ in range(100_000)] for _ in range(2))
    expected = dot(left, right)
    methods: dict[str, Callable[[], float]] = {
        "list": lambda: math.fsum([a * b for a, b in zip(left, right, strict=True)]),
        "generator": lambda: dot(left, right),
        "map": lambda: math.fsum(map(operator.mul, left, right)),
    }
    try:
        import numpy as np
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        print("NumPy unavailable. Running the standard library measurements only.")
    else:
        print(
            f"NumPy train shape {compare_scaling()} | train and test scaling verified"
        )
        a, b = np.array(left), np.array(right)
        methods["NumPy"] = lambda: float(a @ b)

    print(f"Dot product: {expected:.6f} | pairs={len(left):,} | 7 timed runs")
    for name, method in methods.items():
        milliseconds, peak = measure(method, expected)
        print(f"{name:9} median={milliseconds:.3f} ms | traced peak={peak:,} bytes")


if __name__ == "__main__":
    main()
