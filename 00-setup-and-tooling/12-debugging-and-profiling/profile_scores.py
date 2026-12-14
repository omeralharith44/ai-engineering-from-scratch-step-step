"""Measure equivalent list and streaming implementations in separate passes."""

import argparse
import cProfile
import math
import pstats
import statistics
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path

from main import load_batches, paired_mse, squared_error

Scorer = Callable[[list[float], list[float]], float]


def materialize(scores: list[float], labels: list[float]) -> list[float]:
    return [squared_error(p, y) for p, y in zip(scores, labels, strict=True)]


def list_mse(scores: list[float], labels: list[float]) -> float:
    if not scores or len(scores) != len(labels):
        raise ValueError("Expected equally sized, nonempty inputs")
    errors = materialize(scores, labels)
    return math.fsum(errors) / len(errors)


def peak_bytes(fn: Scorer, scores: list[float], labels: list[float]) -> int:
    """Measure Python allocations during scoring, excluding the prepared inputs."""
    if tracemalloc.is_tracing():
        raise RuntimeError("Run this measurement without an existing allocation tracer")
    tracemalloc.start()
    try:
        fn(scores, labels)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def inspect_allocations(scores: list[float], labels: list[float]) -> None:
    if tracemalloc.is_tracing():
        raise RuntimeError("Run this measurement without an existing allocation tracer")
    tracemalloc.start()
    try:
        retained = materialize(scores, labels)
        snapshot = tracemalloc.take_snapshot()
        print(f"Snapshot with {len(retained):,} live errors")
        for entry in snapshot.statistics("lineno")[:2]:
            frame = entry.traceback[0]
            print(f"  {Path(frame.filename).name}:{frame.lineno} {entry.size:,} bytes")
    finally:
        tracemalloc.stop()


def compare(scores: list[float], labels: list[float]) -> None:
    methods = {"list": list_mse, "stream": paired_mse}
    timings: dict[str, list[float]] = {key: [] for key in methods}
    expected = paired_mse(scores, labels)
    if not math.isclose(list_mse(scores, labels), expected):
        raise ValueError("The two scores disagree")
    for trial in range(8):
        order = list(methods) if trial % 2 == 0 else list(reversed(methods))
        for key in order:
            start = time.perf_counter_ns()
            result = methods[key](scores, labels)
            elapsed = time.perf_counter_ns() - start
            if not math.isclose(result, expected):
                raise ValueError("A timed result changed")
            timings[key].append(elapsed / 1_000_000)

    print(f"Pairs: {len(scores):,} | MSE: {expected:.4f} | timed runs per method: 8")
    for key, method in methods.items():
        peak = peak_bytes(method, scores, labels)
        print(
            f"{key}: median={statistics.median(timings[key]):.3f} ms | peak={peak:,} bytes"
        )

    inspect_allocations(scores, labels)
    profiler = cProfile.Profile()
    profiler.runcall(list_mse, scores, labels)
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(7)


def inspect_lines(scores: list[float], labels: list[float]) -> None:
    from line_profiler import LineProfiler
    from memory_profiler import profile

    profiler = LineProfiler(list_mse)
    profiler.runcall(list_mse, scores, labels)
    profiler.print_stats()
    # Trace only the caller, keeping the loop inside a helper.
    profile(list_mse, precision=3)(scores, labels)


def inspect_training() -> None:
    """Keep one-time library initialization and event I/O outside the CPU profile."""
    from tensor_lab import train

    train(steps=1)
    profiler = cProfile.Profile()
    profiler.runcall(train)
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--training", action="store_true", help="Profile a warmed-up diagnostic run."
    )
    modes.add_argument(
        "--lines", action="store_true", help="Use the optional line profilers."
    )
    args = parser.parse_args()
    if args.training:
        inspect_training()
        return
    scores, labels = load_batches()["validation"]
    # Repetition creates a controlled workload. It adds no new evaluation evidence.
    sample = scores * 50_000, labels * 50_000
    if args.lines:
        inspect_lines(*sample)
    else:
        compare(*sample)


if __name__ == "__main__":
    main()
