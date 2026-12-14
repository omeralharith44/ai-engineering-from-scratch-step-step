"""Classify synthetic API windows and expose a change-of-units bug."""

import argparse
import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from windows import DATA, Window, batches, load, save, split

Vector = tuple[float, ...]
Transform = Callable[[Vector], Vector]


def mean(values: Sequence[float]) -> float:
    if len(values) == 0:
        raise ValueError("An empty column has no mean")
    return math.fsum(values) / len(values)


def population_std(values: Sequence[float]) -> float:
    center = mean(values)
    return math.sqrt(math.fsum((x - center) ** 2 for x in values) / len(values))


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def fit_scaler(training: Sequence[Vector]) -> Transform:
    if not training or not training[0]:
        raise ValueError("Need at least one row and one feature")
    columns = tuple(zip(*training, strict=True))
    centers = tuple(mean(column) for column in columns)
    scales = tuple(population_std(column) or 1.0 for column in columns)

    def transform(row: Vector) -> Vector:
        return tuple(
            (x - center) / scale
            for x, center, scale in zip(row, centers, scales, strict=True)
        )

    return transform


def fit_centers(groups: Iterable[Sequence[tuple[Vector, int]]]) -> dict[int, Vector]:
    """Each observation gets one vote, even in a short final batch."""
    totals: dict[int, Vector] = {}
    counts: Counter[int] = Counter()
    for group in groups:
        for features, label in group:
            old = totals.get(label, (0.0,) * len(features))
            totals[label] = tuple(a + b for a, b in zip(old, features, strict=True))
            counts[label] += 1
    if set(counts) != {0, 1}:
        raise ValueError("Both review classes must be present in training")
    return {
        label: tuple(x / counts[label] for x in total)
        for label, total in totals.items()
    }


def squared_distance(point: Vector, center: Vector) -> float:
    delta = tuple(x - y for x, y in zip(point, center, strict=True))
    return dot(delta, delta)


@dataclass(frozen=True)
class Decision:
    window_id: str
    actual: int
    distances: tuple[float, float]

    @property
    def predicted(self) -> int:
        return int(self.distances[1] < self.distances[0])


def evaluate(
    train: Sequence[Window],
    test: Sequence[Window],
    *,
    seconds: bool,
    standardize: bool,
    batch_size: int = 6,
) -> list[Decision]:
    if not train or not test:
        raise ValueError("Expected two nonempty splits")
    if {row.window_id for row in train} & {row.window_id for row in test}:
        raise ValueError("Train and test IDs overlap")

    def features(row: Window) -> Vector:
        retries, ms = row.features
        return retries, ms / 1000 if seconds else ms

    scale = fit_scaler([features(row) for row in train]) if standardize else tuple
    pairs = ((scale(features(row)), row.review) for row in train)
    centers = fit_centers(batches(pairs, batch_size))
    results = []
    for row in test:
        point = scale(features(row))
        d0 = squared_distance(point, centers[0])
        d1 = squared_distance(point, centers[1])
        results.append(Decision(row.window_id, row.review, (d0, d1)))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rows = load(DATA)
    with TemporaryDirectory(dir=DATA.parent.parent) as temp:
        for suffix in ("csv", "json"):
            path = Path(temp) / f"copy.{suffix}"
            save(rows, path)
            if load(path) != rows:
                raise RuntimeError(f"Round trip failed for {suffix}")

    train, test = split(rows, seed=args.seed)
    print(
        f"CSV and JSON verified | seed={args.seed} train={len(train)} test={len(test)}"
    )
    print("Test IDs:", ", ".join(row.window_id for row in test))
    print("Batch sizes:", [len(batch) for batch in batches(train, 6)])
    reused = batches(train, 6)
    print("Reused iterator:", [sum(map(len, reused)) for _ in range(2)])
    print("Fresh iterator:", [sum(map(len, batches(train, 6))) for _ in range(2)])

    for standardize in (False, True):
        method = "scaled" if standardize else "raw"
        for seconds in (False, True):
            unit = "s" if seconds else "ms"
            results = evaluate(train, test, seconds=seconds, standardize=standardize)
            hits = sum(item.predicted == item.actual for item in results)
            first = results[0]
            d0, d1 = first.distances
            print(
                f"{method:6} {unit:2} | correct={hits}/{len(test)} | "
                f"{first.window_id} d0^2={d0:.4f} d1^2={d1:.4f} "
                f"prediction={first.predicted} actual={first.actual}"
            )


if __name__ == "__main__":
    main()
