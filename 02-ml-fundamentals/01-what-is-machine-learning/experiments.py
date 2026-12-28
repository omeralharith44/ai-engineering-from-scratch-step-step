"""Small, deterministic experiments with independent rows and known labels."""

import csv
from collections import Counter
from pathlib import Path
from random import Random

from centroid import NearestCentroid, Vector, accuracy

FEATURES = ("queued_jobs", "busy_workers")
QUERY = (3.0, 6.0)
Batch = tuple[list[Vector], list[str]]
HERE = Path(__file__).resolve().parent


def hand_data() -> Batch:
    with (HERE / "examples" / "windows.csv").open(encoding="utf-8", newline="") as src:
        records = list(csv.DictReader(src))
    X = [tuple(float(row[k]) for k in FEATURES) for row in records]
    return X, [row["next_minute"] for row in records]


def sample(
    per_class: int, seed: int, *, gap: float = 4, signal: int = 2, noise: int = 0
) -> Batch:
    """Simulate counts out of ten. Reuse draws when varying gap or width."""
    if any(type(k) is not int or k < 0 for k in (per_class, signal, noise)):
        raise ValueError("Counts must be nonnegative integers.")
    if per_class == 0 or signal < 1 or not 0 <= gap <= 8:
        raise ValueError("Use positive sizes and a mean gap between 0 and 8.")

    labels = ["normal", "slow"] * per_class
    Random(seed).shuffle(labels)
    columns = []
    for j in range(signal + noise):
        rng = Random(f"counts-{seed}-{j}")
        column = []
        for label in labels:
            direction = 1 if label == "slow" else -1
            probability = 0.4 + direction * gap / 20 if j < signal else 0.4
            count = sum(rng.random() < probability for _ in range(10))
            column.append(float(count))
        columns.append(column)
    return list(zip(*columns, strict=True)), labels


def queue_rule(row: Vector) -> str:
    return "slow" if row[0] >= 5 else "normal"


def label_baselines(train_labels: list[str], y: list[str]) -> dict[str, float]:
    """Use only training frequencies to make guesses."""
    if not train_labels:
        raise ValueError("Baselines need training labels.")
    counts = Counter(train_labels)
    majority = max(sorted(counts), key=counts.__getitem__)
    guesses = Random(73).choices(train_labels, k=len(y))
    return {
        "random": accuracy(y, guesses),
        "majority": accuracy(y, [majority] * len(y)),
    }


def validation_trials() -> list[tuple[float, int, int, float]]:
    """Run controlled comparisons on validation data only."""
    settings = [(g, 2, 0) for g in (0, 1, 2, 3, 4, 6)]
    for width in (8, 32):
        settings.extend([(2, width, 0), (2, 2, width - 2)])

    rows = []
    for gap, signal, noise in settings:
        scores = []
        for repeat in range(20):
            options = dict(gap=gap, signal=signal, noise=noise)
            train = sample(140, 1000 + 2 * repeat, **options)
            X, y = sample(30, 1001 + 2 * repeat, **options)
            scores.append(accuracy(y, NearestCentroid.fit(*train).predict(X)))
        rows.append((gap, signal, noise, sum(scores) / len(scores)))
    return rows
