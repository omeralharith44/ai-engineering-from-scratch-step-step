"""Synthetic workloads. Input columns are available at request arrival."""

import csv
from pathlib import Path
from random import Random
from statistics import fmean

from regression import LinearModel, Standardizer, Vector, fit, powers

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FEATURES = ("jobs_ahead", "payload_kib")
Batch = tuple[list[Vector], list[float]]


def tiny() -> Batch:
    with (HERE / "examples" / "queue.csv").open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    return [(float(r["jobs_ahead"]),) for r in rows], [
        float(r["completion_ms"]) for r in rows
    ]


def requests(size: int, seed: int) -> Batch:
    """Draw independent requests. The noise is unobserved at prediction time."""
    if type(size) is not int or size <= 0:
        raise ValueError("Use a positive integer request count.")
    rng = Random(seed)
    X, y = [], []
    for _ in range(size):
        jobs = rng.randint(0, 10)
        kib = rng.randint(64, 2048)
        X.append((float(jobs), float(kib)))
        y.append(2 + 3 * jobs + 0.004 * kib + rng.uniform(-1.5, 1.5))
    return X, y


def candidates(train: Batch) -> dict[str, LinearModel]:
    """Fit only on training rows. Return predictors in the original units."""
    X, y = train
    scaler = Standardizer.fit(X)
    scaled = scaler.transform(X)
    models = {"Mean": LinearModel((0.0, 0.0), fmean(y))}
    for name, penalty in (("OLS", 0.0), ("Ridge", 0.1)):
        model = fit(scaled, y, rate=0.15, epochs=150, l2=penalty)
        models[name] = scaler.raw_model(model)
    return models


def curve_data() -> tuple[list[float], list[float], list[float], list[float]]:
    """Two interleaved grids on a bounded load index, with independent noise."""
    rng = Random(52)
    train = [i / 5 for i in range(-5, 6)]
    validation = [(i + 0.5) / 5 for i in range(-5, 5)]

    def timings(xs: list[float]) -> list[float]:
        return [12 + 4 * x + 5 * x**2 + rng.gauss(0, 0.8) for x in xs]

    return train, timings(train), validation, timings(validation)


def fit_curve(xs: list[float], y: list[float], degree: int) -> LinearModel:
    X = powers(xs, degree)
    scaler = Standardizer.fit(X)
    model = fit(
        scaler.transform(X),
        y,
        rate=0.14,
        epochs=18000 if degree == 5 else 200,
    )
    return scaler.raw_model(model)
