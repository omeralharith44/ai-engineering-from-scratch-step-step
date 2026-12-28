"""Run the hand calculation, controlled experiments and a frozen test evaluation."""

import csv
import json
from pathlib import Path

from centroid import NearestCentroid, accuracy, objective
from experiments import (
    FEATURES,
    QUERY,
    hand_data,
    label_baselines,
    queue_rule,
    sample,
    validation_trials,
)

OUT = Path(__file__).resolve().parent / "outputs"


def training_trace() -> NearestCentroid:
    X, y = hand_data()
    initial = NearestCentroid(("normal", "slow"), (X[0], X[3]))
    model = NearestCentroid.fit(X, y)
    print("Six labeled minutes")
    for snapshot in (initial, model):
        print(
            f"Centers {snapshot.centers}  J={objective(snapshot, X, y):.0f}"
            f"  train={accuracy(y, snapshot.predict(X)):.1%}"
        )
    print(f"Query {QUERY}  d^2={model.distances_squared(QUERY)}")
    print(f"Queue rule: {queue_rule(QUERY)}")
    print(f"Nearest centroid: {model.predict_one(QUERY)}")

    updated = NearestCentroid.fit(X + [(10.0, 10.0)], y + ["normal"])
    print(f"Refit with one extra normal minute: {updated.centers}")
    print(
        f"Same query: {updated.distances_squared(QUERY)} -> {updated.predict_one(QUERY)}"
    )
    print(f"Original snapshot still predicts: {model.predict_one(QUERY)}")
    return model


def export_example(model: NearestCentroid, file: Path) -> None:
    payload = {
        "features": FEATURES,
        "target": "next_minute_p95_above_300_ms",
        "distance": "squared_euclidean",
        "tie": "first_sorted_label",
        "labels": model.labels,
        "centers": model.centers,
    }
    file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def overlap_demo() -> None:
    print("\nMean validation accuracy over 20 matched runs")
    rows = validation_trials()
    with (OUT / "validation.csv").open("w", newline="", encoding="utf-8") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(["gap", "signal", "noise", "mean_accuracy"])
        print(" gap  signal  noise  accuracy")
        for gap, signal, noise, score in rows:
            writer.writerow([gap, signal, noise, f"{score:.6f}"])
            print(f"{gap:4} {signal:7} {noise:6} {score:9.2%}")


def failure_demo() -> None:
    X = [(1, 1), (7, 7), (1, 7), (7, 1)]
    y = ["normal", "normal", "slow", "slow"]
    model = NearestCentroid.fit(X, y)
    print(
        f"\nCrossed classes: {model.centers}  train={accuracy(y, model.predict(X)):.1%}"
    )


def evaluate() -> None:
    X, y = sample(140, 11)
    model = NearestCentroid.fit(X, y)
    print("\nIndependent simulated minutes | 280 train, 60 validation, 60 test")
    for label, center in zip(model.labels, model.centers, strict=True):
        print(f"{label}: ({center[0]:.3f}, {center[1]:.3f})")
    print(f"Train: {accuracy(y, model.predict(X)):.2%}")
    X_val, y_val = sample(30, 12)
    print(f"Validation: {accuracy(y_val, model.predict(X_val)):.2%}")

    X_test, y_test = sample(30, 13)
    predicted = model.predict(X_test)
    correct = sum(a == p for a, p in zip(y_test, predicted, strict=True))
    print(f"Test: {correct}/{len(y_test)} = {accuracy(y_test, predicted):.2%}")
    scores = label_baselines(y, y_test)
    scores["queue rule"] = accuracy(y_test, [queue_rule(row) for row in X_test])
    for name, score in scores.items():
        print(f"Test {name}: {score:.2%}")
    for i, (row, actual, guess) in enumerate(
        zip(X_test, y_test, predicted, strict=True)
    ):
        if guess != actual:
            print(f"Miss {i}: {row} predicted {guess}, actual {actual}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    export_example(training_trace(), OUT / "six-minute-model.json")
    overlap_demo()
    failure_demo()
    evaluate()
