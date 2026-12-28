"""Trace learning, choose a model on validation rows and evaluate it once."""

import csv
import json
from math import hypot

from experiments import FEATURES, OUT, candidates, curve_data, fit_curve, requests, tiny
from regression import LinearModel, Standardizer, Step, evaluate, fit, fit_line, powers


def trace_line() -> None:
    X, y = tiny()
    history: list[Step] = []
    model = fit(X, y, rate=0.15, epochs=100, history=history)
    direct = fit_line([r[0] for r in X], y)
    print("Epoch        w         b        MSE      prediction(3)")
    with (OUT / "training.csv").open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(
            ["epoch", "weight", "bias", "mse", "dw", "db", "prediction_3_ms"]
        )
        for step in history:
            w, b = step.model.weights[0], step.model.bias
            query = step.model.predict_one((3,))
            writer.writerow([step.epoch, w, b, step.mse, step.dw[0], step.db, query])
            if step.epoch in (0, 1, 2, 5, 10, 25, 100):
                print(
                    f"{step.epoch:5}  {w:9.6f} {b:9.6f} {step.mse:10.6g} {query:13.6f}"
                )
    print(f"Direct solution: {direct}")
    print(
        f"Prediction gap at 3 jobs: {abs(model.predict_one((3,))-direct.predict_one((3,))):.3e} ms"
    )
    for rate in (0.015, 0.15, 0.45):
        candidate = fit(X, y, rate=rate, epochs=12)
        print(
            f"Rate {rate:.3f} | MSE after 12 updates: {evaluate(y, candidate.predict(X)).mse:.6g}"
        )


def compare_curves() -> None:
    x, y, xv, yv = curve_data()
    print("\nPolynomial degree | Training RMSE | Validation RMSE")
    with (OUT / "curves.csv").open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(
            ["degree", "train_rmse_ms", "validation_rmse_ms", "bias", "weights"]
        )
        for degree in (1, 2, 5):
            model = fit_curve(x, y, degree)
            train = evaluate(y, model.predict(powers(x, degree)))
            val = evaluate(yv, model.predict(powers(xv, degree)))
            print(f"{degree:17} {train.rmse:15.4f} {val.rmse:17.4f}")
            writer.writerow(
                [degree, train.rmse, val.rmse, model.bias, json.dumps(model.weights)]
            )


def save_predictor(name: str, model: LinearModel) -> None:
    payload = {
        "method": name,
        "features": FEATURES,
        "target": "completion_ms",
        "weights": model.weights,
        "bias": model.bias,
    }
    (OUT / "model.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def service_demo() -> None:
    train = requests(140, 71)
    X, y = train
    X_val, y_val = requests(30, 72)
    models = candidates(train)
    print("\nRequest duration | 140 train, 30 validation, 30 test")
    z = Standardizer.fit(X).transform(X)
    for label, data in (("Raw", X), ("Standardized", z)):
        current = fit(data, y, rate=0.15, epochs=1)
        print(
            f"{label} MSE after one step: {evaluate(y, current.predict(data)).mse:.6g}"
        )
    errors = {}
    for name, model in models.items():
        scores = evaluate(y_val, model.predict(X_val))
        errors[name] = scores.rmse
        print(f"{name:5} | Validation RMSE {scores.rmse:.4f} ms")
    for penalty in (0.0, 0.1):
        fitted = fit(z, y, rate=0.15, epochs=150, l2=penalty)
        print(
            f"Lambda {penalty:.1f} | Standardized weight norm {hypot(*fitted.weights):.4f}"
        )
    winner = min(errors, key=errors.__getitem__)
    selected = models[winner]
    save_predictor(winner, selected)
    w1, w2 = selected.weights
    print(f"{winner} | ms = {selected.bias:.6f} + {w1:.6f} * jobs + {w2:.8f} * KiB")
    print(f"Prediction for (3, 500): {selected.predict_one((3,500)):.4f} ms")

    X_test, y_test = requests(30, 73)
    predictions = selected.predict(X_test)
    score = evaluate(y_test, predictions)
    print(
        f"Test | MAE {score.mae:.4f} ms | RMSE {score.rmse:.4f} ms | R2 {score.r2:.6f}"
    )
    print(
        f"Test mean baseline RMSE: {evaluate(y_test, models['Mean'].predict(X_test)).rmse:.4f} ms"
    )
    with (OUT / "residuals.csv").open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(
            [*FEATURES, "actual_ms", "predicted_ms", "actual_minus_predicted_ms"]
        )
        for row, t, p in zip(X_test, y_test, predictions, strict=True):
            writer.writerow([*row, t, p, t - p])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    trace_line()
    compare_curves()
    service_demo()
