import json
import unittest
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments import FEATURES, candidates, curve_data, fit_curve, requests
from main import save_predictor
from regression import LinearModel, Standardizer, evaluate, fit, powers


class WorkloadTests(unittest.TestCase):
    def test_reproducible_requests(self):
        self.assertEqual(requests(10, 71), requests(10, 71))
        self.assertNotEqual(requests(10, 71), requests(10, 72))

    def test_invalid_size(self):
        for size in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                requests(size, 1)

    def test_simulated_noise_bounds(self):
        X, y = requests(140, 71)
        for (jobs, kib), t in zip(X, y, strict=True):
            self.assertLessEqual(abs(t - 2 - 3 * jobs - 0.004 * kib), 1.5)

    def test_standardization_changes_first_step(self):
        X, y = requests(140, 71)
        z = Standardizer.fit(X).transform(X)

        def first_loss(data):
            return evaluate(y, fit(data, y, rate=0.15, epochs=1).predict(data)).mse

        start = evaluate(y, [0] * len(y)).mse
        self.assertLess(first_loss(z), start)
        self.assertGreater(first_loss(X), start)

    def test_penalty_reduces_standardized_norm(self):
        X, y = requests(140, 71)
        z = Standardizer.fit(X).transform(X)
        norms = [
            hypot(*fit(z, y, rate=0.15, epochs=150, l2=a).weights) for a in (0, 0.1)
        ]
        self.assertLess(norms[1], norms[0])

    def test_baseline_is_fitted_only_on_training_targets(self):
        models = candidates(([(0, 120), (3, 800)], [4, 16]))
        self.assertEqual(models["Mean"].predict_one((0, 0)), 10)

    def test_saved_model_replays_raw_requests(self):
        model = candidates(requests(140, 71))["OLS"]
        with TemporaryDirectory(dir=Path(__file__).parent) as folder:
            with patch("main.OUT", Path(folder)):
                save_predictor("OLS", model)
            data = json.loads((Path(folder) / "model.json").read_text(encoding="utf-8"))
        self.assertEqual(data["features"], list(FEATURES))
        self.assertEqual(data["target"], "completion_ms")
        restored = LinearModel(tuple(data["weights"]), data["bias"])
        self.assertEqual(restored.predict_one((3, 500)), model.predict_one((3, 500)))

    def test_nonlinear_feature_can_reduce_validation_error(self):
        x, y, xv, yv = curve_data()
        scores = []
        for degree in (1, 2):
            model = fit_curve(x, y, degree)
            scores.append(evaluate(yv, model.predict(powers(xv, degree))).rmse)
        self.assertLess(scores[1], scores[0])
