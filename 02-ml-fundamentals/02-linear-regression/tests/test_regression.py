import math
import unittest
from random import Random

from experiments import tiny
from regression import (
    LinearModel,
    Standardizer,
    evaluate,
    fit,
    fit_line,
    measure,
    powers,
)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.X, self.y = tiny()
        self.zero = LinearModel((0.0,), 0.0)

    def test_first_gradient(self):
        step = measure(self.zero, self.X, self.y)
        self.assertEqual((step.mse, step.dw, step.db), (31, (-14,), -10))

    def test_simultaneous_update(self):
        model = fit(self.X, self.y, rate=0.15, epochs=1)
        self.assertEqual(model, LinearModel((2.1,), 1.5))
        self.assertAlmostEqual(model.predict_one((3,)), 7.8)
        self.assertAlmostEqual(measure(model, self.X, self.y).mse, 2.5)

    def test_second_update(self):
        model = fit(self.X, self.y, rate=0.15, epochs=2)
        self.assertAlmostEqual(model.weights[0], 2.7)
        self.assertAlmostEqual(model.bias, 1.92)
        self.assertAlmostEqual(measure(model, self.X, self.y).mse, 0.2044)

    def test_trace_includes_initial_and_returned_model(self):
        history = []
        model = fit(self.X, self.y, rate=0.15, epochs=12, history=history)
        self.assertEqual([s.epoch for s in history], list(range(13)))
        self.assertEqual(history[0].model, self.zero)
        self.assertEqual(history[-1].model, model)
        for s in history:
            self.assertEqual(s.mse, evaluate(self.y, s.model.predict(self.X)).mse)

    def test_zero_epochs(self):
        self.assertEqual(fit(self.X, self.y, rate=0.1, epochs=0), self.zero)

    def test_descent_matches_direct_solution(self):
        optimum = fit_line([0, 1, 2], self.y)
        self.assertEqual(optimum, LinearModel((3,), 2))
        model = fit(self.X, self.y, rate=0.15, epochs=300)
        for x in self.X + [(3,)]:
            self.assertAlmostEqual(
                optimum.predict_one(x), model.predict_one(x), places=9
            )

    def test_direct_fit_residual_orthogonality(self):
        rng = Random(31)
        xs = [rng.random() for _ in range(50)]
        targets = [rng.gauss(0, 1) for _ in xs]
        model = fit_line(xs, targets)
        step = measure(model, [(x,) for x in xs], targets)
        self.assertAlmostEqual(step.dw[0], 0, places=12)
        self.assertAlmostEqual(step.db, 0, places=12)

    def test_negative_slope(self):
        self.assertEqual(fit_line([1, 2, 3], [5, 1, -3]), LinearModel((-4,), 9))

    def test_constant_x_has_no_unique_slope(self):
        for x in ([2], [1, 1], [0.1] * 3):
            with self.assertRaises(ValueError):
                fit_line(x, [3] * len(x))

    def test_learning_rate_can_diverge(self):
        model = fit(self.X, self.y, rate=0.45, epochs=12)
        self.assertGreater(measure(model, self.X, self.y).mse, 31)

    def test_gradient_against_finite_differences(self):
        rng = Random(5)
        X = [tuple(rng.uniform(-2, 2) for _ in range(3)) for _ in range(7)]
        y = [rng.uniform(-3, 3) for _ in X]
        parameters = [0.4, -1.2, 2.0, 0.8]
        h = 1e-5
        for l2 in (0.0, 0.2):

            def state(p):
                return measure(LinearModel(tuple(p[:-1]), p[-1]), X, y, l2=l2)

            step = state(parameters)
            for j, grad in enumerate((*step.dw, step.db)):
                left, right = parameters.copy(), parameters.copy()
                left[j] -= h
                right[j] += h
                numeric = (state(right).objective - state(left).objective) / (2 * h)
                self.assertAlmostEqual(grad, numeric, places=8)

    def test_average_gradient_does_not_depend_on_duplicate_rows(self):
        model = LinearModel((2,), 1)
        step = measure(model, self.X, self.y, l2=0.1)
        self.assertEqual(step, measure(model, self.X * 4, self.y * 4, l2=0.1))

    def test_unpenalized_bias(self):
        step = measure(LinearModel((0,), 5), self.X, self.y, l2=100)
        self.assertEqual(step.db, 0)
        self.assertEqual(step.mse, step.objective)

    def test_ridge_solution_on_centered_inputs(self):
        model = fit([(-1,), (1,)], [2, 8], rate=0.1, epochs=200, l2=0.5)
        self.assertAlmostEqual(model.weights[0], 3 / 1.5)
        self.assertAlmostEqual(model.bias, 5)

    def test_two_feature_linear_model(self):
        X = [(0, 0), (1, 0), (0, 1), (1, 1)]
        model = fit(X, [3, 5, 2, 4], rate=0.2, epochs=500)
        self.assertAlmostEqual(model.predict_one((4, 5)), 6)

    def test_empty_and_mismatched_rows(self):
        for X, y in (([], []), ([()], [1]), ([(2,), (1, 2)], [1, 2]), ([(2,)], [])):
            with self.assertRaises(ValueError):
                fit(X, y, rate=0.1, epochs=1)

    def test_invalid_hyperparameters(self):
        for rate, epochs, l2 in (
            (0, 1, 0),
            (-1, 0, 0),
            (math.inf, 2, 0),
            (1, 0, -1),
            (0.1, -1, 0),
            (1, True, 0),
            (1, 1.5, 0),
            (1, 1, math.nan),
        ):
            with self.assertRaises(ValueError):
                fit(self.X, self.y, rate=rate, epochs=epochs, l2=l2)

    def test_nonfinite_inputs_and_targets(self):
        for bad in (math.inf, -math.inf, math.nan, True, "2"):
            with self.assertRaises(ValueError):
                fit([(bad,)], [1], rate=0.1, epochs=1)
            with self.assertRaises(ValueError):
                fit([(1,)], [bad], rate=0.1, epochs=1)

    def test_overflow_does_not_return_invalid_model(self):
        with self.assertRaises((ValueError, OverflowError)):
            fit([(1e200,)], [1.0], rate=1, epochs=3)

    def test_wrong_prediction_width(self):
        for row in ((), (0, 1)):
            with self.assertRaises(ValueError):
                self.zero.predict_one(row)

    def test_invalid_model(self):
        for weights, bias in (((), 0), ([1], 0), ((math.inf,), 0), ((1,), math.nan)):
            with self.assertRaises(ValueError):
                LinearModel(weights, bias)

    def test_empty_inference_batch(self):
        self.assertEqual(self.zero.predict([]), [])


class MetricAndScalingTests(unittest.TestCase):
    def test_metric_units(self):
        scores = evaluate([1, 3], [2, 5])
        self.assertEqual(scores.mae, 1.5)
        self.assertEqual(scores.mse, 2.5)
        self.assertAlmostEqual(scores.rmse, math.sqrt(2.5))
        self.assertEqual(scores.r2, -1.5)

    def test_perfect_and_mean_predictions(self):
        self.assertEqual(evaluate([2, 5, 8], [2, 5, 8]).r2, 1)
        self.assertEqual(evaluate([2, 5, 8], [5, 5, 5]).r2, 0)

    def test_constant_target_r2(self):
        for y in ([1], [2, 2], [0.1] * 3):
            self.assertIsNone(evaluate(y, [1] * len(y)).r2)

    def test_invalid_metric_pairs(self):
        for y, predictions in (([], []), ([1], [1, 2]), ([math.inf], [1])):
            with self.assertRaises(ValueError):
                evaluate(y, predictions)

    def test_scaling_constant_column(self):
        X = [(2, 10), (2, 30)]
        scale = Standardizer.fit(X)
        self.assertEqual(scale.scales, (1, 10))
        self.assertEqual(scale.transform(X), [(0, -1), (0, 1)])

    def test_validation_data_uses_frozen_training_stats(self):
        scale = Standardizer.fit([(0,), (2,)])
        self.assertEqual(scale.transform([(9,)]), [(8,)])
        self.assertEqual(scale.means, (1,))

    def test_inverse_parameter_map(self):
        scale = Standardizer.fit([(1, 20), (5, 40)])
        model = LinearModel((4, -5), 13)
        raw = scale.raw_model(model)
        self.assertEqual(raw.weights, (2, -0.5))
        self.assertEqual(raw.bias, 22)
        X = [(4, 26), (5, 34), (0, 50)]
        self.assertEqual(raw.predict(X), model.predict(scale.transform(X)))

    def test_width_mismatch_in_scaler(self):
        scale = Standardizer.fit([(1, 2)])
        with self.assertRaises(ValueError):
            scale.transform([(1,)])
        with self.assertRaises(ValueError):
            scale.raw_model(LinearModel((1,), 0))

    def test_power_order_and_sign(self):
        self.assertEqual(powers([-2, 0], 3), [(-2, 4, -8), (0, 0, 0)])

    def test_invalid_degrees(self):
        for degree in (0, -1, 0.5, True):
            with self.assertRaises(ValueError):
                powers([1], degree)
