"""Check the learning rule against independent calculations."""

import math
import unittest

from calculus import derivative, gradient, hessian_2d
from main import steps_to_small_slope
from model import (
    RATE,
    SAMPLES,
    START,
    binary_loss,
    descend,
    mse_and_gradient,
    sigmoid,
    single_loss,
    update,
)


class ModelTests(unittest.TestCase):
    def test_equal_loss_opposite_slopes(self):
        self.assertEqual(single_loss(1), single_loss(3))
        self.assertAlmostEqual(derivative(single_loss, 1), -18)
        self.assertAlmostEqual(derivative(single_loss, 3), 18)
        self.assertAlmostEqual(derivative(single_loss, 2), 0)

    def test_large_step_reverses_improvement(self):
        for rate, expected in ((0.05, 0.09), (0.10, 5.76), (0.15, 26.01)):
            (new,) = update((1,), (-18,), rate)
            self.assertAlmostEqual(single_loss(new), expected)

    def test_first_update(self):
        loss, slopes = mse_and_gradient(START)
        self.assertEqual((loss, slopes), (5, (-10, -4)))
        new = update(START, slopes, RATE)
        self.assertEqual(new, (1.5, 4.2))
        self.assertAlmostEqual(mse_and_gradient(new)[0], 0.89)

    def test_numeric_agreement_at_multiple_points(self):
        for point in (START, (2, 4), (-1.5, 0.5), (3, -2)):
            numeric = gradient(lambda p: mse_and_gradient(p)[0], point)
            for a, b in zip(numeric, mse_and_gradient(point)[1], strict=True):
                self.assertAlmostEqual(a, b, places=7)

    def test_repeating_examples_preserves_mean(self):
        self.assertEqual(mse_and_gradient(START), mse_and_gradient(START, SAMPLES * 9))
        self.assertEqual(
            mse_and_gradient(START), mse_and_gradient(START, SAMPLES[::-1])
        )

    def test_missing_division_breaks_batch_invariance(self):
        values = []
        for batch in (SAMPLES, SAMPLES * 2):
            _, mean = mse_and_gradient(START, batch)
            wrong = update(START, tuple(len(batch) * v for v in mean), RATE)
            values.append(mse_and_gradient(wrong, batch)[0])
        self.assertAlmostEqual(values[0], 0.16)
        self.assertAlmostEqual(values[1], 8.84)

    def test_hessian_of_mse(self):
        matrix = hessian_2d(lambda p: mse_and_gradient(p)[0], START)
        for row, expected in zip(matrix, ((10, 4), (4, 2)), strict=True):
            for a, b in zip(row, expected, strict=True):
                self.assertAlmostEqual(a, b, places=6)

    def test_fit_and_interpolate(self):
        end = descend(lambda p: mse_and_gradient(p)[1], START, RATE, 600)
        self.assertLess(mse_and_gradient(end)[0], 1e-10)
        self.assertAlmostEqual(end[0], 2, delta=2e-5)
        self.assertAlmostEqual(end[1], 4, delta=2e-5)
        self.assertAlmostEqual(2 * end[0] + end[1], 8, delta=3e-6)

    def test_bad_batch(self):
        for batch in ((), ((math.nan, 0),), ((1.0, math.inf),)):
            with self.assertRaises(ValueError):
                mse_and_gradient(START, batch)

    def test_bad_update(self):
        for rate in (math.inf, 0, -0.1, math.nan):
            with self.assertRaises(ValueError):
                update(START, (2, 1), rate)
        for slopes in ((1,), (1, 2, 3), (math.nan, 1)):
            with self.assertRaises(ValueError):
                update(START, slopes, RATE)

    def test_zero_steps_and_negative_budget(self):
        self.assertEqual(descend(lambda p: p, START, RATE, 0), START)
        with self.assertRaises(ValueError):
            descend(lambda p: p, START, RATE, -1)

    def test_one_dimensional_square(self):
        (end,) = descend(lambda p: (2 * p[0],), (5,), 0.1, 20)
        self.assertAlmostEqual(end, 5 * 0.8**20)

    def test_shifted_bowl(self):
        def slope(point):
            return gradient(lambda p: (p[0] - 3) ** 2 + (p[1] + 1) ** 2, point)

        x, y = descend(slope, (0, 0), 0.1, 80)
        self.assertAlmostEqual(x, 3, delta=1e-6)
        self.assertAlmostEqual(y, -1, delta=1e-6)

    def test_momentum_experiment(self):
        self.assertEqual(steps_to_small_slope(0.0), 65)
        self.assertEqual(steps_to_small_slope(0.5), 42)


class BinaryTests(unittest.TestCase):
    def test_sigmoid_derivative(self):
        for x in (-2, 0, 2):
            p = sigmoid(x)
            self.assertAlmostEqual(derivative(sigmoid, x), p * (1 - p))

    def test_binary_derivative_is_with_respect_to_score(self):
        for label in (0, 1):
            for score in (-3.0, 0.0, 3.0):
                value, slope = binary_loss(score, label)
                p = sigmoid(score)
                self.assertAlmostEqual(value, -math.log(p if label else 1 - p))
                self.assertAlmostEqual(slope, p - label)
                self.assertAlmostEqual(
                    slope, derivative(lambda t: binary_loss(t, label)[0], score)
                )

    def test_extreme_scores(self):
        self.assertEqual(binary_loss(1000, 0), (1000, 1))
        self.assertEqual(binary_loss(-1000, 1), (1000, -1))
        self.assertEqual(binary_loss(1000, 1), (0, 0))
        self.assertLess(binary_loss(50, 1)[1], 0)

    def test_invalid_class_and_score(self):
        for score, label in ((0, -1), (0, 2), (math.nan, 0), (math.inf, 1)):
            with self.assertRaises(ValueError):
                binary_loss(score, label)
        with self.assertRaises(ValueError):
            sigmoid(math.nan)
