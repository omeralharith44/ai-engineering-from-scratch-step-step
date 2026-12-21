"""Validation of finite differences and hand-derived gradients."""

import math
import unittest

from gradients import (
    POINT,
    backward,
    centered,
    mismatches,
    objective,
    residuals,
    step_study,
)
from stable import cross_entropy, softmax


class GradientTests(unittest.TestCase):
    def test_known_layer(self):
        self.assertEqual(residuals(POINT), (2.0, 0.0, -1.75))
        self.assertEqual(objective(POINT), 3.53125)
        self.assertEqual(
            backward(POINT), (4, -2, 0, 0, -3.5, 1.75, 2, 0, -1.75, 3.75, -2.4375)
        )

    def test_all_coordinates(self):
        for point in (POINT, tuple(i / 10 for i in range(11)), (-1.0,) * 11):
            self.assertEqual(
                mismatches(backward(point), centered(objective, point, 1e-5)), ()
            )

    def test_polynomial(self):
        def f(p):
            x, y = p
            return x * x + 3 * x * y + y**3

        self.assertEqual(mismatches((7.0, 9.0), centered(f, (2.0, 1.0), 1e-5)), ())

    def test_categorical_derivative(self):
        logits = (2.0, 1.0, 0.5)
        p = softmax(logits)
        estimate = centered(lambda x: cross_entropy(x, 0), logits, 1e-5)
        self.assertEqual(mismatches((p[0] - 1, p[1], p[2]), estimate), ())

    def test_injected_defect(self):
        actual = backward(POINT)
        wrong = actual[:4] + (0.0,) + actual[5:]
        self.assertEqual(mismatches(wrong, centered(objective, POINT, 1e-5)), (4,))

    def test_mixed_tolerance(self):
        self.assertEqual(mismatches((0.0, 1e8), (1e-10, 1e8 + 1)), ())
        self.assertEqual(mismatches((0.0,), (1e-5,)), (0,))

    def test_step_study(self):
        rows = step_study()
        self.assertEqual(len(rows), 15)
        self.assertLess(rows[4][2], rows[0][2])
        self.assertLess(rows[4][2], rows[-1][2])

    def test_invalid_step(self):
        for h in (0.0, -1.0, math.nan, math.inf, 1e-30):
            with self.assertRaises(ValueError):
                centered(objective, POINT, h)

    def test_invalid_objective(self):
        with self.assertRaises(FloatingPointError):
            centered(lambda x: math.nan, POINT, 1e-5)
        with self.assertRaises(ValueError):
            objective((1.0,))

    def test_invalid_comparison(self):
        with self.assertRaises(ValueError):
            mismatches((1.0,), (1.0, 2.0))
        with self.assertRaises(ValueError):
            mismatches((1.0,), (1.0,), rtol=-1.0)
        with self.assertRaises(FloatingPointError):
            mismatches((math.nan,), (1.0,))
