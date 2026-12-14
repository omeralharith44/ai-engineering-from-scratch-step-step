"""Check smooth functions, singular cases and finite precision."""

import math
import unittest

from calculus import (
    curvature,
    derivative,
    gradient,
    hessian_2d,
    jacobian,
    midpoint_integral,
    second_derivative,
    taylor,
)


class DifferenceTests(unittest.TestCase):
    def test_known_slopes(self):
        for x in (-2.0, 0.0, 2.0):
            for function, exact in (
                (lambda t: t * t, 2 * x),
                (lambda t: t**3, 3 * x * x),
                (math.exp, math.exp(x)),
                (math.sin, math.cos(x)),
            ):
                with self.subTest(x=x, exact=exact):
                    self.assertAlmostEqual(derivative(function, x), exact, places=8)
        self.assertAlmostEqual(derivative(math.log, 2), 0.5)
        self.assertAlmostEqual(derivative(lambda t: 1 / t, 2), -0.25)

    def test_reject_unusable_steps(self):
        for step in (0, -0.01, math.inf, math.nan, 1e-30):
            with self.subTest(step=step), self.assertRaises(ValueError):
                derivative(math.sin, 2, step)

    def test_gradients_need_coordinates_and_finite_results(self):
        with self.assertRaises(ValueError):
            gradient(sum, ())
        with self.assertRaises(ValueError):
            gradient(lambda p: math.nan, (1.0,))
        with self.assertRaises(ValueError):
            derivative(lambda x: math.inf, 1)

    def test_central_slope_can_hide_corner(self):
        h = 1e-4
        self.assertEqual(derivative(abs, 0, h), 0)
        self.assertEqual((abs(0) - abs(-h)) / h, -1)
        self.assertEqual((abs(h) - abs(0)) / h, 1)

    def test_smaller_step_can_lose_precision(self):
        errors = [
            abs(derivative(math.exp, 2, h) - math.exp(2)) for h in (0.1, 1e-5, 1e-14)
        ]
        self.assertLess(errors[1], min(errors[0], errors[2]))

    def test_second_derivative_is_not_the_first(self):
        self.assertAlmostEqual(second_derivative(lambda x: x**3, 2), 12, places=6)
        self.assertAlmostEqual(second_derivative(lambda x: x**3, -1), -6, places=6)

    def test_change_one_coordinate_per_call(self):
        calls = []

        def f(p):
            calls.append(p)
            x, y = p
            return x * x + 3 * x * y + y * y

        point = (1.0, 2.0)
        result = gradient(f, point)
        self.assertEqual(len(calls), 4)
        for p in calls:
            self.assertEqual(sum(a != b for a, b in zip(p, point)), 1)
        self.assertAlmostEqual(result[0], 8)
        self.assertAlmostEqual(result[1], 7)

    def test_jacobian_outputs_are_rows(self):
        matrix = jacobian(lambda p: (p[0] + p[1], 2 * p[0] - p[1], p[0] * p[1]), (3, 4))
        self.assertEqual(len(matrix), 3)
        for row, expected in zip(matrix, ((1, 1), (2, -1), (4, 3)), strict=True):
            for actual, target in zip(row, expected, strict=True):
                self.assertAlmostEqual(actual, target)

    def test_jacobian_rejects_invalid_shapes(self):
        for fn, point in (
            (lambda p: p, ()),
            (lambda p: (), (1,)),
            (lambda p: p if p[0] >= 0 else p + p, (0,)),
        ):
            with self.assertRaises(ValueError):
                jacobian(fn, point)


class CurvatureTests(unittest.TestCase):
    def test_mixed_partial(self):
        actual = hessian_2d(lambda p: p[0] ** 2 + 3 * p[0] * p[1] + p[1] ** 2, (1, 2))
        for row, expected in zip(actual, ((2, 3), (3, 2)), strict=True):
            for a, b in zip(row, expected, strict=True):
                self.assertAlmostEqual(a, b, places=6)

    def test_stationary_classification(self):
        for a, b, expected in (
            (1, 1, "minimum"),
            (-1, -1, "maximum"),
            (1, -1, "saddle"),
            (0, 1, "inconclusive"),
        ):
            matrix = hessian_2d(lambda p: a * p[0] ** 2 + b * p[1] ** 2, (0, 0))
            self.assertEqual(curvature(matrix)[1], expected)

    def test_flat_quartic_is_inconclusive(self):
        matrix = hessian_2d(lambda p: p[0] ** 4 + p[1] ** 2, (0, 0), h=1e-4)
        self.assertEqual(curvature(matrix)[1], "inconclusive")

    def test_invalid_hessian(self):
        with self.assertRaises(ValueError):
            curvature(((1, 2), (3, 1)))
        with self.assertRaises(ValueError):
            hessian_2d(sum, (0, 0), 0.0)
        with self.assertRaises(ValueError):
            hessian_2d(sum, (0, 0), 1e-190)

    def test_second_order_recovers_quadratic(self):
        for shift in (-1.0, 0, 0.01, 2.7):
            first, second = taylor(9, -18, 18, shift)
            self.assertAlmostEqual(first, 9 - 18 * shift)
            self.assertAlmostEqual(second, 9 * (shift - 1) ** 2)

    def test_taylor_for_exp_and_sin(self):
        first, second = taylor(math.e, math.e, math.e, 0.1)
        self.assertLess(abs(math.exp(1.1) - second), abs(math.exp(1.1) - first))
        self.assertEqual(taylor(0, 1, 0, 0.1), (0.1, 0.1))

    def test_integrate_linear_density(self):
        self.assertAlmostEqual(midpoint_integral(lambda x: 2 * x, 0, 0.5, 4), 0.25)
        self.assertAlmostEqual(midpoint_integral(lambda x: 2 * x, 0, 1, 100), 1)
        self.assertAlmostEqual(midpoint_integral(lambda x: 2 * x, 1, 0, 100), -1)
        with self.assertRaises(ValueError):
            midpoint_integral(math.sin, 0, 1, 0)
