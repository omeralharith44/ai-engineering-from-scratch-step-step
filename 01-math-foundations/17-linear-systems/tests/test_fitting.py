import math
import unittest

from fitting import (
    condition_2x2,
    conjugate_gradient,
    least_squares,
    minimum_norm_row,
    normal,
    qr,
)
from main import DESIGN, OBSERVED
from systems import apply, dot, gaussian, residual, transpose


class FitTests(unittest.TestCase):
    def test_orthogonal(self):
        q, r = qr(DESIGN)
        c1, c2 = transpose(q)
        self.assertAlmostEqual(dot(c1, c2), 0)
        self.assertAlmostEqual(dot(c1, c1), 1)
        self.assertAlmostEqual(dot(c2, c2), 1)
        self.assertEqual(r[1][0], 0)
        for i, row in enumerate(q):
            self.assertLess(math.dist(apply(transpose(r), row), DESIGN[i]), 1e-12)

    def test_qr_full_rank_tall(self):
        x = least_squares(DESIGN, OBSERVED)
        self.assertLess(math.dist(x, [5.5, 2.9]), 1e-12)
        error = residual(DESIGN, x, OBSERVED)
        self.assertAlmostEqual(dot(error, error), 0.7)
        self.assertLess(math.hypot(*apply(transpose(DESIGN), error)), 1e-12)

    def test_normal_agreement(self):
        self.assertLess(
            math.dist(normal(DESIGN, OBSERVED), least_squares(DESIGN, OBSERVED)), 1e-12
        )

    def test_course_numbers(self):
        b = [3, 5, 6, 8]
        self.assertLess(math.dist(least_squares(DESIGN, b), [1.5, 1.6]), 1e-12)
        self.assertLess(math.dist(normal(DESIGN, b), [1.5, 1.6]), 1e-12)
        self.assertGreater(
            math.hypot(*apply(transpose(DESIGN), residual(DESIGN, [1.5, 1.7], b))), 1
        )

    def test_qr_rank_deficient(self):
        with self.assertRaises(ValueError):
            qr([[1, 2], [2, 4], [3, 6]])

    def test_qr_wide(self):
        with self.assertRaises(ValueError):
            qr([[1, 1]])

    def test_scaled_qr(self):
        self.assertAlmostEqual(least_squares([[1e-80], [1e-80]], [2e-80, 2e-80])[0], 2)

    def test_duplicate_ridge(self):
        a = [[1, 1], [1, 1]]
        with self.assertRaises(ValueError):
            normal(a, [8, 8])
        self.assertLess(math.dist(normal(a, [8, 8], 4), [2, 2]), 1e-12)

    def test_penalizes_all(self):
        self.assertAlmostEqual(normal([[1], [1]], [4, 4], 2)[0], 2)

    def test_invalid_penalty(self):
        for p in (-1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                normal(DESIGN, OBSERVED, p)

    def test_ridge_tradeoff(self):
        x = least_squares(DESIGN, OBSERVED)
        shrink = normal(DESIGN, OBSERVED, 2)
        self.assertLess(math.hypot(*shrink), math.hypot(*x))
        self.assertGreater(
            math.hypot(*residual(DESIGN, shrink, OBSERVED)),
            math.hypot(*residual(DESIGN, x, OBSERVED)),
        )

    def test_minimum_norm(self):
        w = minimum_norm_row([1, 1], 8)
        self.assertLess(math.dist(w, [4, 4]), 1e-12)
        self.assertLess(math.hypot(*w), math.hypot(5, 3))

    def test_invalid_row(self):
        for v, b in (([], 1), ([0, 0], 1), ([1], math.inf)):
            with self.assertRaises(ValueError):
                minimum_norm_row(v, b)


class SensitivityTests(unittest.TestCase):
    def test_known_singular_values(self):
        self.assertAlmostEqual(condition_2x2([[2, 0], [0, -1]]), 2)
        self.assertAlmostEqual(condition_2x2([[0, 2], [-2, 0]]), 1)

    def test_singular(self):
        self.assertTrue(math.isinf(condition_2x2([[1, 1], [1, 1]])))
        self.assertTrue(math.isinf(condition_2x2([[0, 0], [0, 0]])))

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            condition_2x2([[1]])

    def test_scale_invariant(self):
        for scale in (1e-200, 1e200):
            self.assertAlmostEqual(condition_2x2([[scale, 0], [0, 3 * scale]]), 3)

    def test_small_perturbation(self):
        a = [[1, 1], [1, 1.01]]
        first, second = [8, 8.03], [8, 8.04]
        self.assertGreater(condition_2x2(a), 400)
        self.assertGreater(math.dist(gaussian(a, first), gaussian(a, second)), 1.4)
        self.assertLess(
            math.dist(normal(a, first, 0.01), normal(a, second, 0.01)), 0.01
        )


class IterationTests(unittest.TestCase):
    @staticmethod
    def op(v):
        return apply([[4, 2], [2, 5]], v)

    def test_zero_rhs(self):
        result = conjugate_gradient(self.op, [0, 0])
        self.assertTrue(result.converged)
        self.assertEqual(result.steps, 0)

    def test_zero_budget(self):
        result = conjugate_gradient(self.op, [8, 12], budget=0)
        self.assertFalse(result.converged)
        self.assertEqual(result.steps, 0)

    def test_capped(self):
        result = conjugate_gradient(self.op, [8, 12], budget=1)
        self.assertFalse(result.converged)
        self.assertAlmostEqual(
            result.residual_norm, math.dist(self.op(result.x), [8, 12])
        )

    def test_last_step(self):
        result = conjugate_gradient(self.op, [8, 12], budget=2)
        self.assertTrue(result.converged)
        self.assertLess(math.dist(result.x, [1, 2]), 1e-12)

    def test_identity(self):
        self.assertEqual(conjugate_gradient(lambda v: v, [2, 3, 4]).steps, 1)

    def test_curvature(self):
        with self.assertRaises(ValueError):
            conjugate_gradient(lambda v: [-v[0]], [1])

    def test_invalid_output(self):
        for v in ([], [1, 2], [math.nan]):
            with self.assertRaises(ValueError):
                conjugate_gradient(lambda _: v, [1])

    def test_invalid_budget(self):
        for limit in (-1, 2.3, True):
            with self.assertRaises(ValueError):
                conjugate_gradient(self.op, [8, 12], budget=limit)

    def test_invalid_tolerance(self):
        for tol in (-1, 0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                conjugate_gradient(self.op, [8, 12], tolerance=tol)
