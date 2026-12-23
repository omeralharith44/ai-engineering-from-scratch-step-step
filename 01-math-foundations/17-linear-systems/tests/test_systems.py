import math
import random
import unittest

from systems import (
    apply,
    cholesky,
    classify,
    dot,
    factor_lu,
    gaussian,
    residual,
    solve_spd,
    substitute,
    transpose,
)


class RankTests(unittest.TestCase):
    def test_full(self):
        self.assertEqual(classify([[1, 1], [1, 3]], [8, 14]), (2, 2, "unique"))

    def test_redundant(self):
        self.assertEqual(classify([[1, 1], [2, 2]], [8, 16]), (1, 1, "infinite"))

    def test_parallel(self):
        self.assertEqual(classify([[1, 1], [2, 2]], [8, 17]), (1, 2, "none"))

    def test_tall_exact(self):
        self.assertEqual(
            classify([[1, 1], [1, 2], [1, 3]], [8, 11, 14]), (2, 2, "unique")
        )

    def test_tall_noisy(self):
        self.assertEqual(
            classify([[1, 1], [1, 2], [1, 3]], [8, 12, 14]), (2, 3, "none")
        )

    def test_wide_inconsistent(self):
        self.assertEqual(classify([[0, 1, 1], [0, 2, 2]], [2, 3]), (1, 2, "none"))

    def test_skipped_pivot_column(self):
        self.assertEqual(classify([[0, 2, 0], [0, 1, 1]], [4, 2]), (2, 2, "infinite"))

    def test_zero_rows(self):
        self.assertEqual(classify([[0, 0]], [0]), (0, 0, "infinite"))
        self.assertEqual(classify([[0, 0]], [1]), (0, 1, "none"))

    def test_exact_integer_rank(self):
        v = 10**20
        self.assertEqual(
            classify([[v, v + 1], [v + 1, v + 2]], [1, 1]), (2, 2, "unique")
        )

    def test_invalid(self):
        for a, b in (
            ([], []),
            ([[]], [1]),
            ([[1], [1, 2]], [1, 1]),
            ([[0.5]], [1]),
            ([[1]], []),
        ):
            with self.subTest(a=a), self.assertRaises(ValueError):
                classify(a, b)


class DirectTests(unittest.TestCase):
    def test_dot_mismatch(self):
        with self.assertRaises(ValueError):
            dot([1], [1, 2])

    def test_substitution(self):
        self.assertEqual(substitute([[2, 0], [1, 2]], [4, 8], lower=True), [2, 3])
        self.assertEqual(substitute([[2, 1], [0, 2]], [7, 6]), [2, 3])

    def test_first_zero(self):
        self.assertEqual(gaussian([[0, 1], [1, 1]], [3, 8]), [5, 3])

    def test_negative_largest(self):
        lu = factor_lu([[1, 1], [-3, 1]])
        self.assertEqual(lu.order, [1, 0])
        self.assertAlmostEqual(lu.solve([2, -2])[0], 1)

    def test_late_pivot_swaps_lower_entries(self):
        a = [[4, 1, 0], [1, 0, 3], [2, 3, 1]]
        f = factor_lu(a)
        self.assertEqual(f.order, [0, 2, 1])
        for i, row in enumerate(f.lower):
            self.assertLess(
                math.dist(apply(transpose(f.upper), row), a[f.order[i]]), 1e-13
            )

    def test_reuse(self):
        f = factor_lu([[1, 1], [1, 3]])
        self.assertEqual(f.solve([8, 14]), [5, 3])
        self.assertEqual(f.solve([7, 15]), [3, 4])
        self.assertEqual(f.solve([8, 14]), [5, 3])

    def test_does_not_change_callers(self):
        a = [[1, 2], [4, 5]]
        b = [2, 3]
        gaussian(a, b)
        factor_lu(a).solve(b)
        self.assertEqual(a, [[1, 2], [4, 5]])
        self.assertEqual(b, [2, 3])

    def test_scaled(self):
        for s in (1e-120, 1e120):
            self.assertAlmostEqual(gaussian([[s, 0], [0, s]], [3 * s, 2 * s])[0], 3)

    def test_scalar(self):
        self.assertEqual(gaussian([[-4]], [8]), [-2])

    def test_singular(self):
        for a in ([[0]], [[1, 1], [1, 1]], [[1, 2], [2, 4]], [[1, 0], [0, 1e-20]]):
            with self.assertRaises(ValueError):
                gaussian(a, [0] * len(a))
            with self.assertRaises(ValueError):
                factor_lu(a)

    def test_shape(self):
        for a, b in (([], []), ([[1, 2]], [3]), ([[1, 2], [3]], [3, 4]), ([[1]], [])):
            with self.assertRaises(ValueError):
                gaussian(a, b)

    def test_nonfinite(self):
        for val in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                factor_lu([[val]])
            with self.assertRaises(ValueError):
                gaussian([[1]], [val])

    def test_random_dominant(self):
        rng = random.Random(23)
        for n in range(1, 9):
            a = [
                [rng.uniform(-1, 1) + n * (i == j) for j in range(n)] for i in range(n)
            ]
            x = [rng.random() for _ in range(n)]
            b = apply(a, x)
            for result in (gaussian(a, b), factor_lu(a).solve(b)):
                self.assertLess(math.dist(x, result), 1e-11)
                self.assertLess(math.hypot(*residual(a, result, b)), 1e-11)


class CholeskyTests(unittest.TestCase):
    def test_factor(self):
        self.assertEqual(cholesky([[4, 2], [2, 5]]), [[2, 0], [1, 2]])

    def test_solve(self):
        self.assertEqual(solve_spd([[4, 2], [2, 5]], [8, 12]), [1, 2])

    def test_asymmetry(self):
        with self.assertRaises(ValueError):
            cholesky([[4, 3], [2, 5]])

    def test_indefinite(self):
        with self.assertRaises(ValueError):
            cholesky([[1, 2], [2, 1]])

    def test_semidefinite(self):
        with self.assertRaises(ValueError):
            cholesky([[1, 1], [1, 1]])
